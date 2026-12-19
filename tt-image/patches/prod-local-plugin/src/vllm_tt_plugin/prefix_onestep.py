# SPDX-License-Identifier: Apache-2.0
"""QWEN36_PREFIX_ONESTEP: prefill an align-mode cold (or hit) prompt in ONE engine step, with the GDN checkpoint at its
last 2048 boundary taken between the head and the tail inside the step (the scheduler side; model.py runs the row).

Why (cold-prefix-s10 desk decomposition, server logs of ab20261031T160454Z / ab20261031T030307Z vs S12 10-25): vLLM's
align mode cuts every prompt of length L at cp = floor(L / 2048) * 2048 (`_mamba_block_aligned_split`), because on a GPU
the SSM state exists only at a step's end. So each cold prompt is two engine steps, head [start, cp) and tail [cp, L),
and at B > 1 the steps chain [h1] [t1 + h2..hB] [t2..tB]. The extra tail step costs +0.5..+1.6 s of step compute at
B4/B8 (per-row restore, bucket, slot copy) plus a scheduler round trip, on top of the checkpoint readback.
On TT the prefill runs each row through 2048-token chunk replays on a B=1 scratch, so the state AT cp exists between
two replays of the same step. Upstream vLLM (>= 0.32: MambaManager `_needs_internal_checkpoint`,
`get_mamba_prefill_checkpoint_position`) does the same thing with an internal checkpoint block; this is the TT backport.

Scheduler half (this module, installed by platform.install_prefix_s12_scheduler_patch when the flag is on):
  * split: when the stock align split would stop a fresh prompt's chunk exactly at its last cacheable boundary cp and
    the unsplit chunk reaches the prompt end (start on the block grid, cp > start, L % block != 0, no other mandatory
    stop), the chunk runs to L instead, and REGISTRY[request_id] = (cp, L).
  * MambaManager (align): for a registered request whose step ends at L, the block column cp // block - 1 (stock: a
    null placeholder) gets a REAL block, so `cache_blocks` hashes it like the head step's running-state block today.
    `get_num_blocks_to_allocate` counts it (+1), so admission sees it.
Worker half: PrefixCache.prepare plans a mid checkpoint (`mid`, `mid_destinations`) for a final row whose column
cp // block - 1 holds real GDN ids; model.prefill_paged_slots runs that row as head [start, cp) -> slot copy ->
checkpoint readback of the slot -> tail [cp, L) from the still-resident B=1 scratch (QWEN36_PREFIX_SCRATCH_RESUME's
proven identity) -> slot copy; PrefixCache.complete stores the checkpoint on the mid destinations.

Off (unset / "0"): nothing here is installed; byte-identical behaviour.
"""
from __future__ import annotations

import os

ENV = "QWEN36_PREFIX_ONESTEP"

# request id -> (cp, end): the step of this request that the split let run past its last cacheable boundary. Written by
# the scheduler's split, read by the MambaManager allocation of the SAME schedule() pass, cleared when a split of the
# request does not extend (so a stale entry never leaks into a later step).
REGISTRY: dict[str, tuple[int, int]] = {}


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def extend_split(request, n, num_new_tokens, start, block_size):
    """The split's decision. n = what the stock (+ S12 floor) split returned for [start, start + num_new_tokens).
    Returns the chunk length to schedule and updates REGISTRY."""
    rid = request.request_id
    prompt = int(request.num_prompt_tokens)
    total = int(request.num_tokens)
    full_end = start + int(num_new_tokens)
    cp = total - total % block_size
    ok = (
        n > 0
        and total == prompt  # a fresh prompt (no output tokens yet: not a resumed / preempted replay)
        and start % block_size == 0
        and full_end == prompt  # the budget lets the chunk reach the prompt end
        and prompt % block_size != 0  # an aligned prompt is one step already
        and cp > start  # the chunk crosses at least one cacheable boundary
        and start + n == cp  # the stock split stopped exactly at the last cacheable boundary, nowhere earlier
    )
    if not ok:
        REGISTRY.pop(rid, None)
        return n
    REGISTRY[rid] = (cp, full_end)
    return full_end - start


def checkpoint_column(request_id, num_tokens, block_size):
    """The block column that gets a real block for request_id's step ending at num_tokens, or None."""
    entry = REGISTRY.get(request_id)
    if entry is None or int(num_tokens) != entry[1]:
        return None
    return entry[0] // block_size - 1


def install_mamba(MambaManager):
    """Patch MambaManager's align-mode admission count and allocation (idempotent)."""
    if getattr(MambaManager, "_qwen36_onestep", False):
        return
    orig_count = MambaManager.get_num_blocks_to_allocate
    orig_alloc = MambaManager.allocate_new_blocks
    orig_free = MambaManager.pop_blocks_for_free

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, *args, **kwargs):
        n = orig_count(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                       num_local_computed_tokens, num_tokens_main_model, *args, **kwargs)
        if self.mamba_cache_mode != "align" or n > self.block_pool.num_gpu_blocks:
            return n  # a stock refusal (the same-step Mamba hit sentinel) stays a refusal
        col = checkpoint_column(request_id, num_tokens_main_model, self.block_size)
        if col is None or col < len(new_computed_blocks) + len(self.req_to_blocks[request_id]):
            return n
        return n + 1  # the column would be a new null placeholder: it becomes a real block

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        out = orig_alloc(self, request_id, num_tokens, num_tokens_main_model)
        if self.mamba_cache_mode != "align":
            return out
        col = checkpoint_column(request_id, num_tokens_main_model, self.block_size)
        if col is None:
            return out
        req_blocks = self.req_to_blocks[request_id]
        first = len(req_blocks) - len(out)  # out mirrors the appended columns [first, len)
        if col < first:
            return out  # not appended by this call (cannot happen for a fresh one-step chunk; never re-allocate)
        if col >= len(req_blocks) - 1 or not req_blocks[col].is_null:
            raise RuntimeError(f"{ENV}: checkpoint column {col} of {request_id} is not a null placeholder below the "
                               f"running-state column (appended columns [{first}, {len(req_blocks)}))")
        if out[col - first] is not req_blocks[col]:
            raise RuntimeError(f"{ENV}: returned blocks do not mirror the appended columns of {request_id}")
        (blk,) = self.block_pool.get_new_blocks(1)
        req_blocks[col] = blk
        out = list(out)
        out[col - first] = blk
        return out

    def pop_blocks_for_free(self, request_id):
        REGISTRY.pop(request_id, None)
        return orig_free(self, request_id)

    MambaManager.get_num_blocks_to_allocate = get_num_blocks_to_allocate
    MambaManager.allocate_new_blocks = allocate_new_blocks
    MambaManager.pop_blocks_for_free = pop_blocks_for_free
    MambaManager._qwen36_onestep = True
