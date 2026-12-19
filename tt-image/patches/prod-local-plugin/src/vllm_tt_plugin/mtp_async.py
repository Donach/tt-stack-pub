# SPDX-License-Identifier: Apache-2.0
"""QWEN36_MTP_ASYNC: batched MTP speculation (QWEN36_MTP_BATCH, docs/MTP-BATCH.md section 12) under vLLM's
async scheduling. Pure Python (no vllm, no torch, no ttnn): the plugin's scheduler and runner patches call
these, and tests/test_mtp_async.py drives the same functions through a batch-queue simulation.

Why the scheduler goes stale, and by how much. With async scheduling the engine keeps two batches in its
queue (vllm/v1/engine/core.py step_with_batch_queue): step N+1 is scheduled BEFORE update_from_output has
seen step N. vLLM assumes one token per request per step, so for step N+1 the scheduler's
num_computed_tokens is behind the truth by the m_N accepted drafts of step N (0..K), and it catches up when
update_from_output(N) runs (the multi-token commit below). The lag is therefore at most K and never
compounds: at schedule(N+2) the scheduler has seen N, and is behind only by m_{N+1}.

Three things depend on the scheduler's count, and each is fixed here:
1. KV pages. vLLM allocates num_computed + 1 + num_lookahead_tokens positions per decode. The true step
   writes p_true .. p_true + K with p_true <= p_sched + K, so the lookahead must be 2K (K when sync).
2. The runner's prefill/decode split (model_runner._prepare_model_inputs._is_still_prefilling): it
   calls a row "still prefilling" when num_computed + 1 < num_tokens. The runner applies the accepted block
   to its own token count at once, so a row that just accepted m drafts looks m tokens behind: allow the
   row's unreported extras.
3. Preempted requests. A preempted request's num_computed_tokens is reset to 0 and its in-flight output is
   still appended (plugin scheduler.py TTScheduler docstring); advancing it by n-1 would claim n-1 prompt
   positions that the resumed prefill must recompute. Upstream spec decode guards the same way
   (Scheduler.update_from_output: `if request.num_computed_tokens > 0`).
"""

import os

ENV_ASYNC = "QWEN36_MTP_ASYNC"


def enabled() -> bool:
    return os.environ.get(ENV_ASYNC, "0") == "1"


def lookahead_tokens(kcap: int, async_scheduling: bool) -> int:
    """KV lookahead positions every decode reserves: K sync, 2K async (module docstring, point 1)."""
    kcap = int(kcap)
    return 2 * kcap if async_scheduling else kcap


def multi_token_advance(n: int, running: bool, discarding: bool = False) -> int:
    """How far a step that returned n tokens for a request moves num_computed_tokens BEFORE upstream's
    per-token append/stop loop: the n-1 accepted drafts' KV and state were committed on device. A request
    that is no longer RUNNING (preempted: its count was reset for the resumed prefill) or whose frame is a
    forced-reset discard is not advanced."""
    n = int(n)
    if n <= 1 or not running or discarding:
        return 0
    return n - 1


def placeholders_after(placeholders: int, n: int, kept: int, discarding: bool = False) -> int:
    """AsyncScheduler output placeholders after a step's output: one placeholder per scheduled step is
    reserved, and AsyncScheduler subtracts every KEPT token; the patch adds n-1 before and subtracts the
    n-kept trimmed ones after, so the step consumes exactly its one placeholder whatever the stop trimmed.
    A forced-reset discard frame leaves them untouched (AsyncScheduler returns before subtracting)."""
    if discarding:
        return int(placeholders)
    n = int(n)
    if n <= 1:
        return int(placeholders) - int(kept)
    out = int(placeholders) + (n - 1) - int(kept) - (n - int(kept))
    return out


def still_prefilling(num_computed: int, num_prompt: int, num_tokens: int, out_per_step: int = 1,
                     lag: int = 0) -> bool:
    """model_runner._is_still_prefilling with the row's scheduler lag allowed (module docstring, point 2).
    lag = the extra tokens of the row's last speculative step that the scheduler had not seen when it
    built this step (0 under sync scheduling)."""
    return num_computed < num_prompt or num_computed + int(out_per_step) + int(lag) < num_tokens


class LagBook:
    """Per-request extras of the most recent decode step, for the next build's prefill test.

    Under async scheduling the scheduler output of step N+1 was built before it saw step N, and after it
    has seen N (the build of N+2) it lags only by N+1. So exactly the LAST step's extras matter: every step
    output replaces the book (a plain or prefill step clears it)."""

    def __init__(self):
        self._last = {}

    def record(self, req_extras: dict) -> None:
        self._last = {str(k): int(v) for k, v in req_extras.items() if int(v) > 0}

    def clear(self) -> None:
        self._last = {}

    def lag(self, req_id) -> int:
        return self._last.get(str(req_id), 0)

    def snapshot(self) -> dict:
        return dict(self._last)
