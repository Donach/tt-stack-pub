# SPDX-License-Identifier: Apache-2.0
"""Host GDN checkpoints for Qwen36 align-mode prefix caching, PREFILL-CHUNK-END ONLY (the S12 prefix arm).

The scheduler owns physical block IDs; slots are destinations, never cache keys; payloads are independent host
snapshots, immutable after publication. No device imports: the worker supplies the model's snapshot readback.

Differs from patches/prefix-local's PrefixCache (the older synchronous, one-token-per-step arm) in one rule:
checkpoints are taken at PREFILL chunk ends only, never during decode. Batched MTP commits 1..K+1 tokens per decode
step and async scheduling runs the scheduler a step ahead, so a decode step's end is neither known to the host when
the step is built nor ever guaranteed to land on a block boundary. Instead:
  * the scheduler caches GDN (MambaSpec) blocks over the PROMPT only (vllm_tt_plugin.platform's MambaManager
    prompt-only patch), so every cached GDN block is the end of an align-mode prefill chunk, i.e. was checkpointed;
  * a request's live state exists only between its chunks (vLLM's align split prefills a long prompt as a head step
    ending on a block boundary, then the tail); it is dropped at its final chunk, and decode never consults it.

Readbacks: one per checkpointed chunk end (end % block_size == 0) and one per intermediate chunk (its successor
resumes from it). A final chunk that ends off-boundary costs nothing.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Checkpoint:
    group: int
    end: int
    state: tuple


@dataclass(frozen=True)
class PrefixPlan:
    request_id: str
    start: int
    end: int
    hit: int  # the request's prefix-cache hit (its first chunk's start), block-aligned; 0 = cold
    final: bool  # this chunk ends the request's computed range (end == its token count)
    cacheable: bool  # end is a block boundary inside the prompt: the scheduler caches this GDN block (prompt-only)
    destinations: tuple
    state: tuple | None  # the snapshot to resume from (start > 0), else None
    checkpoint: bool  # read this row's state back after the step
    # QWEN36_PREFIX_ONESTEP: a final chunk that crosses its prompt's last block boundary `mid` (start < mid < end,
    # mid <= prompt) and whose GDN column mid // block - 1 holds real ids: the model checkpoints the state at `mid`
    # between the row's head and tail inside the step, stored on mid_destinations. 0 / () otherwise.
    mid: int = 0
    mid_destinations: tuple = ()


def snapshot_bound(num_blocks, max_live, state_ids=None):
    """The most distinct snapshots PrefixCache can ever hold: every cached checkpoint pins a non-null block of the
    pool in each GDN group (so at most num_blocks - 1 of them), and live states are at most one per running request
    (max_num_seqs; a live state that is also cached shares its layers and counts once). A budget at or above this
    bound can never be exceeded, so _budget's refusal is unreachable.

    QWEN36_GDN_ID_POOL: the GDN groups own a separate range of `state_ids` block ids (no null block in it), which
    then replaces num_blocks - 1 (cached checkpoints pin GDN-range ids only)."""
    cached = int(num_blocks) - 1 if state_ids is None else int(state_ids)
    return cached + int(max_live)


def resolve_budget(env_value, num_blocks, max_live, state_ids=None):
    """QWEN36_PREFIX_MAX_SNAPSHOTS: unset / "" / "auto" -> snapshot_bound; an explicit value must be >= the bound,
    else the server refuses AT BOOT (a smaller budget is reachable by a full pool and would abort a serving engine)."""
    bound = snapshot_bound(num_blocks, max_live, state_ids)
    v = (env_value or "").strip().lower()
    if v in ("", "auto"):
        return bound, "auto"
    n = int(v)
    if n < bound:
        raise RuntimeError(
            f"QWEN36_PREFIX_MAX_SNAPSHOTS={n} is below the reachable worst case {bound} "
            f"(= {f'{num_blocks} pool blocks - 1' if state_ids is None else f'{state_ids} GDN block ids'}"
            f" + {max_live} live requests): a full prefix pool would exceed it and "
            f"abort the engine. Unset it or set 'auto' (host RSS ~{bound * 75.75 / 1024:.1f} GiB at 75.75 MiB/snapshot).")
    return n, "explicit"


class PrefixCache:
    def __init__(self, groups, block_size, num_blocks, max_snapshots=16, max_live=None, host_tier=False,
                 gdn_ids=None, onestep=False):
        """num_blocks: the scheduler's block id space. gdn_ids: QWEN36_GDN_ID_POOL's GDN range (lo, hi), which must
        end at num_blocks; GDN tables, CoW copies and adopt() are then checked to lie in it (invalidations may name
        attention ids too). None = one shared pool (stock)."""
        indices = [i for layers in groups.values() for i in layers]
        if sorted(indices) != list(range(48)):
            raise RuntimeError("prefix cache requires exactly 48 distinct GDN layers")
        if block_size < 2048 or block_size % 2048 or num_blocks < 2 or max_snapshots < 1:
            raise RuntimeError("prefix cache requires shared-prefix-scale alignment and a positive budget")
        if gdn_ids is not None:
            lo, hi = (int(x) for x in gdn_ids)
            if not 1 < lo < hi == num_blocks:
                raise RuntimeError(f"GDN id range {gdn_ids} must be a tail [lo, {num_blocks}) above the null block")
            gdn_ids = (lo, hi)
        self.gdn_ids = gdn_ids
        state_ids = None if gdn_ids is None else gdn_ids[1] - gdn_ids[0]
        if max_live is not None and max_snapshots < snapshot_bound(num_blocks, max_live, state_ids):
            raise RuntimeError(f"prefix snapshot budget {max_snapshots} is below the reachable worst case "
                               f"{snapshot_bound(num_blocks, max_live, state_ids)}")
        self.max_live = max_live
        self.groups = dict(groups)
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_snapshots = max_snapshots
        self.cached = {}  # physical block -> Checkpoint
        self.live = {}  # request id -> (end, state, hit): between a request's prefill chunks only
        self.stats = {"checkpoints": 0, "resumes": 0, "continuations": 0, "cold": 0, "adopted": 0}
        # QWEN36_KV_HOST_TIER: the OffloadingConnector's metadata rides on every scheduler output, and a load
        # re-registers a host-tier checkpoint on a fresh block (adopt). Off: connectors stay refused.
        self.host_tier = bool(host_tier)
        # QWEN36_PREFIX_ONESTEP: plan mid-step checkpoints (prefix_onestep.py). Off: prepare() never looks.
        self.onestep = bool(onestep)

    def _block(self, block):
        block = int(block)
        if not 0 < block < self.num_blocks:
            raise RuntimeError(f"invalid or null prefix block ID: {block}")
        return block

    def _gdn_block(self, block):
        """A GDN-group block: under QWEN36_GDN_ID_POOL it must lie in the GDN id range."""
        block = self._block(block)
        if self.gdn_ids is not None and not self.gdn_ids[0] <= block < self.gdn_ids[1]:
            raise RuntimeError(f"GDN block ID {block} outside the GDN id range [{self.gdn_ids[0]}, {self.gdn_ids[1]})")
        return block

    def snapshots_held(self, cached=None, live=None):
        """Distinct snapshots held (a layer tuple shared by cached and live entries, or by CoW aliases, counts once)."""
        cached = self.cached if cached is None else cached
        live = self.live if live is None else live
        layers = {id(layer) for cp in cached.values() for layer in cp.state}
        layers.update(id(layer) for _, state, _ in live.values() for layer in state)
        return -(-len(layers) // 48)

    def _budget(self, cached, live):
        # Never silently evict behind vLLM: eviction is vLLM's (invalidated_block_ids). Size max_snapshots to the
        # pool (num_blocks), which no workload can exceed: every cached checkpoint pins a block in each GDN group.
        layers = {id(layer) for cp in cached.values() for layer in cp.state}
        layers.update(id(layer) for _, state, _ in live.values() for layer in state)
        if len(layers) > self.max_snapshots * 48:
            raise RuntimeError("host prefix snapshot budget exhausted; reset cache or increase explicit budget")

    def consume(self, output):
        if not hasattr(output, "invalidated_block_ids"):
            raise RuntimeError("missing vLLM block-invalidation hook")
        # Encoder (image/video) work is allowed: a media request's checkpoints are keyed by its own physical blocks,
        # whose vLLM block hashes carry the media hashes, and media requests never READ the cache
        # (skip_reading_prefix_cache, platform._install_media_input_processor_patch); a request split across
        # scheduler steps resumes from its own live state like any chunked prompt.
        if ((getattr(output, "kv_connector_metadata", None) is not None and not self.host_tier)
                or getattr(output, "ec_connector_metadata", None) is not None
                or getattr(output, "scheduled_spec_decode_tokens", {})):
            raise RuntimeError("prefix cache does not support connectors or vLLM speculation")
        invalid = [self._block(b) for b in (output.invalidated_block_ids or ())]
        copies = []
        for src, dst in (output.kv_cache_block_copies or ()):
            src, dst = self._gdn_block(src), self._gdn_block(dst)
            cp = self.cached.get(src)
            if cp is None:
                raise RuntimeError("unknown CoW copy source (attention copies are not supported)")
            if src == dst or any(b == dst for b, _ in copies):
                raise RuntimeError("ambiguous CoW copy destination")
            copies.append((dst, cp))
        cached = dict(self.cached)
        for block in invalid:
            cached.pop(block, None)
        for dst, cp in copies:
            cached[dst] = cp
        retired = (set(output.finished_req_ids)
                   | set(output.preempted_req_ids or ())
                   | set(output.scheduled_cached_reqs.resumed_req_ids))
        live = {r: s for r, s in self.live.items() if r not in retired}
        self._budget(cached, live)
        self.cached, self.live = cached, live

    def adopt(self, block, checkpoint):
        """QWEN36_KV_HOST_TIER load: register a host-tier checkpoint (immutable host tensors) on device block `block`,
        which the scheduler just allocated for a request in WAITING_FOR_REMOTE_KVS. Runs after this step's consume()
        (so an invalidation of the block's previous owner is already applied) and before the request is scheduled."""
        if not self.host_tier:
            raise RuntimeError("prefix cache adopt() without the host tier")
        block = self._gdn_block(block)
        if not isinstance(checkpoint, Checkpoint) or checkpoint.group not in self.groups:
            raise RuntimeError("adopt() needs a Checkpoint of a known GDN group")
        if len(checkpoint.state) != len(self.groups[checkpoint.group]) or checkpoint.end % self.block_size:
            raise RuntimeError("adopted checkpoint does not match its group / block grid")
        cached = dict(self.cached)
        cached[block] = checkpoint
        self._budget(cached, self.live)
        self.cached = cached
        self.stats["adopted"] += 1

    def prepare(self, request_ids, starts, ends, totals, prompts, tables):
        """One PREFILL step. totals[row] = the request's token count (a chunk with end == total is its final one);
        prompts[row] = its prompt length (the scheduler caches GDN blocks up to it only, so a checkpoint past it would
        never be resumed from nor invalidated: it is not kept)."""
        n = len(request_ids)
        if (len(set(request_ids)) != n or len(starts) != n or len(ends) != n or len(totals) != n
                or len(prompts) != n
                or set(tables) != set(self.groups)
                or any(len(t) != n for t in tables.values())):
            raise RuntimeError("prefix request/group row mismatch")
        plans = []
        for row, req in enumerate(request_ids):
            start, end, total = int(starts[row]), int(ends[row]), int(totals[row])
            if not 0 <= start < end <= total:
                raise RuntimeError(f"invalid prefix token position range {start}..{end} of {total}")
            if start % self.block_size:
                raise RuntimeError(
                    f"Qwen prefix chunk must start on a block boundary: start={start}, block {self.block_size}")
            state = None
            if req in self.live:
                previous, state, hit = self.live[req]
                if previous != start:
                    raise RuntimeError(f"live prefix position mismatch: {req} ended at {previous}, resumes at {start}")
                self.stats["continuations"] += 1
            elif start:
                hit = start
                layers = [None] * 48
                for group, indices in self.groups.items():
                    col = (start - 1) // self.block_size
                    if col >= len(tables[group][row]):
                        raise RuntimeError("missing source block column")
                    block = self._gdn_block(tables[group][row][col])
                    cp = self.cached.get(block)
                    if cp is None:
                        raise RuntimeError("missing prefix snapshot for request-owned block")
                    if cp.group != group:
                        raise RuntimeError("prefix snapshot group mismatch")
                    if cp.end != start:
                        raise RuntimeError("prefix snapshot position mismatch (partial block is not full)")
                    for i, layer in zip(indices, cp.state, strict=True):
                        layers[i] = layer
                state = tuple(layers)
                self.stats["resumes"] += 1
            else:
                hit = 0
                self.stats["cold"] += 1
            final = end == total
            destinations = []
            for group in self.groups:
                col = (end - 1) // self.block_size
                if col >= len(tables[group][row]):
                    raise RuntimeError("missing destination block column")
                destinations.append((group, self._gdn_block(tables[group][row][col])))
            cacheable = end % self.block_size == 0 and end <= int(prompts[row])
            checkpoint = cacheable or not final
            mid, mid_destinations = 0, ()
            if self.onestep and final and not cacheable:
                cp = min(end, int(prompts[row])) // self.block_size * self.block_size
                if cp > start:
                    col = cp // self.block_size - 1
                    ids = [(group, int(tables[group][row][col])) if col < len(tables[group][row]) else (group, 0)
                           for group in self.groups]
                    real = [b != 0 for _, b in ids]
                    if any(real) and not all(real):
                        raise RuntimeError(f"QWEN36_PREFIX_ONESTEP: GDN groups disagree on the checkpoint column {col} "
                                           f"of {req}: {ids}")
                    if all(real):
                        mid = cp
                        mid_destinations = tuple((group, self._gdn_block(b)) for group, b in ids)
            plans.append(PrefixPlan(req, start, end, hit, final, cacheable, tuple(destinations), state, checkpoint,
                                    mid, mid_destinations))
        destinations = [b for p in plans if p.cacheable for _, b in p.destinations]
        destinations += [b for p in plans if p.mid for _, b in p.mid_destinations]
        if len(set(destinations)) != len(destinations):
            raise RuntimeError("scheduled requests share a writable GDN block")
        return plans

    def complete(self, plans, snapshots, mids=None):
        """snapshots: one per plan with checkpoint, in plan order (the runner reads back exactly those slots).
        mids (QWEN36_PREFIX_ONESTEP): request id -> the snapshot the model took at plan.mid, for every plan with mid."""
        wanted = [p for p in plans if p.checkpoint]
        if len(wanted) != len(snapshots) or any(len(s) != 48 for s in snapshots):
            raise RuntimeError("incomplete GDN snapshot")
        mids = dict(mids or {})
        if set(mids) != {p.request_id for p in plans if p.mid} or any(len(s) != 48 for s in mids.values()):
            raise RuntimeError(f"QWEN36_PREFIX_ONESTEP: mid-step checkpoints {sorted(mids)} do not match the planned "
                               f"{sorted(p.request_id for p in plans if p.mid)}")
        taken = dict(zip((p.request_id for p in wanted), snapshots, strict=True))
        cached, live = dict(self.cached), dict(self.live)
        for plan in plans:
            snapshot = taken.get(plan.request_id)
            live.pop(plan.request_id, None)
            if snapshot is None:
                if not plan.final:
                    raise RuntimeError("an intermediate prefill chunk must be checkpointed")
                continue
            state = tuple(snapshot)
            if not plan.final:
                live[plan.request_id] = (plan.end, state, plan.hit)
            if plan.cacheable:
                for group, block in plan.destinations:
                    cached[block] = Checkpoint(group, plan.end, tuple(state[i] for i in self.groups[group]))
                self.stats["checkpoints"] += 1
        for plan in plans:
            if plan.mid:
                state = tuple(mids[plan.request_id])
                for group, block in plan.mid_destinations:
                    cached[block] = Checkpoint(group, plan.mid, tuple(state[i] for i in self.groups[group]))
                self.stats["checkpoints"] += 1
                self.stats["onestep"] = self.stats.get("onestep", 0) + 1
        self._budget(cached, live)
        self.cached, self.live = cached, live
