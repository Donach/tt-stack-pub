"""RTXOPT_PROB_DRAFT=1: sampling-aware probabilistic MTP drafts from a local top-k of the reduced draft head.

Stock vLLM 0.32 drafts greedily under `use_local_argmax_reduction` (our RTXOPT_DRAFT_VOCAB head), and the rejection
sampler treats each draft as one-hot. At T=1.0/top_p .95/top_k 20 a one-hot draft is accepted with probability
p(draft) only. This lever draws each draft token for a sampling request (T>0) from the request's own truncated
distribution q and stores exactly that q for the stock rejection sampler, which then accepts with min(1, p/q) and
resamples from max(p-q, 0). The output distribution stays exactly p for any q; only the acceptance moves
(sum_x min(p(x), q(x)) instead of p(draft)).

Per draft step (all static shapes, so the draft passes stay in their CUDA graphs):
 1. each TP rank takes the top KLOC (RTXOPT_PROB_DRAFT_K, default 20, max 64) of its shard of the reduced draft head
    (the balanced dv sub-matrix `_install_dv` builds, or lever E's head under RTXOPT_DRAFT_HEAD_Q), plus its local
    max (the greedy candidate, exactly as the stock local-argmax path computes it);
 2. one all_gather of [rows, 2*(KLOC+1)] fp32 (values, ids), as LogitsProcessor.get_top_k_tokens does;
 3. per row the global top KLOC, cut to k_req = min(request top_k, KLOC) (no top_k: KLOC);
 4. temperature, then top_p on the sorted top-k (keep the smallest prefix whose mass reaches top_p, as vLLM's
    top-p: a token stays iff the mass of the tokens strictly above it is < top_p);
 5. Gumbel-max over the kept set with vLLM's own noise (gumbel_noised_argmax: request seed, position, draft salt,
    fp64 setting, keyed by the global token id), so a draft is the draw stock gumbel_sample would make on a
    full-vocab row masked to the kept set;
 6. write: scatter -inf back to the ids this (request slot, draft step) wrote last time (a [slots, K, KLOC] id
    buffer), then scatter the kept PRE-temperature fp32 logits at their ids. The draft_logits buffer is fp32 filled
    with -inf, so every unwritten column means q=0, and the rejection kernel's softmax(draft_logits / T) is exactly the
    q of step 5 (same fp32 values, same `x / temp` Triton division).
Greedy rows (T=0) return the stock local-argmax token, bit-identical to the control; the rejection kernel never
reads draft_logits for them.

Padded CUDA-graph rows (idx_mapping == -1) write to one extra sink slot appended to draft_logits, which the
rejection sampler never indexes. Graph capture runs the draft with idx_mapping zeroed (duplicate slot 0), so the
buffers are reset to -inf / -1 after GPUModelRunner.capture_model.

Preconditions (refused at load): `draft_sample_method: probabilistic` and `use_local_argmax_reduction: true` in
--speculative-config; a reduced draft head on the model (RTXOPT_DRAFT_VOCAB > 0, or lever E's
`_rtxopt_draft_local_logits` under RTXOPT_DRAFT_HEAD_Q); RTXOPT_DRAFT_VOCAB_MAX_ROWS = 0; no draft watermarking;
1 <= KLOC <= 64; the V2 GPU model runner. Banner, once per TP worker:
  RTXOPT_PROB_DRAFT engaged (pid N) kloc=<k> dv=<N> ...
"""
import os
import sys

import torch

KMAX = 64
NEG_INF = float("-inf")


def kloc_from_env():
    k = int(os.environ.get("RTXOPT_PROB_DRAFT_K", "20") or 20)
    if not 1 <= k <= KMAX:
        raise ValueError(f"RTXOPT_PROB_DRAFT_K={k}: must be in [1, {KMAX}]")
    return k


# ---------------------------------------------------------------------------------------------------------------
# The math, in plain torch (CPU-testable; tests/test_prob_draft_ref.py runs these same functions).
# ---------------------------------------------------------------------------------------------------------------
def local_candidates(logits, gid, kloc):
    """One rank's candidates. logits [rows, m] (head dtype, pads -inf), gid [m] int64 global ids (-1 pads).
    Returns the all_gather payload [rows, 2*(kloc+1)] fp32: kloc top values, the local max value, kloc ids, the
    local argmax id. The max/argmax are computed exactly as the stock local-argmax head does (`logits.max(dim=-1)`,
    first index on ties), so the greedy draft stays bit-identical; ids are exact in fp32 (vocab < 2**24)."""
    v, i = logits.topk(kloc, dim=-1)
    vmax, imax = logits.max(dim=-1)
    return torch.cat([v.float(), vmax.float().unsqueeze(-1), gid[i].float(), gid[imax].float().unsqueeze(-1)], dim=-1)


def merge_candidates(gathered, tp, kloc):
    """gathered [rows, tp*2*(kloc+1)] (all_gather along the last dim). Returns vals [rows, tp*kloc] fp32,
    ids [rows, tp*kloc] int64, greedy [rows] int64. The greedy reduction is the stock one: argmax over the ranks'
    max values (first rank on ties), then that rank's argmax id."""
    rows = gathered.shape[0]
    g = gathered.view(rows, tp, 2 * (kloc + 1))
    vals = g[:, :, :kloc].reshape(rows, tp * kloc)
    ids = g[:, :, kloc + 1:2 * kloc + 1].reshape(rows, tp * kloc).to(torch.int64)
    r = g[:, :, kloc].argmax(dim=-1, keepdim=True)
    greedy = g[:, :, 2 * kloc + 1].gather(dim=-1, index=r).squeeze(-1).to(torch.int64)
    return vals, ids, greedy


def truncate(vals, ids, temp, top_k, top_p, kloc):
    """The request's truncated draft distribution on the merged candidates.
    vals/ids [rows, C] (C >= kloc), temp/top_p [rows] fp32, top_k [rows] int (vocab_size when unset).
    Returns kept [rows, kloc] fp32 PRE-temperature logits (-inf = not in q) and kept_ids [rows, kloc] int64
    (-1 = not in q). q = softmax(kept / T) over the kept entries."""
    v, j = vals.topk(kloc, dim=-1)                      # sorted descending
    i = ids.gather(-1, j)
    rank = torch.arange(kloc, device=vals.device)
    k_req = top_k.to(torch.int64).clamp(1, kloc)
    keep = (rank.unsqueeze(0) < k_req.unsqueeze(-1)) & (v > NEG_INF) & (i >= 0)
    t = torch.where(temp > 0, temp, torch.ones_like(temp)).unsqueeze(-1)
    s = torch.where(keep, v / t, torch.full_like(v, NEG_INF))
    p = torch.softmax(s, dim=-1)
    above = torch.cumsum(p, dim=-1) - p                 # mass strictly above each sorted entry
    keep = keep & ((above < top_p.unsqueeze(-1)) | (rank.unsqueeze(0) == 0))
    kept = torch.where(keep, v, torch.full_like(v, NEG_INF))
    kept_ids = torch.where(keep, i, torch.full_like(i, -1))
    return kept, kept_ids


def gumbel_pick_ref(kept, kept_ids, temp, greedy, noise):
    """CPU reference of step 5 with caller-supplied Gumbel noise [rows, kloc] (or [n, kloc] broadcast)."""
    t = torch.where(temp > 0, temp, torch.ones_like(temp)).unsqueeze(-1)
    score = torch.where(kept_ids >= 0, kept / t + noise, torch.full_like(kept, NEG_INF))
    tok = kept_ids.gather(-1, score.argmax(dim=-1, keepdim=True)).squeeze(-1)
    return torch.where(temp > 0, tok, greedy)


def write_q(draft_logits, prev_ids, req_w, col, kept, kept_ids):
    """Step 6. draft_logits [slots+1, K, V] fp32 (last slot = sink), prev_ids [(slots+1)*K, kloc] int64,
    req_w [rows] int64 (slot, or the sink slot for padded rows), col: the draft step (int or 0-dim tensor).
    Clears the columns this (slot, col) wrote last time, writes the kept pre-temperature logits, records the ids.
    Two kernels in stream order, so a column both cleared and rewritten ends up rewritten."""
    nslot, ncol, vocab = draft_logits.shape
    flat = draft_logits.view(-1)
    row = req_w * ncol + col                            # [rows]
    base = (row * vocab).unsqueeze(-1)
    sink = ((nslot - 1) * ncol + col) * vocab           # any column of the sink slot
    old = prev_ids.index_select(0, row)
    flat.index_fill_(0, torch.where(old >= 0, base + old, sink + torch.zeros_like(old)).view(-1), NEG_INF)
    new = torch.where(kept_ids >= 0, base + kept_ids, sink + torch.zeros_like(kept_ids))
    flat.index_put_((new.view(-1),), torch.where(kept_ids >= 0, kept, torch.full_like(kept, NEG_INF)).view(-1))
    prev_ids.index_copy_(0, row, kept_ids)


# ---------------------------------------------------------------------------------------------------------------
# Step 5 on the GPU: vLLM's own Gumbel-max (vllm/v1/worker/gpu/sample/gumbel.py) over the kept set.
# ---------------------------------------------------------------------------------------------------------------
# Defined at module level (Triton resolves the helper through the kernel's globals). prob_draft is imported by the
# speculator patch after vllm.v1.worker.gpu.spec_decode.speculator executed, so both imports are already loaded; on
# a host without vLLM (the CPU test) the kernel is simply absent.
try:
    from vllm.triton_utils import tl, triton
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _prob_draft_gumbel_kernel(out_ptr, kept_ptr, ids_ptr, idx_mapping_ptr, temp_ptr, seeds_ptr, pos_ptr,
                                  greedy_ptr, KLOC: tl.constexpr, BLOCK: tl.constexpr, USE_FP64: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + row).to(tl.int64)
        valid = req >= 0
        temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
        seed = tl.load(seeds_ptr + req, mask=valid, other=0)
        pos = tl.load(pos_ptr + row)
        off = tl.arange(0, BLOCK)
        m = off < KLOC
        ids = tl.load(ids_ptr + row * KLOC + off, mask=m, other=-1)
        kept = tl.load(kept_ptr + row * KLOC + off, mask=m, other=float("-inf")).to(tl.float32)
        keep = m & (ids >= 0)
        kept = tl.where(keep, kept, float("-inf"))
        # The call stock gumbel_block_argmax makes: logits / temp, noise keyed by the token id, the draft salt.
        _, j = gumbel_noised_argmax(kept, ids, keep, seed, pos, temp, IS_DRAFTING=True, USE_FP64=USE_FP64,
                                    APPLY_TEMPERATURE=True)
        tok = tl.sum(tl.where(off == j, ids, 0), axis=0)
        greedy = tl.load(greedy_ptr + row)
        tok = tl.where(temp == 0.0, greedy, tok)
        tl.store(out_ptr + row, tok)


def gumbel_pick(kept, kept_ids, idx_mapping, temperature, seeds, pos, greedy, use_fp64):
    """kept/kept_ids [rows, kloc], idx_mapping [rows] (-1 = padded), temperature/seeds [slots], pos [rows],
    greedy [rows]. Returns the draft tokens [rows] int64."""
    if triton is None:
        raise RuntimeError("RTXOPT_PROB_DRAFT: vllm.triton_utils / gumbel_noised_argmax not importable")
    rows, kloc = kept.shape
    out = torch.empty(rows, dtype=torch.int64, device=kept.device)
    _prob_draft_gumbel_kernel[(rows,)](out, kept.contiguous(), kept_ids.contiguous(), idx_mapping.contiguous(), temperature, seeds,
                  pos.contiguous(), greedy.contiguous(), KLOC=kloc, BLOCK=triton.next_power_of_2(kloc),
                  USE_FP64=use_fp64, num_warps=1)
    return out


# ---------------------------------------------------------------------------------------------------------------
# vLLM 0.32 patches (registered by sitecustomize.py when RTXOPT_PROB_DRAFT=1).
# ---------------------------------------------------------------------------------------------------------------
class _State:
    pass


def _refuse(msg):
    raise RuntimeError(f"RTXOPT_PROB_DRAFT refused: {msg}")


def _head(model):
    """(local_logits(hidden) -> (logits [rows, m], gid [m]), tp, rank, dv size, head name)."""
    if os.environ.get("RTXOPT_DRAFT_HEAD_Q"):
        fn = getattr(model, "_rtxopt_draft_local_logits", None)
        info = getattr(model, "_rtxopt_draft_head_info", None)
        if fn is None or info is None:
            _refuse("RTXOPT_DRAFT_HEAD_Q is set but the model has no _rtxopt_draft_local_logits/_rtxopt_draft_head_info "
                    "(lever E's quantized draft head)")
        return fn, int(info["tp"]), int(info["rank"]), int(info.get("size", 0)), "q"
    dv = getattr(model, "_rtxopt_dv", None)
    if dv is None:
        _refuse("no reduced draft head on the model: needs RTXOPT_DRAFT_VOCAB > 0 (sitecustomize _install_dv) or "
                "lever E (RTXOPT_DRAFT_HEAD_Q)")
    gid = dv["gid"]
    fn = dv["local_logits"]
    return (lambda h: (fn(h), gid)), int(dv["tp"]), int(dv["rank"]), int(dv["size"]), "dv"


def _setup(self):
    sc = self.speculative_config
    if sc.draft_sample_method != "probabilistic":
        _refuse(f"draft_sample_method={sc.draft_sample_method!r}; the arm needs "
                "SPEC_EXTRA='\"draft_sample_method\":\"probabilistic\"'")
    if not self.use_local_argmax_reduction:
        _refuse("needs use_local_argmax_reduction: true (SPEC_LAR=1)")
    if int(os.environ.get("RTXOPT_DRAFT_VOCAB_MAX_ROWS", "0") or 0):
        _refuse("RTXOPT_DRAFT_VOCAB_MAX_ROWS must be 0 (the full-head fallback would break greedy invariance)")
    if self.draft_watermarker is not None:
        _refuse("draft watermarking samples through its own sampler")
    if self.draft_logits is None:
        _refuse("draft_logits was not allocated")
    if triton is None:  # the import at the top fell back; fail the boot here, not inside the first draft graph capture
        _refuse("vllm.triton_utils / vllm.v1.worker.gpu.sample.gumbel.gumbel_noised_argmax not importable")
    kloc = kloc_from_env()
    local_logits, tp, rank, size, head = _head(self.model)
    nslot, ncol, vocab = self.draft_logits.shape
    dev = self.draft_logits.device
    # One extra sink slot for padded rows; fp32, -inf = q 0.
    old = self.draft_logits
    self.draft_logits = None
    del old
    self.draft_logits = torch.full((nslot + 1, ncol, vocab), NEG_INF, dtype=torch.float32, device=dev)
    torch.cuda.empty_cache()
    st = _State()
    st.kloc, st.tp, st.rank, st.size, st.head = kloc, tp, rank, size, head
    st.local_logits = local_logits
    st.nslot = nslot
    st.vocab = vocab
    st.prev_ids = torch.full(((nslot + 1) * ncol, kloc), -1, dtype=torch.int64, device=dev)
    st.top_k = torch.full((nslot,), vocab, dtype=torch.int32, device=dev)
    st.top_p = torch.ones(nslot, dtype=torch.float32, device=dev)
    st.sampling_states = None
    if tp > 1:
        from vllm.distributed import tensor_model_parallel_all_gather
        st.all_gather = tensor_model_parallel_all_gather
    else:
        st.all_gather = None
    self._rtxopt_pd = st
    mb = (self.draft_logits.numel() * 4 + st.prev_ids.numel() * 8) / 2**20
    print(f"RTXOPT_PROB_DRAFT engaged (pid {os.getpid()}) kloc={kloc} dv={size} head={head} rank={rank} tp={tp} "
          f"draft_logits=[{nslot + 1},{ncol},{vocab}] fp32 mb={mb:.1f}", file=sys.stderr, flush=True)


def reset(self):
    st = getattr(self, "_rtxopt_pd", None)
    if st is not None:
        self.draft_logits.fill_(NEG_INF)
        st.prev_ids.fill_(-1)


def sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step, draft_logits):
    st = self._rtxopt_pd
    logits, gid = st.local_logits(hidden_states)
    payload = local_candidates(logits, gid, st.kloc)
    gathered = payload if st.all_gather is None else st.all_gather(payload, dim=-1)
    vals, ids, greedy = merge_candidates(gathered, st.tp, st.kloc)
    req_r = idx_mapping.clamp(min=0)
    kept, kept_ids = truncate(vals, ids, temperature[req_r], st.top_k[req_r], st.top_p[req_r], st.kloc)
    tok = gumbel_pick(kept, kept_ids, idx_mapping, temperature, seeds, sample_src_positions, greedy,
                      self.use_fp64_gumbel)
    req_w = torch.where(idx_mapping >= 0, idx_mapping, torch.full_like(idx_mapping, st.nslot))
    write_q(draft_logits, st.prev_ids, req_w, draft_step, kept, kept_ids)
    return tok


def patch_speculator(mod):
    cls = mod.DraftModelSpeculator
    if getattr(cls, "_rtxopt_pd_patched", False):
        return
    o_spec, o_val, o_load = cls.draft_logits_spec, cls._validate_local_argmax_reduction, cls.load_model
    o_copy, o_sample = cls._copy_request_inputs, cls.sample_draft

    def draft_logits_spec(self, vllm_config):
        if self.speculative_config.draft_sample_method == "probabilistic":
            return torch.float32, NEG_INF
        return o_spec(self, vllm_config)

    def _validate_local_argmax_reduction(self):
        if self.use_local_argmax_reduction and self.speculative_config.draft_sample_method == "probabilistic":
            if not hasattr(self.model, "get_top_tokens"):
                _refuse(f"draft model {type(self.model).__name__} has no get_top_tokens()")
            return
        return o_val(self)

    def load_model(self, target_model):
        o_load(self, target_model)
        _setup(self)

    def _copy_request_inputs(self, num_reqs, idx_mapping, temperature, seeds, *a, **kw):
        o_copy(self, num_reqs, idx_mapping, temperature, seeds, *a, **kw)
        st = getattr(self, "_rtxopt_pd", None)
        if st is None:
            return
        ss = st.sampling_states
        if ss is None:
            st.top_k.fill_(st.vocab)
            st.top_p.fill_(1.0)
        else:
            st.top_k.copy_(ss.top_k.gpu[:st.nslot])
            st.top_p.copy_(ss.top_p.gpu[:st.nslot])

    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                     draft_logits, spec_step_idx=0):
        if draft_logits is None or getattr(self, "_rtxopt_pd", None) is None:
            return o_sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                            draft_logits, spec_step_idx)
        return sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                      draft_logits)

    cls.draft_logits_spec = draft_logits_spec
    cls._validate_local_argmax_reduction = _validate_local_argmax_reduction
    cls.load_model = load_model
    cls._copy_request_inputs = _copy_request_inputs
    cls.sample_draft = sample_draft
    cls._rtxopt_pd_patched = True


def patch_runner(mod):
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_pd_patched", False):
        return
    o_load, o_cap = cls.load_model, cls.capture_model

    def load_model(self, *a, **kw):
        o_load(self, *a, **kw)
        spec = getattr(self, "speculator", None)
        st = getattr(spec, "_rtxopt_pd", None)
        if st is None:
            _refuse(f"the V2 runner's speculator ({type(spec).__name__}) was not set up (MTP with a "
                    "DraftModelSpeculator needed)")
        sampler = getattr(self, "sampler", None)
        if sampler is None or not hasattr(sampler, "sampling_states"):
            _refuse("no sampler.sampling_states on the runner (top_k/top_p source)")
        st.sampling_states = sampler.sampling_states
        print(f"RTXOPT_PROB_DRAFT runner plumbed (pid {os.getpid()}): top_k/top_p from sampler.sampling_states",
              file=sys.stderr, flush=True)

    def capture_model(self, *a, **kw):
        r = o_cap(self, *a, **kw)
        reset(self.speculator)   # capture ran the draft with idx_mapping zeroed (duplicate slot 0)
        return r

    cls.load_model = load_model
    cls.capture_model = capture_model
    cls._rtxopt_pd_patched = True
