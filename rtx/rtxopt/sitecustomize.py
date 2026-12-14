"""rtx-opt levers that need a patch to the installed vLLM 0.32 / Triton 3.7 (PD-SPLIT-DESIGN §9).

decode-serve.sh puts this directory on PYTHONPATH when any RTXOPT_* flag is set, so every Python process of the decode
engine runs it. A meta-path hook waits for the target module to be executed and then patches it; nothing is imported
early. Each patch prints `<FLAG> engaged` once per process (the arm banner).

RTXOPT_TRITON_FP8=1  fp8 e4m3 KV (the TTHandoffConnector's import format) on the TRITON_ATTN backend on sm_86.
  vLLM refuses it below SM89 (`triton_attn.py`, "native FP8 (fp8e4nv) requires SM89+") and Triton drops fp8e4nv from
  the supported fp8 types below SM89. The attention kernel only converts the KV tile to bf16 (Q stays bf16, the
  per-tensor scale is 1.0), which Triton lowers in software on sm_86. Why: TRITON_ATTN declares cudagraph support
  ALWAYS, FlashInfer on sm_86 only UNIFORM_SINGLE_TOKEN_DECODE, which forces PIECEWISE graphs with spec decode.
RTXOPT_DRAFT_VOCAB=N  the MTP drafter's greedy head reads only N vocab rows (FR-Spec reduced draft head, TT's dv64k):
  the special ids first, then the most frequent ids of `thinkingcap-freq-rank.npy` (RTXOPT_DRAFT_VOCAB_FILE). Each TP
  rank holds N/4 of the rows (balanced, assembled at load), so a draft pass reads N/4 rows instead of 62,080.
  Needs `use_local_argmax_reduction: true` in the speculative config (the draft head is then `get_top_tokens`).
  Lossless for the output distribution: drafts are greedy, the rejection sampler treats them as one-hot, so only the
  acceptance can change (a target token outside the N ids can no longer be drafted).
  RTXOPT_DRAFT_VOCAB_MAX_ROWS=M (default 0 = always): use the reduced head only when the draft batch has <= M rows
  (padded requests) and the full head above that, where the acceptance loss outweighs the saved bytes. The branch is
  on a static shape, so every captured CUDA graph size bakes in one head.
RTXOPT_FI_FA2_SPEC=1  load vllm/v1/attention/backends/flashinfer.py from overlay/ (= 0.32.0 + vllm#60532, built by
  build-overlay.sh): below SM90 FlashInfer decodes the uniform K+1-token verify queries with its fa2 decode kernel and
  declares UNIFORM_BATCH, so MTP verify runs as one FULL CUDA graph instead of PIECEWISE. KV stays fp8 in the same
  layout, so the TTHandoffConnector is unaffected.
RTXOPT_SEQLEN_BOUNDS=1  load the 14 modules of overlay-sl/ (= 0.32.0 + #60532 + vllm#57352, build-overlay.sh): the
  FlashInfer builder plans fa2 from CPU lower/upper seq_lens bounds instead of copying seq_lens from the GPU on every
  spec-decode step (a sync that stalls the CPU's preparation of the next step). Implies RTXOPT_FI_FA2_SPEC.
RTXOPT_ATTN_SPLITKV=triton|fi:<N>  split-KV fp8 decode attention for the MTP verify and draft passes (attn_splitkv.py):
  `triton` runs a Triton split-KV kernel for decode-only uniform batches (q_len 1..4, fp8 KV, head_dim 256) in place
  of FlashInfer's fa2 decode, after a warmup self-test against FlashInfer that refuses the boot on a mismatch;
  `fi:<N>` only sets the FlashInfer builder's decode_fixed_split_size to N. Hooks the FlashInfer backend module
  (the overlay one under the defaults); a missing hook target refuses the boot.
RTXOPT_VERIFY_ATTN=1|t16p2|t16|w22p2|w22|p2  lever night-vattn (fi_vattn.py): the MTP verify's decode attention
  (q_len_per_req in RTXOPT_VERIFY_ATTN_QLENS, default 4) is planned with a separately built FlashInfer fa2 module
  whose headers are patched in an overlay copy: t16p2 (= 1) packs the 24 verify rows into two CTA_TILE_Q=16 tiles in
  the 1x4 warp layout and merges the 4 KV-warps in two passes (40 KB smem, 2 CTAs/SM instead of the served 64-row
  tile's 1). Every other attention call keeps the stock module. Fail closed: a per-device self-test against the
  stock module (and the expected tile) runs before the first verify plan; banner
  `RTXOPT_VERIFY_ATTN=<v> engaged (pid N) dev=.. q4:tile=16,max_abs=.. uri=..` per worker.
RTXOPT_FI_PLAN_RING=N  pinned plan-buffer budget of the #57352 FlashInfer builder raised from 8 to N (fi_plan_ring.py):
  removes the per-step cudaEventSynchronize that exposes ~4.4 ms of GPU idle per B8 verify step. Bit-exact.
RTXOPT_PROB_DRAFT=1  sampling-aware probabilistic MTP drafts from a local top-k of the reduced draft head
  (prob_draft.py; RTXOPT_PROB_DRAFT_K, default 20). Needs draft_sample_method: probabilistic and local argmax.
RTXOPT_AR_ASYM=bf16|int8  lever ar-asym-x8 (ar_asym.py): decode-sized bf16 all-reduces of the TP=4 group (2 x numel <=
  RTXOPT_AR_MAX_BYTES, default 409600 = 40 tokens) go to an x8-aware asymmetric two-shot push all-reduce (GPU0's share
  RTXOPT_AR_GPU0_FRAC, default 0); everything else keeps the original FlashInfer PCIe-IPC / NCCL path. Set up and
  self-tested (fail closed) on every worker right after kernel_warmup, before CUDA-graph capture; banner
  `RTXOPT_AR_ASYM=<mode> engaged (pid N) frac0=.. max_bytes=.. selftest=ok ...` per worker.
RTXOPT_AR_PACE=PACE|PACE_REL|PACE_L2|PACE_L3|PACE_L4|PACE_L6  lever ar-pace (ar_pace.py, rtx-night-ar-20261108): the
  FlashInfer PCIe-IPC workspace runs on the fi_ipc_rtx JIT module and every capture size tuned STAGED_RING within
  RTXOPT_AR_PACE_TOKENS (default 4-64) uses kPace* = STAGED_RING with one point-to-point pacing credit per pass instead
  of each full 4-rank barrier (bit-identical); other sizes keep the tuned config. Needs FIPCIE=1. Self-tested bit for
  bit against STAGED_RING at warmup (fail closed); banner `RTXOPT_AR_PACE=<variant> engaged (pid N) ...` per worker.

RTXOPT_DRAFT_HEAD_Q=int8|int4  (lever draft-head-quant, draft_head_q.py; needs RTXOPT_DRAFT_VOCAB=N, SPEC_LAR=1) the
  balanced N-row draft head is built as above, then quantized on device at load (int8 per row / int4 RTN group 128),
  Marlin-repacked, and the bf16 sub-matrix freed before KV profiling; get_top_tokens runs ops.marlin_gemm and keeps the
  balanced (value, gid) argmax. A wider vocab at today's bytes: int8 N=65536 or int4 N=131072 ~ the bf16 N=32768 head.
  Target numerics unchanged (drafts stay greedy). The rank file holds 65,536 ids; for N above what it covers, the rest
  are the unranked ids in ascending id order (N=248320 = the whole vocab). The draft model also gets
  `rtxopt_local_topk(hidden, k)` (global top-k (values, ids) over the reduced head, one all-gather) for lever D.
RTXOPT_LMHEAD_Q8=1 with RTXOPT_DRAFT_HEAD_Q=shared  the target lm_head shard is quantized int8 per row after the V2
  runner's load_model, served through Int8HeadMethod (lm_head.quant_method), and its bf16 storage dropped (freed_mb in
  the banner, the pool in vLLM's "GPU KV cache size" line). The MTP head shares the module, so with
  RTXOPT_DRAFT_VOCAB=0 it reads the same int8 head; with N > 0 its sub-matrix is quantized the same way (int8 per row
  of the same bf16 rows: the same codes and scales as the target's rows). LOSSY for the target (E-share gates).
  Every misconfiguration raises inside the worker (engine start fails), never a silent fallback; so does a seeded
  load-time self-test of each Marlin head against an fp32 reference (draft_head_q.check_head, selfcheck= in banners).
RTXOPT_XQA_SM86=1  verify + draft decode attention through FlashInfer's XQA kernel built for sm_86 (xqa_sm86.py):
  vLLM's XQA decode path (no host plan, no seq_lens readback) opened on sm_86; RTXOPT_XQA_WS_MB (96) workspace.
  Banner `RTXOPT_XQA_SM86 engaged (pid N) ws_mb=96`.
RTXOPT_SMALL_GEMV=1  one-launch split-K Triton GEMV for the bf16 in_proj_ba (48 calls/step, cuBLAS gemm + splitKreduce)
  at M <= 32 (small_gemv.py; RTXOPT_SMALL_GEMV_RE picks the layers). Not bit-exact (fp32 sum order). Banner
  `RTXOPT_SMALL_GEMV engaged (pid N) layers=48 ...`.
RTXOPT_MARLIN_F16ACC=fl|nf|f32  int4 Marlin GEMMs with fp16 tensor-core accumulation (full rate on GA102), bf16 in/out,
  fp16 scales (marlin_f16acc.py, rtxopt_marlin extension built by marlin_f16acc/build.py). LOSSY.
RTXOPT_MARLIN_M32=a8|a8x|f16mma  cheaper tensor math for the int4 Marlin verify GEMMs (marlin_m32.py, imported here so
  the a8 arm sets VLLM_MARLIN_INPUT_DTYPE=int8 before vllm.envs is read; its patches join _PATCHES via register()).
  a8x (marlin_a8x.py): one zp-folded W4A8 buffer, int8 Marlin at M >= RTXOPT_MARLIN_A8_MIN_M, own bf16 kernel below;
  VLLM_MARLIN_INPUT_DTYPE must stay unset. Banner `RTXOPT_MARLIN_M32=a8x engaged (pid N) layers=...`. Failed the
  w7 speed gate (2026-11-08); off unless set.

RTXOPT_SPARSE_VERIFY=1  top-k-sparse target sampling and rejection for the MTP verify (sparse_verify.py): the verify
  logits become the top-KLOC candidates per row (RTXOPT_SPARSE_VERIFY_K, default 32) instead of a full-vocab all-gather,
  and the stock top-k/top-p and rejection kernels run on KLOC+1 columns. Exact for T=0 or top_k <= KLOC; any other
  request (logprobs, penalties, ...) takes the dense path, counted by reason every 1000 verify steps.

RTXOPT_KV4_3D=1  (kv4 lane, kv4_3d.py) with --kv-cache-dtype int4_per_token_head on TRITON_ATTN: the MTP verify (q_len
  2..RTXOPT_KV4_3D_MAXQ, default 4) takes vLLM's 3D split-KV grid instead of the 2D grid (~3 CTAs per rank at B1);
  RTXOPT_KV4_3D_SEGS=N sets the softmax segment count (power of two). Banner `RTXOPT_KV4_3D engaged`. Checked by
  kv4/kv4_3d_test.py (2D vs 3D outputs, timing).

RTXOPT_K8V4=int4|bfp4  (kv4 lane, k8v4.py) with --kv-cache-dtype int4_per_token_head on TRITON_ATTN: the cache holds fp8
  e4m3 K + 4-bit V (int4: vLLM's RHT + per-(token, head) asymmetric V; bfp4: Tenstorrent bfp4_b V, shared exponent per
  16 dims), 388 / 400 B per slot and head instead of fp8's 512, the same for every attention layer and the MTP layer.
  Writer, read kernel (_attn_k8v4, the int4 launcher's signature, so RTXOPT_KV4_3D still applies) and the output RHT
  fix-up are swapped in. Banner `RTXOPT_K8V4 engaged`. Checked by rtxopt/tests/test_k8v4.py.

RTXOPT_TOPK_GATHER=1  top-k gather for the MTP verify logits (topk_gather.py): on a verify step whose every request is
  greedy or has 1 <= top_k <= KLOC (RTXOPT_TOPK_GATHER_K, default 32) and no logprobs/penalties/bias/min_p/..., each TP
  rank sends its top-KLOC (values, ids) in ONE [rows, 2*KLOC] fp32 all-gather instead of the [rows, 62,080] logits
  all-gather, and the full-vocab logits are rebuilt (candidates at their ids, every other column below the smallest
  candidate, RTXOPT_TOPK_GATHER_FILL=floor|ninf); the stock rejection sampler then runs unchanged. Exact for those
  requests; anything else takes the stock path, counted by reason. Boot self-test against the stock all-gather.

RTXOPT_SAMPLE_SPARSE=1  (needs RTXOPT_TOPK_GATHER=1; sample_sparse.py) on TOPK_GATHER's eligible verify steps, top-k/
  top-p, the target/draft log-sum-exp, the rejection test and the Gumbel resample run on the tp*KLOC gathered
  candidates (two Triton kernels) instead of the stock sampler on rebuilt 248,320-wide rows (~0.75 ms/step at B8).
  Same kept sets, same uniforms and same noise keyed by vocab id; thinking-budget forcing via the stock kernel on a
  strided scratch. Boot self-test against vLLM's own kernels on synthetic batches (fail closed). Banner
  `RTXOPT_SAMPLE_SPARSE engaged ...`.

RTXOPT_EMBED_HOST=1  lever embed-host (embed_host.py): the target's input embedding shard (62,080 x 5120 bf16 = 606 MiB per
  rank, shared with the MTP draft) moves to pinned host RAM and the Parameter becomes a UVA (zero-copy) CUDA view of
  it, after GPUModelRunner.load_model and before KV profiling, so the pool grows by ~66k tokens. The fused
  vocab-parallel gather + all-reduce are unchanged (bit-identical, self-tested at load: host copy vs device shard and
  layer forward before/after, fail closed). Each decode lookup reads its <= 32 rows over PCIe (no sync, graph-safe).
  Banner `RTXOPT_EMBED_HOST engaged (pid N) rank=.. rows=.. shard_mb=.. freed_mb=.. pinned_mb=.. draft=shared ...`.

RTXOPT_MM_NO_TOWER=1  lever mm-no-tower (mm_no_tower.py): the decode serves image/video requests without the vision tower.
  The KV for every token before the last one (the image included) comes from the Tenstorrent prefill over the KV
  connector, so the RTX only computes the last text token. The tower is built as a StageMissingLayer (never allocated,
  never loaded, never run) although the limits are non-zero; the processor still expands the placeholders and computes
  the M-RoPE positions. Use --limit-mm-per-prompt (not --language-model-only) with --skip-mm-profiling (the lever also
  no-ops the encoder profiling run). A request that would need the encoder here (a failed KV import that recomputes
  locally, a preemption, a local prefix hit that does not cover the image) is failed with FINISHED_ERROR, never run.
  Banner `RTXOPT_MM_NO_TOWER engaged (pid N)`.

Patches are a list per module (_reg), so several levers can hook the same module (e.g. the speculator: the draft
vocab and the probabilistic drafts); they run in registration order after the module executes.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_FP8 = os.environ.get("RTXOPT_TRITON_FP8") == "1"
_DV = int(os.environ.get("RTXOPT_DRAFT_VOCAB", "0") or 0)
_DV_MAXROWS = int(os.environ.get("RTXOPT_DRAFT_VOCAB_MAX_ROWS", "0") or 0)
_PD = os.environ.get("RTXOPT_PROB_DRAFT") == "1"
_DV_FILE = os.environ.get("RTXOPT_DRAFT_VOCAB_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                      "thinkingcap-freq-rank.npy")
_DHQ = os.environ.get("RTXOPT_DRAFT_HEAD_Q", "")
_LMQ8_RAW = os.environ.get("RTXOPT_LMHEAD_Q8", "0").strip().lower()
_LMQ8 = _LMQ8_RAW not in ("", "0")
_MTP_FC_Q = os.environ.get("RTXOPT_MTP_FC_Q", "").strip().lower()


def _banner(flag, extra=""):
    print(f"{flag} engaged (pid {os.getpid()}){' ' + extra if extra else ''}", file=sys.stderr, flush=True)


def _dhq_check():
    """Fail closed on any draft-head-quant misconfiguration (raised inside the worker, so the engine does not start)."""
    if _DHQ not in ("", "int8", "int4", "shared", "shared_int4"):
        raise ValueError(f"RTXOPT_DRAFT_HEAD_Q={_DHQ!r}: expected int8, int4, shared, or shared_int4")
    if _LMQ8_RAW not in ("", "0", "1", "int4"):
        raise ValueError(f"RTXOPT_LMHEAD_Q8={os.environ['RTXOPT_LMHEAD_Q8']!r}: expected 1, int4, or 0")
    if _DHQ in ("int8", "int4") and not _DV:
        raise ValueError(f"RTXOPT_DRAFT_HEAD_Q={_DHQ} needs RTXOPT_DRAFT_VOCAB=N > 0 (and SPEC_LAR=1)")
    if _DHQ in ("shared", "shared_int4") and not _LMQ8:
        raise ValueError(f"RTXOPT_DRAFT_HEAD_Q={_DHQ} needs RTXOPT_LMHEAD_Q8=1|int4")
    if _LMQ8 and _DHQ not in ("shared", "shared_int4"):
        raise ValueError("RTXOPT_LMHEAD_Q8 needs RTXOPT_DRAFT_HEAD_Q=shared or shared_int4")


def _patch_triton_nvidia(mod):
    opts = mod.CUDAOptions
    cur = tuple(opts.supported_fp8_dtypes)
    if "fp8e4nv" not in cur:
        opts.supported_fp8_dtypes = tuple(sorted(set(cur) | {"fp8e4nv"}))
    _banner("RTXOPT_TRITON_FP8[triton]")


def _patch_vllm_triton_attn(mod):
    cls = mod.TritonAttentionImpl
    if getattr(cls, "_rtxopt_fp8", False):
        return
    orig = cls.__init__

    def __init__(self, *a, **kw):
        real = mod.current_platform

        class _Plat:
            def __getattr__(self, n):
                return getattr(real, n)

            def has_device_capability(self, c, *x, **k):
                if c in (89, (8, 9)):
                    return True
                return real.has_device_capability(c, *x, **k)

        mod.current_platform = _Plat()
        try:
            orig(self, *a, **kw)
        finally:
            mod.current_platform = real

    cls.__init__ = __init__
    cls._rtxopt_fp8 = True
    _banner("RTXOPT_TRITON_FP8")


def _dv_ids(n, vocab, tail=False):
    import json

    import numpy as np
    ranked = np.load(_DV_FILE).astype(np.int64)
    prov = json.load(open(_DV_FILE[:-4] + ".json"))
    specials = sorted({int(x) for x in prov["tokenizer"]["special_ids"] + prov["tokenizer"]["eos_ids_generation_config"]})
    chosen, out = set(specials), list(specials)
    for t in ranked:
        if len(out) >= n:
            break
        t = int(t)
        if 0 <= t < vocab and t not in chosen:
            chosen.add(t)
            out.append(t)
    if tail and len(out) < n:  # draft-head-quant only: past the rank file, the unranked ids in ascending id order
        for t in range(vocab):
            if len(out) >= n:
                break
            if t not in chosen:
                chosen.add(t)
                out.append(t)
    if len(out) != n:
        raise ValueError(f"RTXOPT_DRAFT_VOCAB={n}: only {len(out)} ids available")
    return sorted(out)


def _dv_cut(n_ids, tp, rank):
    """The balanced cut: (per, npad, lo, hi). Rank r holds ids[lo:hi] in rows [0, hi-lo) of an npad-row matrix."""
    per = (n_ids + tp - 1) // tp
    npad = (per + 63) // 64 * 64
    return per, npad, rank * per, min(n_ids, (rank + 1) * per)


def _dv_balanced_rows(lm, n_ids, tail=False):
    """Balanced reduced draft head: the N ids sorted, rank r keeps rows [r*N/tp, (r+1)*N/tp) of the N x H sub-matrix.
    The frequent ids sit in rank 0's vocab shard (28.5k of 32k measured), so a shard-local cut would load rank 0, the
    throttled GPU0, with nearly the whole head; the rows are therefore assembled once with an all-reduce at load.
    Returns (sub [npad, H] in the head dtype, gid [npad] int64 (-1 = padding), rows, lo, hi, npad, rank, tp)."""
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce
    si = lm.shard_indices
    s0, s1 = si.org_vocab_start_index, si.org_vocab_end_index
    vocab = getattr(lm, "org_vocab_size", None) or getattr(lm, "num_embeddings", None)
    tp, rank = lm.tp_size, get_tensor_model_parallel_rank()
    ids = torch.tensor(_dv_ids(n_ids, vocab, tail=tail), dtype=torch.int64)
    w = lm.weight
    per, npad, lo, hi = _dv_cut(n_ids, tp, rank)
    n = hi - lo
    sub = torch.zeros(npad, w.shape[1], dtype=w.dtype, device=w.device)
    gid = torch.full((npad,), -1, dtype=torch.int64, device=w.device)
    gid[:n] = ids[lo:hi].to(w.device)
    if tp == 1:
        sub[:n] = w.index_select(0, ids[lo:hi].to(w.device))
    else:
        for r in range(tp):  # one rank-slice at a time: transient memory npad x H, not N x H
            sl = ids[r * per:min(n_ids, (r + 1) * per)]
            buf = torch.zeros(npad, w.shape[1], dtype=w.dtype, device=w.device)
            own = (sl >= s0) & (sl < s1)
            pos = torch.nonzero(own).flatten()
            if pos.numel():
                buf[pos.to(w.device)] = w.index_select(0, (sl[own] - s0).to(w.device))
            buf = tensor_model_parallel_all_reduce(buf)
            if r == rank:
                sub.copy_(buf)
            del buf
        torch.cuda.empty_cache()
    return sub, gid, n, lo, hi, npad, rank, tp


def _install_dv(model):
    """The reduced draft head (RTXOPT_DRAFT_VOCAB) on the draft model: bf16 as before, or quantized
    (RTXOPT_DRAFT_HEAD_Q, draft_head_q.QuantHead) with the bf16 sub-matrix freed before KV profiling."""
    import torch
    from vllm.distributed import tensor_model_parallel_all_gather
    sub, gid, n, lo, hi, npad, rank, tp = _dv_balanced_rows(model.lm_head, _DV, tail=bool(_DHQ))
    head = None
    if _DHQ:
        _dhq_check()
        import draft_head_q
        if not sub.is_cuda:
            raise RuntimeError(f"RTXOPT_DRAFT_HEAD_Q={_DHQ}: the draft head is not on a CUDA device")
        head = draft_head_q.QuantHead(sub, "int4" if _DHQ in ("int4", "shared_int4") else "int8")
        del sub
        sub = None
        torch.cuda.empty_cache()

    full = model.get_top_tokens

    def local_logits(hidden_states):
        logits = torch.nn.functional.linear(hidden_states, sub) if head is None else head.logits(hidden_states)
        if npad > n:
            logits[..., n:] = -float("inf")
        return logits

    def get_top_tokens(hidden_states):
        if _DV_MAXROWS and hidden_states.shape[0] > _DV_MAXROWS:
            return full(hidden_states)
        logits = local_logits(hidden_states)
        v, i = logits.max(dim=-1)
        g = gid[i]
        if tp == 1:
            return g
        pair = torch.stack([v.float(), g.float()], dim=-1)
        gathered = tensor_model_parallel_all_gather(pair, dim=-1).view(hidden_states.shape[0], tp, 2)
        r = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        return gathered[:, :, 1].gather(dim=-1, index=r).squeeze(-1).to(torch.int64)

    model.get_top_tokens = get_top_tokens
    # the balanced sub-matrix for other draft-head levers (prob_draft.py): this rank's logits [rows, npad] and ids
    model._rtxopt_dv = {"sub": sub, "gid": gid, "n": n, "npad": npad, "tp": tp, "rank": rank, "size": _DV,
                        "local_logits": local_logits}
    if head is None:
        _banner(f"RTXOPT_DRAFT_VOCAB={_DV} balanced max_draft_rows={_DV_MAXROWS or 'all'} rank={rank} rows={n} ids[{lo},{hi}) mb={sub.numel() * sub.element_size() / 2**20:.0f}")
        return
    import draft_head_q
    model.rtxopt_local_topk = draft_head_q.make_topk(head.logits, gid, n, tp, tensor_model_parallel_all_gather)
    # prob_draft.py reads these under RTXOPT_DRAFT_HEAD_Q: local (logits [rows, npad], gid) over the quantized head
    model._rtxopt_draft_local_logits = lambda h: (local_logits(h), gid)
    model._rtxopt_draft_head_info = {"tp": tp, "rank": rank, "size": _DV}
    mb = head.nbytes / 2**20
    _banner(f"RTXOPT_DRAFT_VOCAB={_DV} balanced max_draft_rows={_DV_MAXROWS or 'all'} rank={rank} rows={n} ids[{lo},{hi}) mb={mb:.0f}")
    _banner(f"RTXOPT_DRAFT_HEAD_Q={_DHQ}", f"rank={rank} rows={n} mb={mb:.1f} npad={npad} kind={head.kind} selfcheck={head.selfcheck:.2e}")


def _lm_head_of(model):
    lang = model.get_language_model() if hasattr(model, "get_language_model") else model
    return lang, getattr(lang, "lm_head", None) or getattr(model, "lm_head", None)


def _install_lmhead_q8(runner):
    """RTXOPT_LMHEAD_Q8: int8 per-row target lm_head shard (Marlin), bf16 storage dropped, before KV profiling."""
    import gc

    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    import draft_head_q
    _dhq_check()
    cfg = runner.model_config.hf_text_config
    if getattr(cfg, "tie_word_embeddings", True):
        raise ValueError("RTXOPT_LMHEAD_Q8: tie_word_embeddings is not false; the int8 head would break the embedding")
    lang, lm = _lm_head_of(runner.model)
    if lm is None or not hasattr(lm, "shard_indices"):
        raise ValueError(f"RTXOPT_LMHEAD_Q8: no vocab-parallel lm_head on {type(runner.model).__name__}")
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    # AutoRound W4A16 checkpoints leave lm_head unquantized through UnquantizedLinearMethod (same [vocab_shard, hidden]
    # weight and apply(layer, x, bias) contract as UnquantizedEmbeddingMethod); both are plain bf16 heads.
    if type(lm.quant_method) not in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod) \
            or getattr(lm, "weight", None) is None or lm.weight.dtype != torch.bfloat16:
        raise ValueError(f"RTXOPT_LMHEAD_Q8: lm_head quant_method is {type(lm.quant_method).__name__} "
                         f"(weight {getattr(getattr(lm, 'weight', None), 'dtype', None)}), not a bf16 head")
    w = lm.weight
    if w.dtype != torch.bfloat16 or not w.is_cuda or w.dim() != 2:
        raise ValueError(f"RTXOPT_LMHEAD_Q8: lm_head weight {w.dtype} {tuple(w.shape)} on {w.device}")
    lps = [getattr(lang, "logits_processor", None), getattr(runner.model, "logits_processor", None)]
    spec = getattr(runner, "speculator", None)
    draft = getattr(spec, "model", None) if spec is not None else None
    if draft is not None:
        if getattr(draft, "lm_head", None) is not lm:
            raise ValueError("RTXOPT_LMHEAD_Q8: the draft model does not share the target lm_head module")
        lps.append(getattr(draft, "logits_processor", None))
    for lp in lps:  # _apply_head only goes through quant_method.apply when head_dtype is unset or the model dtype
        if lp is not None and getattr(lp, "head_dtype", None) not in (None, w.dtype):
            raise ValueError(f"RTXOPT_LMHEAD_Q8: logits head_dtype {lp.head_dtype} differs from {w.dtype}")
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info(w.device)[0]
    bf16_mb = w.numel() * w.element_size() / 2**20
    lm_kind = "int4" if _LMQ8_RAW == "int4" else "int8"
    head = draft_head_q.QuantHead(w.data, lm_kind)
    lm.quant_method = draft_head_q.Int8HeadMethod(head, lm.quant_method)
    # keep shape/dtype/device (shard_indices, padding masks and dtype queries read them), drop the storage
    w.data = torch.zeros(1, dtype=w.dtype, device=w.device).expand(w.shape)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    freed_mb = (torch.cuda.mem_get_info(w.device)[0] - free0) / 2**20
    if freed_mb <= 0:
        raise RuntimeError(f"RTXOPT_LMHEAD_Q8: no memory freed ({freed_mb:.0f} MiB): the bf16 storage is still referenced")
    rank = get_tensor_model_parallel_rank()
    q8_mb = head.nbytes / 2**20
    _banner("RTXOPT_LMHEAD_Q8", f"freed_mb={freed_mb:.0f} rank={rank} kind={lm_kind} bf16_mb={bf16_mb:.0f} q_mb={q8_mb:.0f} rows={head.n} selfcheck={head.selfcheck:.2e}")
    if not _DV:  # the draft reads the full shared head; with N > 0 _install_dv already printed its own banner
        _banner(f"RTXOPT_DRAFT_HEAD_Q={_DHQ}", f"rank={rank} rows={head.n} mb={q8_mb:.1f} full=1")


def _install_mtp_fc_q(runner):
    """RTXOPT_MTP_FC_Q=int4|int8: quantize MTP draft's bf16 fc [1280, 10240] to Marlin (draft-only, zero target impact)."""
    import gc
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    import draft_head_q
    if _MTP_FC_Q not in ("int4", "int8"):
        raise ValueError(f"RTXOPT_MTP_FC_Q={_MTP_FC_Q!r}: expected int4 or int8")
    spec = getattr(runner, "speculator", None)
    draft = getattr(spec, "model", None) if spec is not None else None
    if draft is None:
        raise RuntimeError("RTXOPT_MTP_FC_Q: no draft speculator model loaded")
    fc = (getattr(getattr(draft, "model", None), "fc", None)
          or getattr(getattr(draft, "mtp", None), "fc", None)
          or getattr(draft, "fc", None))
    if fc is None or type(fc.quant_method) is not UnquantizedLinearMethod or getattr(fc, "weight", None) is None:
        raise RuntimeError(f"RTXOPT_MTP_FC_Q: no unquantized mtp.fc found on {type(draft).__name__}")
    w = fc.weight
    if w.dtype != torch.bfloat16 or not w.is_cuda or w.dim() != 2:
        raise RuntimeError(f"RTXOPT_MTP_FC_Q: mtp.fc weight {w.dtype} {tuple(w.shape)} on {w.device}")
    bf16_mb = w.numel() * w.element_size() / 2**20
    head = draft_head_q.QuantHead(w.data, _MTP_FC_Q)
    fc.quant_method = draft_head_q.Int8HeadMethod(head, fc.quant_method)
    w.data = torch.zeros(1, dtype=w.dtype, device=w.device).expand(w.shape)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    rank = get_tensor_model_parallel_rank()
    _banner(f"RTXOPT_MTP_FC_Q={_MTP_FC_Q}",
            f"rank={rank} shape={head.n}x{head.k} bf16_mb={bf16_mb:.1f} q_mb={head.nbytes / 2**20:.1f} "
            f"f16acc={int(head._f16_op is not None)} selfcheck={head.selfcheck:.2e}")


def _patch_runner_mtp_fc_q(mod):
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_mtp_fc_q", False):
        return
    orig = cls.load_model

    def load_model(self, *a, **kw):
        orig(self, *a, **kw)
        _install_mtp_fc_q(self)

    cls.load_model = load_model
    cls._rtxopt_mtp_fc_q = True


def _patch_runner_lmq8(mod):
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_lmq8", False):
        return
    orig = cls.load_model

    def load_model(self, *a, **kw):
        orig(self, *a, **kw)
        _install_lmhead_q8(self)

    cls.load_model = load_model
    cls._rtxopt_lmq8 = True


def _patch_proposer(mod):
    # V1 runner: llm_base_proposer.SpecDecodeBaseProposer; V2 runner (the 0.32 default here):
    # worker/gpu/spec_decode/speculator.DraftModelSpeculator. Both call model.get_top_tokens under local argmax.
    cls = getattr(mod, "SpecDecodeBaseProposer", None) or mod.DraftModelSpeculator
    if getattr(cls, "_rtxopt_dv", False):
        return
    orig = cls.load_model

    def load_model(self, target_model):
        orig(self, target_model)
        if not self.use_local_argmax_reduction:
            raise ValueError("RTXOPT_DRAFT_VOCAB needs use_local_argmax_reduction: true in --speculative-config")
        _install_dv(self.model)

    cls.load_model = load_model
    cls._rtxopt_dv = True


_HERE = os.path.dirname(os.path.abspath(__file__))
_SL = os.environ.get("RTXOPT_SEQLEN_BOUNDS") == "1"
_FI = os.environ.get("RTXOPT_FI_FA2_SPEC") == "1" or _SL
_OVERLAY = {}
if _FI:
    _OVERLAY["vllm.v1.attention.backends.flashinfer"] = os.path.join(_HERE, "overlay", "flashinfer.py")
if _SL:
    _root = os.path.join(_HERE, "overlay-sl")
    for _d, _, _fs in os.walk(os.path.join(_root, "vllm")):
        for _f in _fs:
            if _f.endswith(".py"):
                _p = os.path.join(_d, _f)
                _OVERLAY[os.path.relpath(_p, _root)[:-3].replace(os.sep, ".")] = _p


def _fi_banner(mod):
    assert hasattr(mod, "_use_fa2_native_decode"), "overlay is not the #60532 build"
    _banner("RTXOPT_FI_FA2_SPEC")


_PATCHES = {}  # module -> [fn(module)], run in registration order


def _reg(name, fn=None):
    lst = _PATCHES.setdefault(name, [])
    if fn is not None:
        lst.append(fn)


def _from_file(stem, fname):
    """A patch function from a sibling file, imported only when its target module loads."""
    def fn(mod):
        m = sys.modules.get("rtxopt_" + stem)
        if m is None:
            spec = importlib.util.spec_from_file_location("rtxopt_" + stem, os.path.join(_HERE, stem + ".py"))
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            spec.loader.exec_module(m)
        getattr(m, fname)(mod)
    return fn


_add_patch = _reg  # draft-head-quant's name for the same registry


if _FP8:
    _reg("triton.backends.nvidia.compiler", _patch_triton_nvidia)
    _reg("vllm.v1.attention.backends.triton_attn", _patch_vllm_triton_attn)
if _FI:
    _reg("vllm.v1.attention.backends.flashinfer", _fi_banner)
if _SL:
    def _sl_banner(mod):
        assert hasattr(mod, "compute_seq_lens_cpu_lower_bound"), "overlay-sl is not the #57352 build"
        _banner("RTXOPT_SEQLEN_BOUNDS")
    for _m in _OVERLAY:
        _reg(_m)  # load from the overlay even without a patch
    _reg("vllm.v1.worker.gpu.model_runner", _sl_banner)
if _DV:
    _reg("vllm.v1.spec_decode.llm_base_proposer", _patch_proposer)
    _reg("vllm.v1.worker.gpu.spec_decode.speculator", _patch_proposer)
_ASK = os.environ.get("RTXOPT_ATTN_SPLITKV", "").strip()
if _ASK not in ("", "0"):
    # No validation here: site.py swallows a sitecustomize exception ("Error in sitecustomize") and the boot would
    # go on with NO rtxopt patch at all. attn_splitkv.parse_mode raises inside the worker's import of the FlashInfer
    # backend instead, which refuses the boot.
    def _attn_splitkv(mod):  # imported only when the FlashInfer backend loads (Triton/torch are up by then)
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        import attn_splitkv
        attn_splitkv.patch_flashinfer(mod)

    _reg("vllm.v1.attention.backends.flashinfer", _attn_splitkv)
if os.environ.get("RTXOPT_VERIFY_ATTN", "").strip() not in ("", "0", "off"):
    # validated (fi_vattn.parse_env) and built inside the worker's import of the FlashInfer backend: a raise there
    # refuses the boot, while a raise here would only print "Error in sitecustomize" and drop every rtxopt patch.
    _reg("vllm.v1.attention.backends.flashinfer", _from_file("fi_vattn", "patch_flashinfer"))
if os.environ.get("RTXOPT_FI_PLAN_RING", "").strip() not in ("", "0"):  # validated in the worker (fi_plan_ring.py)
    _reg("vllm.v1.attention.backends.flashinfer", _from_file("fi_plan_ring", "patch_flashinfer"))
if _PD:  # after _DV: its load_model hook wraps the draft-vocab one and reads model._rtxopt_dv
    _reg("vllm.v1.worker.gpu.spec_decode.speculator", _from_file("prob_draft", "patch_speculator"))
    _reg("vllm.v1.worker.gpu.model_runner", _from_file("prob_draft", "patch_runner"))

_AR = os.environ.get("RTXOPT_AR_ASYM", "").strip()
if _AR and _AR not in ("0", "off"):
    # An invalid value is rejected by ar_asym.patch_communicator when the worker imports the communicator (an
    # exception raised here would only print "Error in sitecustomize" and drop every rtxopt patch).
    def _ar_mod():
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        import ar_asym
        return ar_asym

    _reg("vllm.distributed.device_communicators.cuda_communicator", lambda mod: _ar_mod().patch_communicator(mod))
    _reg("vllm.model_executor.warmup.kernel_warmup", lambda mod: _ar_mod().patch_kernel_warmup(mod))
if os.environ.get("RTXOPT_AR_PACE", "").strip() not in ("", "0", "off"):  # validated inside the worker
    _reg("vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce", _from_file("ar_pace", "patch_module"))
if _DHQ or "RTXOPT_LMHEAD_Q8" in os.environ:  # validated in the worker, where a raise stops the engine
    def _dhq_validate(mod):
        _dhq_check()
    _reg("vllm.v1.worker.gpu.model_runner", _dhq_validate)
if _LMQ8:
    _reg("vllm.v1.worker.gpu.model_runner", _patch_runner_lmq8)
if os.environ.get("RTXOPT_MARLIN_M32", "").strip() not in ("", "0"):
    try:
        import marlin_m32  # noqa: E402  (sets VLLM_MARLIN_INPUT_DTYPE at import for the a8 arm)
        _mp = {}  # register() fills a {module: fn} table; join it to the list registry
        marlin_m32.register(_mp)
        for _k, _f in _mp.items():
            _reg(_k, _f)
    except Exception as _e:  # fail closed on the Marlin modules; an escape here would drop the other levers too
        def _marlin_fail(mod, _m=f"RTXOPT_MARLIN_M32: rtxopt/marlin_m32.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        for _m in ("vllm.model_executor.layers.quantization.utils.marlin_utils",
                   "vllm.model_executor.kernels.linear.mixed_precision.marlin"):
            _reg(_m, _marlin_fail)
if os.environ.get("RTXOPT_MARLIN_F16ACC", "").strip() not in ("", "0"):
    try:
        import marlin_f16acc  # noqa: E402  (stdlib only at import; validated, built and self-tested in the worker)
        _mp = {}
        marlin_f16acc.register(_mp)
        for _k, _f in _mp.items():
            _reg(_k, _f)
    except Exception as _e:  # fail closed on the Marlin modules
        def _f16_fail(mod, _m=f"RTXOPT_MARLIN_F16ACC: rtxopt/marlin_f16acc.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        _reg("vllm.model_executor.kernels.linear.mixed_precision.marlin", _f16_fail)
if os.environ.get("RTXOPT_XQA_SM86", "").strip() not in ("", "0"):  # rtx-decode-lane item 5 (xqa_sm86.py)
    try:
        import xqa_sm86  # noqa: E402  (stdlib only at import)
        for _k, _f in xqa_sm86.TARGETS.items():
            _reg(_k, _f)
    except Exception as _e:  # fail closed on the FlashInfer backend
        def _xqa_fail(mod, _m=f"RTXOPT_XQA_SM86: rtxopt/xqa_sm86.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        _reg("vllm.v1.attention.backends.flashinfer", _xqa_fail)
if os.environ.get("RTXOPT_SMALL_GEMV", "").strip() not in ("", "0"):  # rtx-decode-lane item 3 (small_gemv.py)
    try:
        import small_gemv  # noqa: E402  (stdlib only at import; self-tested in the worker)
        for _k, _f in small_gemv.TARGETS.items():
            _reg(_k, _f)
    except Exception as _e:  # fail closed on the linear module
        def _sg_fail(mod, _m=f"RTXOPT_SMALL_GEMV: rtxopt/small_gemv.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        _reg("vllm.model_executor.layers.linear", _sg_fail)
if os.environ.get("RTXOPT_FAST_BA", "").strip() not in ("", "0"):
    try:
        import fast_in_proj_ba  # noqa: E402
        for _k, _f in fast_in_proj_ba.TARGETS.items():
            _reg(_k, _f)
    except Exception as _e:
        def _fba_fail(mod, _m=f"RTXOPT_FAST_BA: rtxopt/fast_in_proj_ba.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        _reg("vllm.model_executor.layers.linear", _fba_fail)
if os.environ.get("RTXOPT_GDN_FAST", "").strip() not in ("", "0"):
    try:
        import gdn_fast_mtp  # noqa: E402
        for _k, _f in gdn_fast_mtp.TARGETS.items():
            _reg(_k, _f)
    except Exception as _e:
        def _gdn_fail(mod, _m=f"RTXOPT_GDN_FAST: rtxopt/gdn_fast_mtp.py failed to load: {_e!r}"):
            raise RuntimeError(_m)
        _reg("vllm._custom_ops", _gdn_fail)
if _MTP_FC_Q not in ("", "0"):
    _reg("vllm.v1.worker.gpu.model_runner", _patch_runner_mtp_fc_q)
if os.environ.get("RTXOPT_EMBED_HOST", "").strip() not in ("", "0"):  # the value is validated inside the worker
    _reg("vllm.v1.worker.gpu.model_runner", _from_file("embed_host", "patch_runner"))
if os.environ.get("RTXOPT_SPARSE_VERIFY") == "1":
    _sv_spec = importlib.util.spec_from_file_location("rtxopt_sparse_verify", os.path.join(_HERE, "sparse_verify.py"))
    _sv = importlib.util.module_from_spec(_sv_spec)
    _sv_spec.loader.exec_module(_sv)  # stdlib only at import time; torch/vLLM are imported when the runner loads
    _reg("vllm.v1.worker.gpu.model_runner", lambda mod: _sv.patch_model_runner(mod))


if os.environ.get("RTXOPT_TOPK_GATHER") == "1":  # registered last: its load_model self-test runs after the head levers
    _reg("vllm.v1.worker.gpu.model_runner", _from_file("topk_gather", "patch_model_runner"))
if os.environ.get("RTXOPT_SAMPLE_SPARSE") == "1":  # after TOPK_GATHER: wraps its load_model, attaches to its gatherer
    _reg("vllm.v1.worker.gpu.model_runner", _from_file("sample_sparse", "patch_model_runner"))
if os.environ.get("RTXOPT_MM_NO_TOWER") == "1":  # mm-no-tower: image/video requests served with the tower never built
    _reg("vllm.model_executor.models.interfaces", _from_file("mm_no_tower", "patch_interfaces"))
    _reg("vllm.model_executor.models.interfaces", lambda mod: _banner("RTXOPT_MM_NO_TOWER"))
    _reg("vllm.v1.core.sched.scheduler", _from_file("mm_no_tower", "patch_scheduler"))
    _reg("vllm.v1.worker.gpu.mm.encoder_runner", _from_file("mm_no_tower", "patch_encoder_runner"))

class _Loader(importlib.abc.Loader):
    def __init__(self, inner, fns):
        self.inner, self.fns = inner, fns

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for fn in self.fns:
            fn(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        fns = _PATCHES.get(fullname)
        if fns is None:
            return None
        if fullname in _OVERLAY:
            spec = importlib.util.spec_from_file_location(fullname, _OVERLAY[fullname])
        else:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, fns)
        return spec


if os.environ.get("RTXOPT_KV4_3D") == "1":  # kv4 lane: split-KV verify attention on the int4_per_token_head cache
    _reg("vllm.v1.attention.ops.int4_per_token_head", _from_file("kv4_3d", "patch_int4"))
    _reg("vllm.v1.attention.backends.triton_attn", _from_file("kv4_3d", "patch_triton_attn"))

if os.environ.get("RTXOPT_K8V4", "") not in ("", "0", "off"):  # kv4 lane: fp8 K + 4-bit V on the int4 cache path
    _reg("vllm.v1.attention.backends.triton_attn", _from_file("k8v4", "patch_triton_attn"))

# rtx-ar-q8: RTXOPT_AR_Q8=PACE_Q8|PACE_Q8AG (LOSSY int8-wire all-reduce, ar_pace.py + the prebuilt
# fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_pace_q8_v1.so); validated inside the worker. Same hook as RTXOPT_AR_PACE
# (patch_module is idempotent), so it works with or without RTXOPT_AR_PACE; banner `RTXOPT_AR_Q8 engaged` per worker.
if os.environ.get("RTXOPT_AR_Q8", "").strip() not in ("", "0", "off"):
    _reg("vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce", _from_file("ar_pace", "patch_module"))

if _PATCHES:
    sys.meta_path.insert(0, _Finder())
