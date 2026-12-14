"""RTXOPT_KV4_3D: split-KV (3D, segmented softmax) attention for the MTP verify on the int4_per_token_head KV cache.

vLLM 0.32's INT4 read path (vllm/v1/attention/ops/int4_per_token_head._launch_packed_attn) uses the 3D grid
(q-blocks x kv-heads x NUM_PAR_SOFTMAX_SEGMENTS) only for max_seqlen_q == 1. The MTP verify has q_len 4, so it runs
the 2D grid: (q_tokens / BLOCK_Q + num_seqs) x num_kv_heads CTAs. At TP=4 (1 KV head per rank, 6 q heads per KV head,
BLOCK_Q = 2) a B1 verify is 3 CTAs walking all 32k keys on a 68-SM 3080, which measured B1 32k TG/user 32 vs 162 on
fp8/FlashInfer (kv4 window w1, 2026-11-08). The kernel and reduce_segments already handle multi-token q-blocks (causal
bounds per query position, one reduce program per query token), so this lever only opens the 3D branch for
1 < max_seqlen_q <= RTXOPT_KV4_3D_MAXQ (default 4) when the segment scratch holds every query token and num_seqs is
within the builder's 3D threshold. RTXOPT_KV4_3D_SEGS=N (power of two, default 16 = stock) sets
triton_attn.NUM_PAR_SOFTMAX_SEGMENTS before the builder allocates its scratch.
Validated by tools/pd-split/rtx/kv4/kv4_3d_test.py (2D vs 3D outputs on a random int4 cache, plus timing).
"""
import os
import sys

MAXQ = int(os.environ.get("RTXOPT_KV4_3D_MAXQ", "4") or 4)
SEGS = int(os.environ.get("RTXOPT_KV4_3D_SEGS", "0") or 0)


def _banner(extra):
    print(f"RTXOPT_KV4_3D engaged (pid {os.getpid()}) {extra}", file=sys.stderr, flush=True)


def patch_int4(mod):
    if getattr(mod, "_rtxopt_kv4_3d", False):
        return
    orig = mod._launch_packed_attn

    def _launch_packed_attn(**kw):
        mq = kw.get("max_seqlen_q")
        so = kw.get("softmax_segm_output")
        thr = kw.get("seq_threshold_3D")
        if (mq is not None and 1 < mq <= MAXQ and so is not None and thr is not None
                and kw["q"].shape[0] <= so.shape[0] and len(kw["seqused_k"]) <= thr
                and kw.get("num_par_softmax_segments") is not None):
            kw = dict(kw, max_seqlen_q=1)  # max_seqlen_q only gates the 3D branch; the kernel reads per-seq q lens
        return orig(**kw)

    mod._launch_packed_attn = _launch_packed_attn
    mod._rtxopt_kv4_3d = True
    _banner(f"maxq={MAXQ} segs={SEGS or 'stock'}")


def patch_triton_attn(mod):
    if SEGS:
        if SEGS & (SEGS - 1):
            raise ValueError(f"RTXOPT_KV4_3D_SEGS={SEGS}: must be a power of two")
        mod.NUM_PAR_SOFTMAX_SEGMENTS = SEGS
        print(f"RTXOPT_KV4_3D_SEGS engaged (pid {os.getpid()}) segments={SEGS}", file=sys.stderr, flush=True)
