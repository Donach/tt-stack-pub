"""RTXOPT_ATTN_SPLITKV: split-KV fp8 decode attention for the MTP verify and draft passes (lever verify-attn-splitkv).

What it replaces. On sm_86 FlashInfer decodes the uniform verify batch (K+1 = 4 query tokens per request) and the
draft passes (1 token) with its fa2 decode kernel (vllm#60532 backport, overlay-sl/). Below 4 k context that is
cheap; at 32 k the fp8 KV read dominates the attention class (8 seqs x 32 k x 8.5 KB/token/rank per verify).
This module adds a Triton kernel that reads the fp8 KV once per request, split across ~128 CTAs, with all
q_len x 6 query rows of a request (24 for the verify, 6 for a draft pass) in one tensor-core tile.

Modes (env RTXOPT_ATTN_SPLITKV, default unset = off, nothing is hooked):
  triton   the split-KV kernel below for pure-decode uniform batches (q_len 1..4, fp8 e4m3 KV, head_dim 256);
           everything else (prefill, chunked/mixed batches, other dtypes) stays on FlashInfer.
  fi:<N>   no kernel: FlashInferMetadataBuilder.decode_fixed_split_size := N (the knob shortcut, STEP 0.3).
Knobs (A/B only): RTXOPT_ATTN_SPLITKV_CTAS (128: NSPLIT(B) = ceil(CTAS / B), the grid is B x NSPLIT x Hkv),
  RTXOPT_ATTN_SPLITKV_MINCHUNK (512: a request uses min(NSPLIT, ceil(L / MINCHUNK)) splits, so 4 k contexts do
  not pay for 16 near-empty splits), RTXOPT_ATTN_SPLITKV_CFG ("BLOCK_N,num_warps,num_stages", default
  DEFAULT_CFG; tests/aot_check.py lists every config's registers / spills / shared memory on sm_86).

Kernel (per CTA = one request b, one split s, one KV head):
  - Q rows r = t*G + g (token t of the request's q_len, head g of the G = 6 query heads of this KV head), padded
    to ROWS = 16 (draft) or 32 (verify) rows, bf16.
  - KV range [start, end): the request's L = seq_lens[b] keys cut into ns = clamp(ceil(L/MINCHUNK), 1, NSPLIT)
    chunks of ceil(L/ns) rounded up to BLOCK_N; computed on the device, so one CUDA graph serves every L.
  - per BLOCK_N tile: page = block_table[b, pos // PAGE], slot = pos % PAGE (a tile may straddle pages unless
    PAGE % BLOCK_N == 0, the served 64-token kernel pages); K and V loaded as uint8 and converted e4m3 -> bf16
    with integer bit ops in inline PTX (prmt / and / shr / or, then one bf16x2 FMA by 2^120 that re-biases the
    exponent and normalises the 3 subnormal codes exactly); never Triton's fp8e4nv type (sm_86, PD-SPLIT §9.6).
  - S = Q K^T * sm_scale * q_scale * k_scale (fp32, exp2 domain); causal: query token t sees keys <= L - q_len + t;
    online softmax; O += P V (P in bf16, fp32 accumulate).
  - partial (O, m, l) to a static workspace [B * NSPLIT * Hkv, 32, 256] fp32 (+ m, l), then _attn_merge combines
    the splits by log-sum-exp into vLLM's bf16 output and applies v_scale.
  - no host sync, no per-step plan, static shapes per captured batch size (FULL CUDA graphs).

Integration: patch_flashinfer(mod) wraps vllm.v1.attention.backends.flashinfer (the overlay-sl module) -
  FlashInferMetadataBuilder.__init__: eligibility, the warmup self-test (fail closed), workspace, banner;
  FlashInferMetadataBuilder.build: for a decode-only uniform batch, attaches (seq_lens, block_table, q_len, nsplit)
    to the FIDecode metadata. FlashInfer is still planned, so a fallback is always valid (v1: correctness first);
  FlashInferImpl.forward: runs the kernel when that attachment is present, else the original forward.
This covers the 16 target attention layers and the MTP draft layer (same backend class), including KV imported by
the pd-r3 TTHandoffConnector (same cache, same layout; nothing about the cache is changed).
"""
import math
import os
import sys

FP8_E4M3_TO_BF16_PTX = """{
.reg .b32 a, b, c, z;
mov.b32 c, 0x7B807B80;
mov.b32 z, 0x80008000;
prmt.b32 a, $2, 0, 0x1404;
prmt.b32 b, $2, 0, 0x3424;
and.b32 $0, a, 0x80008000;
and.b32 $1, b, 0x80008000;
and.b32 a, a, 0x7F007F00;
and.b32 b, b, 0x7F007F00;
shr.b32 a, a, 4;
shr.b32 b, b, 4;
or.b32 $0, $0, a;
or.b32 $1, $1, b;
fma.rn.bf16x2 $0, $0, c, z;
fma.rn.bf16x2 $1, $1, c, z;
}"""
# 4 e4m3 bytes in one b32 -> 4 bf16 in two b32 (element 0 in the low half of $0). prmt 0x1404 / 0x3424 put bytes
# 0,1 / 2,3 into the high byte of each 16-bit lane; the sign stays at bit 15; the 7 magnitude bits shifted right
# by 4 land as exponent bits 7..10 and mantissa bits 4..6 of a bf16 whose value is exactly 2^-120 x the e4m3 value
# (e4m3 subnormals become bf16 subnormals with the same scale). fma by 2^120 (0x7B80) with addend -0 (keeps -0)
# is exact for all 254 finite codes. The two NaN codes (0x7F, 0xFF) map to +-480; vLLM's fp8 KV quantisation
# saturates and never stores them. Emulated bit-for-bit by e4m3_to_bf16_bits() below (tests/).

DEFAULT_CFG = (32, 4, 3)   # BLOCK_N, num_warps, num_stages (tests/aot_check.py: no spills on sm_86, 2 CTAs/SM)
WS_ROWS = 32               # workspace rows per (request, split, kv head): q_len 4 x 6 heads = 24 <= 32
HEAD_DIM = 256


# ---------------------------------------------------------------- pure-Python mirrors (CPU tests, no torch/triton)
def e4m3_to_bf16_bits(x):
    """Bit-exact emulation of FP8_E4M3_TO_BF16_PTX for one byte -> bf16 bit pattern (16-bit int)."""
    lane = (x & 0xFF) << 8                       # prmt: the byte in the high byte of a 16-bit lane
    sign = lane & 0x8000
    mag = (lane & 0x7F00) >> 4
    pre = sign | mag                             # bf16 bits of value * 2^-120 (subnormal when exponent == 0)
    val = bf16_bits_to_float(pre) * 2.0 ** 120   # fma.rn.bf16x2 by 2^120 + (-0): exact, result representable
    if val == 0.0:
        return sign                              # +0 + -0 = +0, -0 + -0 = -0
    return float_to_bf16_bits_exact(val)


def bf16_bits_to_float(bits):
    s = -1.0 if bits & 0x8000 else 1.0
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    if e == 0:
        return s * m * 2.0 ** -133               # subnormal: m/128 * 2^-126
    if e == 0xFF:
        return s * float("inf") if m == 0 else float("nan")
    return s * (1 + m / 128.0) * 2.0 ** (e - 127)


def float_to_bf16_bits_exact(v):
    """bf16 bits of v; raises if v is not exactly representable (the conversion must never round)."""
    s = 0x8000 if math.copysign(1.0, v) < 0 else 0
    a = abs(v)
    m, e = math.frexp(a)                         # a = m * 2^e, 0.5 <= m < 1
    e -= 1
    m *= 2                                       # 1 <= m < 2
    if e < -126:
        q = a / 2.0 ** -133
        if q != int(q):
            raise ValueError(f"{v} not representable in bf16")
        return s | int(q)
    q = (m - 1) * 128
    if q != int(q) or e > 127:
        raise ValueError(f"{v} not representable in bf16")
    return s | ((e + 127) << 7) | int(q)


def e4m3_value(x):
    """The OCP e4m3fn value of byte x (the reference table): bias 7, no inf, NaN = S.1111.111."""
    s = -1.0 if x & 0x80 else 1.0
    e = (x >> 3) & 0xF
    m = x & 7
    if e == 0xF and m == 7:
        return float("nan")
    if e == 0:
        return s * m / 8.0 * 2.0 ** -6
    return s * (1 + m / 8.0) * 2.0 ** (e - 7)


def split_count(L, nsplit, min_chunk):
    return max(1, min(nsplit, -(-L // min_chunk))) if L > 0 else 1


def split_range(L, sp, nsplit, min_chunk, block_n):
    """[start, end) of split sp of a request with L keys, exactly as _attn_split computes it ((0, 0) if idle)."""
    ns = split_count(L, nsplit, min_chunk)
    if sp >= ns:
        return 0, 0
    chunk = -(-(-(-L // ns)) // block_n) * block_n
    start = sp * chunk
    return start, min(L, start + chunk)


def causal_limit(L, q_len, t, shift=0):
    """Largest key position query token t (0-based within the request's q_len tokens) may see."""
    return L - q_len + t + shift


def page_slot(block_table_row, pos, page):
    return block_table_row[pos // page], pos % page


def nsplit_for(b, ctas=None):
    ctas = int(os.environ.get("RTXOPT_ATTN_SPLITKV_CTAS", "128")) if ctas is None else ctas
    return max(1, min(128, -(-ctas // b)))


def parse_mode(v):
    v = (v or "").strip()
    if not v or v == "0":
        return None, None
    if v == "triton":
        return "triton", None
    if v.startswith("fi:"):
        if not v[3:].isdigit():
            raise ValueError(f"RTXOPT_ATTN_SPLITKV={v!r}: expected 'triton' or 'fi:<N>'")
        n = int(v[3:])
        if n <= 0:
            raise ValueError(f"RTXOPT_ATTN_SPLITKV={v}: fi:<N> needs N > 0")
        return "fi", n
    raise ValueError(f"RTXOPT_ATTN_SPLITKV={v!r}: expected 'triton' or 'fi:<N>'")


def parse_cfg(v):
    if not v:
        return DEFAULT_CFG
    bn, w, st = (int(x) for x in v.split(","))
    if bn not in (32, 64, 128) or w not in (2, 4, 8) or st not in (1, 2, 3, 4):
        raise ValueError(f"RTXOPT_ATTN_SPLITKV_CFG={v!r}")
    return bn, w, st


# ---------------------------------------------------------------- Triton kernels
try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test host
    triton = None

if triton is not None and os.environ.get("TRITON_INTERPRET") == "1":
    # CPU interpreter (tests/test_attn_splitkv_interp.py) has no inline PTX: the same re-bias in fp32 bits
    # (sign << 24, magnitude << 20, x 2^120), exact for the same 254 codes; only the kernels' logic is under test.
    @triton.jit
    def _e4m3_to_bf16(x):
        x32 = x.to(tl.int32)
        bits = ((x32 & 0x80) << 24) | ((x32 & 0x7F) << 20)
        return (bits.to(tl.float32, bitcast=True) * 1.329227995784916e36).to(tl.bfloat16)

    @triton.jit
    def _mm(a, b):  # the 3.7 interpreter's bf16 tl.dot is wrong (even q @ q.T); the same bf16 values in fp32
        return tl.dot(a.to(tl.float32), b.to(tl.float32))
elif triton is not None:
    _CVT_PTX = tl.constexpr(FP8_E4M3_TO_BF16_PTX)

    @triton.jit
    def _e4m3_to_bf16(x):
        return tl.inline_asm_elementwise(_CVT_PTX, "=r,=r,r", [x], dtype=tl.bfloat16, is_pure=True,
                                         pack=4)

    @triton.jit
    def _mm(a, b):
        return tl.dot(a, b)

if triton is not None:
    @triton.jit
    def _cvt_kernel(X, Y, N: tl.constexpr):
        o = tl.arange(0, N)
        tl.store(Y + o, _e4m3_to_bf16(tl.load(X + o)))

    @triton.jit
    def _attn_split(Q, K, V, BT, SEQ, WO, WML,
                    sq_t, sq_h, s_blk, s_head, s_tok, s_bt,
                    qk_scale, nsplit, min_chunk, causal_shift,
                    QLEN: tl.constexpr, G: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr,
                    PAGE: tl.constexpr, BLOCK_N: tl.constexpr, WS_R: tl.constexpr):
        b = tl.program_id(0)
        sp = tl.program_id(1)
        hk = tl.program_id(2)
        nkv = tl.num_programs(2)
        L = tl.load(SEQ + b)
        ns = tl.minimum(tl.maximum(tl.cdiv(L, min_chunk), 1), nsplit)
        active = sp < ns
        chunk = tl.cdiv(tl.cdiv(L, ns), BLOCK_N) * BLOCK_N
        start = tl.where(active, sp * chunk, 0)
        end = tl.where(active, tl.minimum(L, start + chunk), 0)

        r = tl.arange(0, ROWS)
        t = r // G
        rok = (r < QLEN * G) & active
        d = tl.arange(0, D)
        q_off = (b * QLEN + t).to(tl.int64) * sq_t + (hk * G + r % G) * sq_h
        q = tl.load(Q + q_off[:, None] + d[None, :], mask=rok[:, None], other=0.0)
        lim = L - QLEN + t + causal_shift

        m_i = tl.full([ROWS], float("-inf"), tl.float32)
        l_i = tl.zeros([ROWS], tl.float32)
        acc = tl.zeros([ROWS, D], tl.float32)
        bt_row = BT + b.to(tl.int64) * s_bt
        head_off = hk.to(tl.int64) * s_head
        for n0 in range(start, end, BLOCK_N):
            pos = n0 + tl.arange(0, BLOCK_N)
            kin = pos < end
            if PAGE % BLOCK_N == 0:
                pg = tl.load(bt_row + n0 // PAGE).to(tl.int64)
                t_off = pg * s_blk + head_off + (pos - (n0 // PAGE) * PAGE).to(tl.int64) * s_tok
            else:
                pg = tl.load(bt_row + pos // PAGE, mask=kin, other=0).to(tl.int64)
                t_off = pg * s_blk + head_off + (pos % PAGE).to(tl.int64) * s_tok
            k = _e4m3_to_bf16(tl.load(K + t_off[:, None] + d[None, :], mask=kin[:, None], other=0))
            s = _mm(q, tl.trans(k)) * qk_scale
            ok = kin[None, :] & (pos[None, :] <= lim[:, None])
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(s - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = _e4m3_to_bf16(tl.load(V + t_off[:, None] + d[None, :], mask=kin[:, None], other=0))
            acc = acc * alpha[:, None] + _mm(p.to(tl.bfloat16), v)
            m_i = m_new

        w = ((b * nsplit + sp) * nkv + hk).to(tl.int64)
        tl.store(WO + w * (WS_R * D) + r[:, None] * D + d[None, :], acc, mask=rok[:, None])
        tl.store(WML + w * (2 * WS_R) + r, m_i, mask=rok)
        tl.store(WML + w * (2 * WS_R) + WS_R + r, l_i, mask=rok)

    @triton.jit
    def _attn_merge(O, WO, WML, SEQ, so_t, so_h, v_scale, nsplit, min_chunk,
                    QLEN: tl.constexpr, G: tl.constexpr, D: tl.constexpr, WS_R: tl.constexpr, SB: tl.constexpr):
        b = tl.program_id(0)
        r = tl.program_id(1)
        hk = tl.program_id(2)
        nkv = tl.num_programs(2)
        L = tl.load(SEQ + b)
        ns = tl.minimum(tl.maximum(tl.cdiv(L, min_chunk), 1), nsplit)
        d = tl.arange(0, D)
        m_run = tl.full([], float("-inf"), tl.float32)
        l_run = tl.zeros([], tl.float32)
        acc = tl.zeros([D], tl.float32)
        for s0 in range(0, ns, SB):
            si = s0 + tl.arange(0, SB)
            sm = si < ns
            w = ((b * nsplit + si) * nkv + hk).to(tl.int64)
            m = tl.load(WML + w * (2 * WS_R) + r, mask=sm, other=float("-inf"))
            lv = tl.load(WML + w * (2 * WS_R) + WS_R + r, mask=sm, other=0.0)
            o = tl.load(WO + w[:, None] * (WS_R * D) + r * D + d[None, :], mask=sm[:, None], other=0.0)
            m_new = tl.maximum(m_run, tl.max(m, 0))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            wt = tl.exp2(m - m_use)
            a = tl.exp2(m_run - m_use)
            l_run = l_run * a + tl.sum(lv * wt, 0)
            acc = acc * a + tl.sum(o * wt[:, None], 0)
            m_run = m_new
        out = tl.where(l_run > 0, acc / tl.where(l_run > 0, l_run, 1.0), 0.0) * v_scale  # no keys (padding): 0
        t = r // G
        o_off = (b * QLEN + t).to(tl.int64) * so_t + (hk * G + r % G) * so_h
        tl.store(O + o_off + d, out.to(O.dtype.element_ty))


def splitkv_decode(query, kv8, block_table, seq_lens, out, *, nd, q_len, page, sm_scale, v_scale, nsplit,
                   min_chunk, ws_o, ws_ml, cfg=DEFAULT_CFG, causal_shift=0):
    """query [nd*q_len, Hkv*G, 256] bf16; kv8 [blocks, Hkv, page, 512] uint8 (logical HND view, K | V in the
    last dim); block_table [>= nd, pages] int32; seq_lens [>= nd] int32 (exact, device); out like query.
    sm_scale already includes q_scale * k_scale. Launches _attn_split + _attn_merge, no sync."""
    hkv = kv8.shape[1]
    G = query.shape[1] // hkv
    rows = 16 if q_len * G <= 16 else 32
    block_n, warps, stages = cfg
    k = kv8[..., :HEAD_DIM]
    v = kv8[..., HEAD_DIM:]
    _attn_split[(nd, nsplit, hkv)](
        query, k, v, block_table, seq_lens, ws_o, ws_ml,
        query.stride(0), query.stride(1), kv8.stride(0), kv8.stride(1), kv8.stride(2), block_table.stride(0),
        sm_scale * 1.4426950408889634, nsplit, min_chunk, causal_shift,
        QLEN=q_len, G=G, ROWS=rows, D=HEAD_DIM, PAGE=page, BLOCK_N=block_n, WS_R=WS_ROWS,
        num_warps=warps, num_stages=stages)
    _attn_merge[(nd, q_len * G, hkv)](
        out, ws_o, ws_ml, seq_lens, out.stride(0), out.stride(1), float(v_scale), nsplit, min_chunk,
        QLEN=q_len, G=G, D=HEAD_DIM, WS_R=WS_ROWS, SB=16, num_warps=2)
    return out


def alloc_workspace(n_ctas, device):
    import torch
    ws_o = torch.empty(n_ctas * WS_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
    ws_ml = torch.empty(n_ctas * 2 * WS_ROWS, dtype=torch.float32, device=device)
    return ws_o, ws_ml


# ---------------------------------------------------------------- references for the GPU self-test / tests
def reference_attention(query, kv8, block_table, seq_lens, nd, q_len, page, sm_scale, v_scale, causal_shift=0):
    """fp32 torch reference: dense causal attention over the dequantised fp8 KV."""
    import torch
    hkv = kv8.shape[1]
    G = query.shape[1] // hkv
    kvf = kv8.view(torch.float8_e4m3fn).float()
    out = torch.zeros(query.shape, dtype=torch.float32, device=query.device)
    for b in range(nd):
        L = int(seq_lens[b])
        if L <= 0:
            continue
        pos = torch.arange(L, device=query.device)
        pg = block_table[b, (pos // page)].long()
        kk = kvf[pg, :, pos % page, :HEAD_DIM]           # [L, hkv, D]
        vv = kvf[pg, :, pos % page, HEAD_DIM:]
        for t in range(q_len):
            lim = causal_limit(L, q_len, t, causal_shift)
            n = max(0, min(L, lim + 1))
            if n == 0:
                continue
            q = query[b * q_len + t].float().view(hkv, G, HEAD_DIM)
            s = torch.einsum("hgd,nhd->hgn", q, kk[:n]) * sm_scale
            p = torch.softmax(s, dim=-1)
            out[b * q_len + t] = (torch.einsum("hgn,nhd->hgd", p, vv[:n]) * v_scale).reshape(hkv * G, HEAD_DIM)
    return out


def _make_case(nd, lens, q_len, page, hkv, G, device, seed):
    import torch
    gen = torch.Generator(device="cpu").manual_seed(seed)
    npg = [-(-L // page) for L in lens]
    nblk = sum(npg) + 3
    kvf = (torch.randn(nblk, hkv, page, 2 * HEAD_DIM, generator=gen) * 0.7).to(torch.float8_e4m3fn)
    kv8 = kvf.view(torch.uint8).to(device)
    perm = torch.randperm(nblk, generator=gen)
    maxp = max(npg)
    bt = torch.zeros(nd, maxp, dtype=torch.int32)
    i = 0
    for b, n in enumerate(npg):
        bt[b, :n] = perm[i:i + n].to(torch.int32)
        i += n
    q = (torch.randn(nd * q_len, hkv * G, HEAD_DIM, generator=gen)).to(torch.bfloat16).to(device)
    return q, kv8, bt.to(device), torch.tensor(lens, dtype=torch.int32, device=device)


def _flashinfer_reference(workspace, q, kv8, bt, seq_lens_list, q_len, page, sm_scale, hkv):
    import flashinfer
    import torch
    nd = len(seq_lens_list)
    npg = [-(-L // page) for L in seq_lens_list]
    indptr = torch.zeros(nd + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(torch.tensor(npg, dtype=torch.int32), 0)
    btc = bt.cpu()
    indices = torch.cat([btc[b, :npg[b]] for b in range(nd)]).to(q.device)
    last = torch.tensor([L - (n - 1) * page for L, n in zip(seq_lens_list, npg)], dtype=torch.int32)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "HND", use_tensor_cores=True, backend="fa2")
    w.plan(indptr, indices, last, q.shape[1], hkv, HEAD_DIM, page, pos_encoding_mode="NONE",
           q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16,
           sm_scale=sm_scale, seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32), q_len_per_req=q_len)
    kvp = kv8.view(torch.float8_e4m3fn)
    return w.run(q, (kvp[..., :HEAD_DIM], kvp[..., HEAD_DIM:]), k_scale=1.0, v_scale=1.0)


SELFTEST_TOL = 3e-2


def self_test(page, hkv, G, device, workspace=None, cfg=DEFAULT_CFG, log=print):
    """Warmup self-test (fail closed): the 256 e4m3 codes exactly; B=2 kv (1000, 999) q_len 4 and 1 against the
    fp32 reference and the FlashInfer fa2 wrapper; a must-fail (causal offset +1, L=6, q_len 4) must be caught."""
    import torch
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).to(device)
    got = torch.empty(256, dtype=torch.bfloat16, device=device)
    _cvt_kernel[(1,)](codes, got, N=256)
    exp = codes.view(torch.float8_e4m3fn).to(torch.bfloat16)
    finite = torch.ones(256, dtype=torch.bool, device=device)
    finite[0x7F] = finite[0xFF] = False
    bad = (got.view(torch.int16) != exp.view(torch.int16)) & finite
    if bool(bad.any()):
        i = int(bad.nonzero()[0])
        raise RuntimeError(f"RTXOPT_ATTN_SPLITKV self-test: e4m3 code {i:#04x} -> bf16 {int(got.view(torch.int16)[i]) & 0xFFFF:#06x}"
                           f" expected {int(exp.view(torch.int16)[i]) & 0xFFFF:#06x}")
    sm_scale = HEAD_DIM ** -0.5
    worst = {}
    for q_len in (4, 1):
        lens = [1000, 999]
        q, kv8, bt, sl = _make_case(2, lens, q_len, page, hkv, G, device, seed=1234 + q_len)
        ws_o, ws_ml = alloc_workspace(2 * 64 * hkv, device)
        for nsplit, min_chunk in ((64, 64), (1, 1 << 30), (8, 128)):
            out = torch.empty_like(q)
            splitkv_decode(q, kv8, bt, sl, out, nd=2, q_len=q_len, page=page, sm_scale=sm_scale, v_scale=1.0,
                           nsplit=nsplit, min_chunk=min_chunk, ws_o=ws_o, ws_ml=ws_ml, cfg=cfg)
            ref = reference_attention(q, kv8, bt, sl, 2, q_len, page, sm_scale, 1.0)
            e = (out.float() - ref).abs().max().item()
            worst[f"ref q{q_len} ns{nsplit}"] = e
            if not e <= SELFTEST_TOL:
                raise RuntimeError(f"RTXOPT_ATTN_SPLITKV self-test: q_len {q_len} nsplit {nsplit} max abs err "
                                   f"{e:.3g} vs fp32 reference > {SELFTEST_TOL}")
        if workspace is not None:
            fi = _flashinfer_reference(workspace, q, kv8, bt, lens, q_len, page, sm_scale, hkv)
            e = (out.float() - fi.float()).abs().max().item()
            worst[f"fi q{q_len}"] = e
            if not e <= SELFTEST_TOL:
                raise RuntimeError(f"RTXOPT_ATTN_SPLITKV self-test: q_len {q_len} max abs err {e:.3g} vs FlashInfer "
                                   f"fa2 > {SELFTEST_TOL}")
    q, kv8, bt, sl = _make_case(1, [6], 4, page, hkv, G, device, seed=99)
    ws_o, ws_ml = alloc_workspace(4 * hkv, device)
    out = torch.empty_like(q)
    splitkv_decode(q, kv8, bt, sl, out, nd=1, q_len=4, page=page, sm_scale=sm_scale, v_scale=1.0, nsplit=4,
                   min_chunk=1, ws_o=ws_o, ws_ml=ws_ml, cfg=cfg, causal_shift=1)
    ref = reference_attention(q, kv8, bt, sl, 1, 4, page, sm_scale, 1.0)
    e = (out.float() - ref).abs().max().item()
    worst["mustfail causal+1"] = e
    if not e > SELFTEST_TOL:
        raise RuntimeError(f"RTXOPT_ATTN_SPLITKV self-test: the off-by-one causal must-fail was NOT detected "
                           f"(max abs err {e:.3g})")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return worst


# ---------------------------------------------------------------- vLLM hook
_STATE = {"ws": {}, "tested": set(), "banner": False}


def _workspace(device, n_ctas):
    have = _STATE["ws"].get(device)
    if have is None or have[0] < n_ctas:
        ws_o, ws_ml = alloc_workspace(n_ctas, device)
        have = (n_ctas, ws_o, ws_ml)
        _STATE["ws"][device] = have
    return have


def patch_flashinfer(mod):
    """Install the hook into vllm.v1.attention.backends.flashinfer (after the module executed). Raises if a hook
    target is missing, so the boot is refused instead of running an arm without its lever."""
    mode, fi_split = parse_mode(os.environ.get("RTXOPT_ATTN_SPLITKV"))
    if mode is None:
        return
    for name in ("FlashInferMetadataBuilder", "FlashInferImpl", "FIDecode", "FlashInferMetadata"):
        if not hasattr(mod, name):
            raise RuntimeError(f"RTXOPT_ATTN_SPLITKV: {mod.__name__}.{name} missing; refusing to boot")
    B, Impl, FIDecode = mod.FlashInferMetadataBuilder, mod.FlashInferImpl, mod.FIDecode
    for cls, attr in ((B, "__init__"), (B, "build"), (Impl, "forward")):
        if not callable(getattr(cls, attr, None)):
            raise RuntimeError(f"RTXOPT_ATTN_SPLITKV: {cls.__name__}.{attr} missing; refusing to boot")
    if getattr(B, "_rtxopt_attn_splitkv", False):
        return
    orig_init, orig_build, orig_forward = B.__init__, B.build, Impl.forward

    if mode == "fi":
        def __init__(self, *a, **kw):
            orig_init(self, *a, **kw)
            if not hasattr(self, "decode_fixed_split_size"):
                raise RuntimeError("RTXOPT_ATTN_SPLITKV=fi: builder has no decode_fixed_split_size")
            self.decode_fixed_split_size = fi_split
            if not _STATE["banner"]:
                _STATE["banner"] = True
                print(f"RTXOPT_ATTN_SPLITKV=fi:{fi_split} engaged (pid {os.getpid()}) "
                      f"decode_fixed_split_size={fi_split} block_size={self.page_size}", file=sys.stderr, flush=True)
        B.__init__ = __init__
        B._rtxopt_attn_splitkv = True
        return

    import torch
    cfg = parse_cfg(os.environ.get("RTXOPT_ATTN_SPLITKV_CFG"))
    min_chunk = int(os.environ.get("RTXOPT_ATTN_SPLITKV_MINCHUNK", "512"))
    fp8 = getattr(torch, "float8_e4m3fn", None)

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        why = []
        if self.head_dim != HEAD_DIM:
            why.append(f"head_dim {self.head_dim}")
        if self.kv_cache_dtype != fp8:
            why.append(f"kv dtype {self.kv_cache_dtype}")
        if getattr(self, "q_data_type_decode", None) != torch.bfloat16:  # the kernel's tl.dot takes bf16 Q only
            why.append(f"decode q dtype {getattr(self, 'q_data_type_decode', None)}")
        if self.use_dcp or self.has_sinks or self.window_left != -1 or (self.logits_soft_cap or 0.0) != 0.0:
            why.append("dcp/sinks/window/softcap")
        if self.use_trtllm_decode_attention or not getattr(self, "use_fa2_native_decode", False):
            why.append("decode not on FlashInfer fa2")
        G = self.num_qo_heads // max(1, self.num_kv_heads)
        if G * self.num_kv_heads != self.num_qo_heads or G > WS_ROWS:
            why.append(f"heads {self.num_qo_heads}/{self.num_kv_heads}")
        if why:
            raise RuntimeError(f"RTXOPT_ATTN_SPLITKV=triton: attention group not eligible ({', '.join(why)}); "
                               "refusing to boot")
        dev = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        table = {b: nsplit_for(b) for b in range(1, self.max_num_reqs + 1)}
        n_ctas = max(b * n for b, n in table.items()) * self.num_kv_heads
        n_have, ws_o, ws_ml = _workspace(dev, n_ctas)
        self._rtx_sk = dict(G=G, table=table, ws_o=ws_o, ws_ml=ws_ml, cap=n_have)
        key = (dev, self.page_size, self.num_kv_heads, G)
        if key not in _STATE["tested"]:
            try:
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed
            except ImportError:
                import contextlib
                gpu_sync_allowed = contextlib.nullcontext
            with gpu_sync_allowed():
                worst = self_test(self.page_size, self.num_kv_heads, G, dev, workspace=self._get_workspace_buffer(),
                                  cfg=cfg)
                torch.cuda.empty_cache()
            _STATE["tested"].add(key)
            ws_mb = (ws_o.numel() + ws_ml.numel()) * 4 / 2 ** 20
            print(f"RTXOPT_ATTN_SPLITKV=triton engaged (pid {os.getpid()}) nsplit={','.join(f'{b}:{n}' for b, n in table.items())} "
                  f"block_size={self.page_size} min_chunk={min_chunk} cfg={cfg} G={G} hkv={self.num_kv_heads} "
                  f"ws_mb={ws_mb:.2f} selftest_max_err={max(v for k, v in worst.items() if 'mustfail' not in k):.2e} "
                  f"mustfail_err={worst['mustfail causal+1']:.2e}", file=sys.stderr, flush=True)

    def build(self, *a, **kw):
        md = orig_build(self, *a, **kw)
        st = getattr(self, "_rtx_sk", None)
        dec = md.decode
        if st is None or md.num_prefills or md.num_prefill_tokens or not isinstance(dec, FIDecode):
            return md
        if not (isinstance(md.causal, bool) and md.causal):
            return md
        nd, ntok = md.num_decodes, md.num_decode_tokens
        if nd <= 0 or ntok % nd:
            return md
        q_len = ntok // nd
        if not 1 <= q_len <= 4 or q_len * st["G"] > WS_ROWS:
            return md
        nsplit = st["table"].get(nd)
        if nsplit is None or nd * nsplit * self.num_kv_heads > st["cap"]:
            return md
        cam = a[1] if len(a) > 1 else kw["common_attn_metadata"]
        dec._rtx = (cam.seq_lens, cam.block_table_tensor, q_len, nsplit, self.page_size, st)
        return md

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None,
                output_block_scale=None):
        rt = getattr(getattr(attn_metadata, "decode", None), "_rtx", None) if attn_metadata is not None else None
        if rt is None or output_scale is not None or attn_metadata.num_prefill_tokens:
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale,
                                output_block_scale)
        ok = getattr(self, "_rtx_ok", None)
        if ok is None:
            ok = (self.head_size == HEAD_DIM and self.kv_cache_dtype in ("fp8", "fp8_e4m3") and self.sinks is None
                  and self.alibi_slopes is None and self.sliding_window == (-1, -1)
                  and not (self.logits_soft_cap or 0.0) and getattr(self, "dcp_world_size", 1) == 1)
            if not ok:
                raise RuntimeError(f"RTXOPT_ATTN_SPLITKV=triton: attention layer {getattr(layer, 'layer_name', '?')} "
                                   "not eligible (head size / kv dtype / sinks / window / softcap / dcp)")
            self._rtx_ok = True
        seq_lens, block_table, q_len, nsplit, page, st = rt
        nd = attn_metadata.num_decodes
        kvp = kv_cache.permute(*attn_metadata.kv_cache_layout.layer_view_order)
        if kvp.dim() != 4 or kvp.shape[2] != page or kvp.shape[3] != 2 * HEAD_DIM or kvp.stride(3) != 1 \
                or kvp.shape[1] * st["G"] != query.shape[1]:
            raise RuntimeError(f"RTXOPT_ATTN_SPLITKV=triton: unexpected KV view {tuple(kvp.shape)} strides "
                               f"{kvp.stride()} for page {page}, query {tuple(query.shape)}")
        if kvp.dtype != torch.uint8:
            kvp = kvp.view(torch.uint8)
        q = query[:nd * q_len]
        out = output[:nd * q_len]
        if out.dim() == 2:
            out = out.view(out.shape[0], -1, HEAD_DIM)
        if q.dtype != torch.bfloat16 or out.dtype != torch.bfloat16 or q.stride(-1) != 1 or out.stride(-1) != 1:
            raise RuntimeError(f"RTXOPT_ATTN_SPLITKV=triton: query {q.dtype} strides {q.stride()} / output "
                               f"{out.dtype} strides {out.stride()}: the kernel needs bf16 rows with unit stride")
        splitkv_decode(q, kvp, block_table, seq_lens, out, nd=nd, q_len=q_len, page=page,
                       sm_scale=self.scale * layer._q_scale_float * layer._k_scale_float,
                       v_scale=layer._v_scale_float, nsplit=nsplit, min_chunk=min_chunk, ws_o=st["ws_o"],
                       ws_ml=st["ws_ml"], cfg=cfg)
        return output

    B.__init__ = __init__
    B.build = build
    Impl.forward = forward
    B._rtxopt_attn_splitkv = True
