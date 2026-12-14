"""Reference (torch, any device) of the RTXOPT_AR_Q8 all-reduce variants in fi_ipc_rtx/pcie_ipc_all_reduce_rtx_q8.cuh.

reference(xs, variant) returns the bf16 tensor every rank outputs, bit for bit as the kernel computes it:
  - groups of 128 consecutive elements of the flattened [tokens, hidden] tensor; group g is owned by rank
    min(g // (G // 4), 3) (G = numel / 128; the last rank also takes the remainder, all of it when G < 4);
  - PACE_Q8:   every rank but the owner sends q = clamp(rint(x / s), -127, 127) with s = bf16(absmax / 127) of its own
               group (rint = round half to even, IEEE division); the owner keeps its own group exact; the owner sums
               the four in fp32 in rank order 0..3 (q * s is exact in fp32);
    PACE_Q8AG: the owner sums the four bf16 inputs in fp32 in rank order;
  - then both quantize the fp32 sum once the same way and every rank outputs bf16(q * s) (round to nearest even).
A zero scale gives q = 0. The kernel builds with -use_fast_math (-ftz), so it may differ from this reference only
when a scale or a dequantized value is subnormal (|x| < ~1e-36), hence the self-test's 1-ulp tolerance.

Used by tests/test_ar_q8_cpu.py (CPU) and by ar_pace.py's warmup self-test (on the GPU, over the 4 gathered inputs).
"""
import torch

GROUP = 128
WORLD = 4
VARIANTS = ("PACE_Q8", "PACE_Q8AG", "Q8ALIGN_REL", "Q8ALIGN_L4", "LEAF0_Q8ALIGN_REL", "LEAF0_Q8ALIGN_LAX",
            "Q4ALIGN_L0", "Q4ALIGN_REL", "FP6ALIGN_L0", "FP6ALIGN_REL")


def group_owners(numel, world=WORLD, variant="PACE_Q8"):
    if variant in ("Q8ALIGN_REL", "Q8ALIGN_L4", "Q4ALIGN_L0", "Q4ALIGN_REL", "FP6ALIGN_L0", "FP6ALIGN_REL"):
        total_warps = numel // 512
        part_w = total_warps // world
        w = torch.arange(total_warps)
        w_own = torch.full((total_warps,), world - 1, dtype=torch.long) if part_w == 0 else torch.clamp(w // part_w, max=world - 1)
        return w_own.repeat_interleave(16 if variant in ("Q4ALIGN_L0", "Q4ALIGN_REL") else 8)
    if variant in ("LEAF0_Q8ALIGN_REL", "LEAF0_Q8ALIGN_LAX"):
        total_warps = numel // 512
        s1 = total_warps // 3
        s2 = (2 * total_warps) // 3
        w = torch.arange(total_warps)
        w_own = torch.where(w < s1, torch.ones_like(w), torch.where(w < s2, torch.full_like(w, 2), torch.full_like(w, 3)))
        return w_own.repeat_interleave(8)
    groups = numel // GROUP
    part = groups // world
    g = torch.arange(groups)
    if part == 0:
        return torch.full((groups,), world - 1, dtype=torch.long)
    return torch.clamp(g // part, max=world - 1)


def quant(x, qmax=127.0):
    """x: float32 [..., G] -> (q float32 integers, s float32 [..., 1]); bf16 scale, never publishes 0 bits."""
    amax = x.abs().amax(-1, keepdim=True)
    s = (amax / qmax).to(torch.bfloat16).to(torch.float32)
    q = torch.where(s != 0, torch.round(x / torch.where(s != 0, s, torch.ones_like(s))), torch.zeros_like(x))
    return q.clamp_(-qmax, qmax) + 0.0, s  # + 0.0: the kernel's q is an integer, so -0.0 never occurs


def dequant(q, s):
    return q * s  # exact: |q| <= 127 (7 bits) times an 8-bit bf16 significand


def _quant_fp6_e2m3(x):
    """x: float32 [..., 64] -> dequantized float32 [..., 64] using FP6-E2M3 with bf16 absmax scale."""
    s = x.abs().amax(-1, keepdim=True).to(torch.bfloat16).to(torch.float32)
    inv_s = torch.where(s > 0, 1.0 / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(s))
    fp6_p = [0.0]
    for e in range(4):
        for m in range(8):
            if e == 0 and m == 0:
                continue
            fp6_p.append((m / 60.0) if e == 0 else (((8 + m) << (e - 1)) / 60.0))
    lut = torch.tensor(fp6_p, device=x.device, dtype=torch.float32)
    a = (x.abs() * inv_s).clamp(0.0, 1.0)
    idx = (a.unsqueeze(-1) - lut).abs().argmin(-1)
    mag = lut[idx] * s
    return torch.where(x < 0, -mag, mag)


def reference(xs, variant):
    """xs: list of WORLD tensors [tokens, hidden] (bf16 or bf16-valued fp32). Returns the bf16 output of every rank."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} not in {VARIANTS}")
    shape = xs[0].shape
    numel = xs[0].numel()
    is_q4 = variant in ("Q4ALIGN_L0", "Q4ALIGN_REL")
    is_fp6 = variant in ("FP6ALIGN_L0", "FP6ALIGN_REL")
    grp = 32 if is_q4 else (64 if (is_fp6 or variant in ("Q8ALIGN_REL", "Q8ALIGN_L4", "LEAF0_Q8ALIGN_REL", "LEAF0_Q8ALIGN_LAX")) else GROUP)
    qmax = 7.0 if is_q4 else 127.0
    if numel % grp or (grp <= 64 and numel % 512):
        raise ValueError(f"numel {numel} not compatible with variant {variant} (grp={grp})")
    g = numel // grp
    parts = [x.reshape(g, grp).to(torch.float32) for x in xs]
    owner = group_owners(numel, variant=variant).to(parts[0].device).unsqueeze(1)  # [G, 1]
    acc = torch.zeros_like(parts[0])
    for r, x in enumerate(parts):
        if variant != "PACE_Q8AG":
            qx = _quant_fp6_e2m3(x) if is_fp6 else dequant(*quant(x, qmax=qmax))
            x = torch.where(owner == r, x, qx)
        acc = acc + x
    out = _quant_fp6_e2m3(acc) if is_fp6 else dequant(*quant(acc, qmax=qmax))
    return out.to(torch.bfloat16).reshape(shape)


def wire_bytes_per_rank(numel, variant, elem=2):
    """Bytes one rank pushes over PCIe per call (3 reduce-scatter + 3 all-gather passes of a quarter each)."""
    quarter = numel / WORLD
    bf16 = quarter * elem
    q8 = quarter * (1 + 2 / GROUP)
    rs = {"PACE_REL": bf16, "PACE_Q8": q8, "PACE_Q8AG": bf16}[variant]
    ag = {"PACE_REL": bf16, "PACE_Q8": q8, "PACE_Q8AG": q8}[variant]
    return 3 * (rs + ag)


def norm_rel_err(got, ref, dim=-1):
    """Per-row ||got - ref|| / ||ref|| (fp32)."""
    d = (got.float() - ref.float()).norm(dim=dim)
    return d / ref.float().norm(dim=dim).clamp_min(1e-30)


def ulp_violations(got, ref):
    """Count of elements whose |got - ref| exceeds one bf16 ulp of |ref| (2^-7 relative; abs 1e-30 floor)."""
    tol = ref.float().abs() * 2.0 ** -7 + 1e-30
    bad = ((got.float() - ref.float()).abs() > tol) | (got.float().isnan() != ref.float().isnan())
    return int(bad.sum().item())


def gate_rc(corr_ok, speed_ok):
    """Process exit status of the GPU gate (tests/test_ar_q8_gpu.py): 0 only when correctness and speed both pass."""
    return 0 if (bool(corr_ok) and bool(speed_ok)) else 1
