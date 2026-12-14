"""RTXOPT_AR_PACE: paced ring all-reduce for the FlashInfer PCIe-IPC TP=4 path (lever ar-pace, rtx-night-ar-20261108).

What. The served FlashInfer 0.7.0.post1 PCIe-IPC all-reduce runs STAGED_RING at >= 4 tokens: a reduce-scatter/
all-gather 2-shot in which pass p sends only to (rank+1+p)%4, with a FULL 4-rank barrier (st.release.sys flag to
3 peers + ld.acquire.sys polls, i.e. MEMBAR.SYS + CCTL.IVALL in SASS) after each of its 6 passes. The barriers only
pace (the data is detected by +0.0 sentinels). fi_ipc_rtx's kPace* kernels keep STAGED_RING's code line for line
but replace each barrier with ONE point-to-point credit: before pass q+1 into destination d a rank waits only for
the rank that wrote d in pass q (bounded drift, one inbound stream per GPU, no incast), and the credit is a relaxed
posted write (no fence) unless the variant is PACE_REL. Outputs are bit-identical to STAGED_RING.

How. When vLLM's FlashInferPcieIpcAllReduce.setup runs (kernel_warmup, before CUDA-graph capture) this patch
  1. installs the fi_ipc_rtx JIT module as FlashInfer's PCIe-IPC comm module (variants 0..3 are the stock kernels
     compiled from the same source, so the served tune cache applies unchanged) before the workspace exists;
  2. runs the stock setup (tune lookup + prepare);
  3. for every capture size whose tuned config is STAGED_RING and whose token count is in RTXOPT_AR_PACE_TOKENS,
     maps it to IpcLaunchConfig(tuned blocks, tuned threads, <variant>) (RTXOPT_AR_PACE_GEOM=blocks:threads
     overrides the geometry); every other size keeps the tuned config (STAGED at 1-2 tokens);
  4. self-tests (fail closed, collective): RTXOPT_AR_PACE_SELFTEST_N rounds over every capture size, each round
     interleaving paced and tuned calls, every paced output compared bit for bit with the tuned STAGED_RING output
     on the same input; any mismatch on any rank raises inside the worker and the engine does not start;
  5. prints `RTXOPT_AR_PACE=<variant> engaged (pid N) ...` on every TP worker.
all_reduce() then passes the paced config explicitly for the mapped token counts.

Env: RTXOPT_AR_PACE=PACE|PACE_REL|PACE_L2|PACE_L3|PACE_L4|PACE_L6 (off when unset/0/off),
RTXOPT_AR_PACE_TOKENS (default "4-64": comma list and/or a-b ranges), RTXOPT_AR_PACE_GEOM ("" = tuned geometry),
RTXOPT_AR_PACE_SELFTEST_N (default 8).
RTXOPT_AR_PACE_MAP="4-8:PACE_L4,9-64:PACE_REL" (night 11-08): per-token-range variants (entries "a-b:VARIANT" or
"n:VARIANT", no overlaps); when set it replaces RTXOPT_AR_PACE/RTXOPT_AR_PACE_TOKENS for the choice of variant, but
RTXOPT_AR_PACE must still be set (any variant, or "map") because it is what makes sitecustomize register the hook.
Every paced capture size, whatever its variant, goes through the warmup bit self-test. Needs FIPCIE=1 (VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1); without it
setup never runs, no banner is printed and the arm check (EXPECT_BANNERS) refuses the arm.

RTXOPT_AR_Q8=MODULE (compiler control for the q8 arms, bit-exact): loads and sha-checks the same prebuilt q8 module but
maps no size to int8, so the RTXOPT_AR_PACE map (required) runs from that module; self-test bit-exact vs STAGED_RING;
banner `RTXOPT_AR_Q8 engaged ... variant=MODULE sizes=[] module=<so sha256>` (the q8 arms print the same module=).
RTXOPT_AR_Q8=PACE_Q8|PACE_Q8AG (rtx-ar-q8, LOSSY, off when unset/0/off): the capture sizes in RTXOPT_AR_Q8_TOKENS
(default "16-64") that are tuned STAGED_RING run an int8-wire kPaceRel instead of their map variant (PACE_Q8: int8 in
both phases, 0.508x the wire bytes; PACE_Q8AG: bf16 reduce-scatter + int8 all-gather, 0.754x; one bf16 scale per 128
elements, fp32 sums; fi_ipc_rtx/pcie_ipc_all_reduce_rtx_q8.cuh). The whole workspace then runs on the PREBUILT q8
module (fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_pace_q8_v1.so, sha256-checked, never JIT-built; base variants 0..11 are
the same source). Composes with RTXOPT_AR_PACE(_MAP) (which keeps the other sizes) or runs alone. Its warmup
self-test is not bit-exact: per q8 call it (a) all-gathers the 4 inputs and requires the output to match
ar_q8_ref.reference() within 1 bf16 ulp everywhere, (b) requires the per-token relative Frobenius error vs the bf16
PACE_REL output on the same input <= RTXOPT_AR_Q8_TOL (default 2e-2: the self-test's Gaussian data measures 0.96e-2
worst for PACE_Q8 and 0.71e-2 for PACE_Q8AG, a dropped or stale rank-0 contribution 0.19-0.27; tests/test_ar_q8_cpu.py),
(c) requires the 4 ranks' outputs to be bit-identical and (d) the two tuned calls right after it (one per epoch half) to
stay bit-identical to PACE_REL (the q8 call left the workspace clean). Any failure on any rank raises: the engine does not start. Banner
`RTXOPT_AR_Q8 engaged (pid N) ...` per worker.

Deploy (additive; inert without the flag), then prebuild the JIT module without a GPU so 4 workers do not build it:
  rsync -a tools/pd-split/rtx/rtxopt/{ar_pace.py,sitecustomize.py,fi_ipc_rtx} decode host:/srv/pd/pd-split/rtxopt/
  ssh decode host 'source /srv/pd/tools/env.sh; cd /srv/pd/pd-split/rtxopt/fi_ipc_rtx &&
    CUDA_VISIBLE_DEVICES= FLASHINFER_CUDA_ARCH_LIST=8.6 nice -n 10 ~/vllmbench/venv/bin/python -c
    "import fi_ipc_rtx; fi_ipc_rtx.build()"'
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = {"PACE": 6, "PACE_REL": 7, "PACE_L2": 8, "PACE_L3": 9, "PACE_L4": 10, "PACE_L6": 11}
Q8_VARIANTS = {
    "PACE_Q8": 12,
    "PACE_Q8AG": 13,
    "Q8ALIGN_REL": 24,
    "Q8ALIGN_L4": 25,
    "LEAF0_Q8ALIGN_REL": 26,
    "LEAF0_Q8ALIGN_LAX": 27,
    "Q4ALIGN_L0": 30,
    "Q4ALIGN_REL": 31,
    "FP6ALIGN_L0": 32,
    "FP6ALIGN_REL": 33,
}  # reachable only through RTXOPT_AR_Q8
Q8_ALIGN_VARIANTS = {
    "Q8ALIGN_REL", "Q8ALIGN_L4", "LEAF0_Q8ALIGN_REL", "LEAF0_Q8ALIGN_LAX",
    "Q4ALIGN_L0", "Q4ALIGN_REL", "FP6ALIGN_L0", "FP6ALIGN_REL",
}
Q4_ALIGN_VARIANTS = {"Q4ALIGN_L0", "Q4ALIGN_REL"}
FP6_ALIGN_VARIANTS = {"FP6ALIGN_L0", "FP6ALIGN_REL"}
ALL_VARIANTS = {**VARIANTS, **Q8_VARIANTS}
STAGED = 1
STAGED_RING = 2


def parse_tokens(spec):
    out = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 1:
        raise ValueError(f"RTXOPT_AR_PACE_TOKENS={spec!r}: expected positive token counts")
    return out


def parse_map(spec, allowed=None, env_name="RTXOPT_AR_PACE_MAP"):
    """'4-8:PACE_L4,9-64:PACE_REL' -> {tokens: variant}."""
    valid = VARIANTS if allowed is None else allowed
    out = {}
    for ent in str(spec).replace(" ", "").split(","):
        if not ent:
            continue
        rng, _, var = ent.rpartition(":")
        if var not in valid or not rng:
            raise ValueError(f"{env_name} entry {ent!r}: expected a-b:VARIANT, VARIANT in {sorted(valid)}")
        for t in parse_tokens(rng):
            if t in out:
                raise ValueError(f"{env_name}={spec!r}: {t} tokens mapped twice")
            out[t] = var
    if not out:
        raise ValueError(f"{env_name}={spec!r}: empty")
    return out


def q8_from_env():
    """None, or (variant_label, {tokens: variant}, tol) from RTXOPT_AR_Q8 / RTXOPT_AR_Q8_MAP / RTXOPT_AR_Q8_TOKENS."""
    v = os.environ.get("RTXOPT_AR_Q8", "").strip()
    if v in ("", "0", "off"):
        return None
    q8_mspec = os.environ.get("RTXOPT_AR_Q8_MAP", "").strip()
    if v == "map" or q8_mspec:
        if not q8_mspec:
            raise ValueError("RTXOPT_AR_Q8=map requires RTXOPT_AR_Q8_MAP (e.g. '16:Q8ALIGN_L4,24-64:Q8ALIGN_REL')")
        qmap = parse_map(q8_mspec, allowed=Q8_VARIANTS, env_name="RTXOPT_AR_Q8_MAP")
        has_q4 = any(var in Q4_ALIGN_VARIANTS for var in qmap.values())
        has_fp6 = any(var in FP6_ALIGN_VARIANTS for var in qmap.values())
        def_tol = "2.5e-1" if has_q4 else ("8e-2" if has_fp6 else "2e-2")
        tol = float(os.environ.get("RTXOPT_AR_Q8_TOL", def_tol) or def_tol)
        max_tol = 0.30 if has_q4 else (0.12 if has_fp6 else 5e-2)
        if not 0.0 < tol <= max_tol:
            raise ValueError(f"RTXOPT_AR_Q8_TOL={tol}: expected 0 < tol <= {max_tol}")
        return f"map({q8_mspec})", qmap, tol
    if v not in Q8_VARIANTS and v != "MODULE":
        raise ValueError(f"RTXOPT_AR_Q8={v!r}: expected one of {sorted(Q8_VARIANTS) + ['MODULE', 'map']} (or unset/0/off)")
    has_q4 = v in Q4_ALIGN_VARIANTS
    has_fp6 = v in FP6_ALIGN_VARIANTS
    def_tol = "2.5e-1" if has_q4 else ("8e-2" if has_fp6 else "2e-2")
    tol = float(os.environ.get("RTXOPT_AR_Q8_TOL", def_tol) or def_tol)
    max_tol = 0.30 if has_q4 else (0.12 if has_fp6 else 5e-2)
    if not 0.0 < tol <= max_tol:
        raise ValueError(f"RTXOPT_AR_Q8_TOL={tol}: expected 0 < tol <= {max_tol}")
    # MODULE = compiler control: the prebuilt q8 module with int8 at no size (the pace map runs from it unchanged)
    toks = set() if v == "MODULE" else parse_tokens(os.environ.get("RTXOPT_AR_Q8_TOKENS", "16-64") or "16-64")
    return v, {t: v for t in toks}, tol


def from_env():
    """Returns (label, {tokens: variant}, geom, selftest_n). RTXOPT_AR_Q8 tokens override the pace map."""
    v = os.environ.get("RTXOPT_AR_PACE", "").strip()
    mspec = os.environ.get("RTXOPT_AR_PACE_MAP", "").strip()
    q8 = q8_from_env()
    if q8 is not None and q8[0] == "MODULE" and v in ("", "0", "off") and not mspec:
        raise ValueError("RTXOPT_AR_Q8=MODULE needs RTXOPT_AR_PACE(_MAP): it runs the pace map from the q8 module")
    if q8 is not None and v in ("", "0", "off") and not mspec:
        vmap, label = {}, "off"
    elif mspec:
        vmap = parse_map(mspec)
        label = "map"
    else:
        if v not in VARIANTS:
            raise ValueError(f"RTXOPT_AR_PACE={v!r}: expected one of {sorted(VARIANTS)} (or set RTXOPT_AR_PACE_MAP)")
        vmap = {t: v for t in parse_tokens(os.environ.get("RTXOPT_AR_PACE_TOKENS", "4-64") or "4-64")}
        label = v
    geom = os.environ.get("RTXOPT_AR_PACE_GEOM", "").strip()
    if geom:
        b, t = (int(x) for x in geom.split(":"))
        if not (0 < b <= 8 and 4 <= t <= 1024):
            raise ValueError(f"RTXOPT_AR_PACE_GEOM={geom!r}: expected blocks:threads, blocks 1..8, threads 4..1024")
        geom = (b, t)
    else:
        geom = None
    n = int(os.environ.get("RTXOPT_AR_PACE_SELFTEST_N", "8") or 8)
    if q8 is not None:
        vmap = dict(vmap)
        vmap.update(q8[1])
    return label, vmap, geom, n


def install_rtx_module(q8=False):
    d = os.path.join(HERE, "fi_ipc_rtx")
    if d not in sys.path:
        sys.path.insert(0, d)
    import fi_ipc_rtx
    fi_ipc_rtx.install(q8=q8)
    return fi_ipc_rtx


def build_map(ws, batches, hidden, dtype, vmap, geom, include_staged=False):
    """{tokens: IpcLaunchConfig} for the capture sizes to pace; also returns the tuned table for the banner."""
    import torch
    from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig
    pace, tuned = {}, {}
    allowed = (STAGED, STAGED_RING) if include_staged else (STAGED_RING,)
    for b in batches:
        tc = ws.tuned_launch_config(torch.empty((b, hidden), dtype=dtype, device=ws.device))  # prepared: cached
        if tc is None:
            continue
        tuned[b] = (tc.blocks, tc.threads, int(tc.variant))
        if b in vmap and int(tc.variant) in allowed:
            if geom:
                blocks, threads = geom
            elif int(tc.variant) == STAGED:
                # STAGED tunes small thread counts (e.g. 1x128 at M=4); PACE* needs full warps for PCIe saturation.
                blocks, threads = tc.blocks, max(int(tc.threads), 1024)
            else:
                blocks, threads = tc.blocks, tc.threads
            if vmap[b] in Q8_VARIANTS:
                max_b = int(os.environ.get("RTXOPT_AR_Q8_MAX_BLOCKS", "0") or 0)
                if max_b > 0:
                    blocks = min(blocks, max_b)
                elif vmap[b] in Q8_ALIGN_VARIANTS:
                    # Q8Align* keeps reduced data in registers at <=4 blocks (M=32: 4x1024 38.4us vs 8x1024 57.2us).
                    blocks = min(blocks, 4)
                align = 512 if vmap[b] in Q8_ALIGN_VARIANTS else 128
                if (b * hidden) % align or threads % 32:
                    raise RuntimeError(f"RTXOPT_AR_Q8: {b} tokens x {hidden} / {threads} threads do not fit {vmap[b]} "
                                       f"(needs numel % {align} == 0, threads % 32 == 0); narrow RTXOPT_AR_Q8_TOKENS")
            pace[b] = IpcLaunchConfig(blocks, threads, ALL_VARIANTS[vmap[b]])
    return pace, tuned


def q8_check(ws, group, x, cfg, name, tol, world):
    """One q8 call vs the bf16 PACE_REL output and vs ar_q8_ref on the gathered inputs (collective).
    Returns (bad count on this rank, max per-row relative Frobenius error vs PACE_REL)."""
    import torch
    import torch.distributed as dist
    from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ar_q8_ref
    rel_cfg = IpcLaunchConfig(cfg.blocks, cfg.threads, VARIANTS["PACE_REL"])
    ref = ws.all_reduce(x, config=rel_cfg).clone()
    got = ws.all_reduce(x, config=cfg).clone()
    again = ws.all_reduce(x).clone()  # tuned (STAGED_RING) right after the q8 call: must still equal PACE_REL
    # the epoch flips every call: `again` ran on the other half; this one reuses the half the q8 call used
    again2 = ws.all_reduce(x).clone()
    xs = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(xs, x, group=group)
    outs = [torch.empty_like(got) for _ in range(world)]
    dist.all_gather(outs, got, group=group)
    emu = ar_q8_ref.reference(xs, name)
    rel = float(ar_q8_ref.norm_rel_err(got, ref).max().item())
    if name in Q8_ALIGN_VARIANTS:
        rel_emu = float(ar_q8_ref.norm_rel_err(got, emu).max().item())
        emu_tol = 2e-2 if name in Q4_ALIGN_VARIANTS else (8e-3 if name in FP6_ALIGN_VARIANTS else 3e-3)
        bad = int(not rel_emu <= emu_tol)
    else:
        bad = int(ar_q8_ref.ulp_violations(got, emu) > 0)
    bad += int(not rel <= tol)  # NaN fails
    bad += int(not all(torch.equal(outs[0].view(torch.int16), o.view(torch.int16)) for o in outs[1:]))
    bad += int(not torch.equal(again.view(torch.int16), ref.view(torch.int16)))
    bad += int(not torch.equal(again2.view(torch.int16), ref.view(torch.int16)))
    return bad, rel


def selftest(ws, group, pace, batches, hidden, dtype, rank, n, q8_tol=2e-2, world=4, stats=None):
    """Collective, deterministic on every rank. Returns (calls checked, mismatches over all ranks).
    Paced calls must be bit-identical to the tuned STAGED_RING; q8 calls go through q8_check (bounded error)."""
    import torch
    import torch.distributed as dist
    bad = checked = 0
    names = {i: k for k, i in ALL_VARIANTS.items()}
    sizes = [b for b in batches if ws.tuned_launch_config(torch.empty((b, hidden), dtype=dtype, device=ws.device))]
    q8_sizes_any = any(names[int(c.variant)] in Q8_VARIANTS for c in pace.values())  # prod inputs unchanged without q8
    for i in range(n):
        for b in sizes:  # all sizes, so paced calls interleave with STAGED / other tuned calls on one workspace
            g = torch.Generator(device=ws.device).manual_seed(1009 * i + 31 * b + rank)
            x = torch.randn((b, hidden), dtype=dtype, device=ws.device, generator=g) * (rank + 1)
            if i % 3 == 0:
                x[0, :64] = 0  # exact zeros: the sign of 0 must match the tuned kernel too
            if q8_sizes_any and i % 3 == 1 and hidden >= 256:
                x[-1, 128:256] = 0  # an all-zero 128-group on every rank (q8: zero scale, sign of zero)
            ref = ws.all_reduce(x).clone()
            cfg = pace.get(b)
            if cfg is None:
                continue
            if names[int(cfg.variant)] in Q8_VARIANTS:
                checked += 1
                qb, rel = q8_check(ws, group, x, cfg, names[int(cfg.variant)], q8_tol, world)
                bad += qb
                if stats is not None:
                    stats["max_rel"] = max(stats.get("max_rel", 0.0), rel)
                continue
            got = ws.all_reduce(x, config=cfg).clone()
            again = ws.all_reduce(x).clone()  # tuned right after a paced call (mixing in the other direction)
            checked += 1
            bad += int(not torch.equal(got.view(torch.int16), ref.view(torch.int16)))
            bad += int(not torch.equal(again.view(torch.int16), ref.view(torch.int16)))
    torch.cuda.synchronize(ws.device)
    t = torch.tensor([bad, checked], dtype=torch.int64, device=ws.device)
    dist.all_reduce(t, group=group)
    return int(t[1].item()), int(t[0].item())


def patch_module(mod):
    """Hook for vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce."""
    cls = mod.FlashInferPcieIpcAllReduce
    if getattr(cls, "_rtxopt_pace", False):
        return
    variant, vmap, geom, n = from_env()  # an invalid value raises inside the worker: the engine does not start
    label = variant
    q8 = q8_from_env()
    orig_setup, orig_ar = cls.setup, cls.all_reduce

    def setup(self, *, hidden_dim, dtype, capture_sizes, tune_cache):
        if self.disabled or self.workspace is not None:
            return orig_setup(self, hidden_dim=hidden_dim, dtype=dtype, capture_sizes=capture_sizes,
                              tune_cache=tune_cache)
        import torch
        # before the workspace is created: the whole workspace runs on the rtx module (the prebuilt q8 one if q8)
        fr = install_rtx_module(q8=q8 is not None)
        orig_setup(self, hidden_dim=hidden_dim, dtype=dtype, capture_sizes=capture_sizes, tune_cache=tune_cache)
        ws = self.workspace
        if self.disabled or ws is None:
            raise RuntimeError("RTXOPT_AR_PACE: the FlashInfer PCIe IPC all-reduce did not initialize")
        if self.world_size != 4:
            raise RuntimeError(f"RTXOPT_AR_PACE: kPace is world_size 4 only, got {self.world_size}")
        batches = tuple(sorted({int(s) for s in capture_sizes if s > 0}))
        inc_staged = os.environ.get("RTXOPT_AR_PACE_STAGED", "").strip() == "1"
        pace, tuned = build_map(ws, batches, self.hidden_dim, dtype, vmap, geom, include_staged=inc_staged)
        if not pace:
            raise RuntimeError(f"RTXOPT_AR_PACE/Q8: no capture size is tuned STAGED_RING within the mapped tokens "
                               f"{sorted(vmap)} (tuned {tuned}); refusing an inert arm")
        torch.accelerator.synchronize(self.device)
        ws.rebind_stream()
        stats = {}
        checked, bad = selftest(ws, self.group, pace, batches, self.hidden_dim, dtype, self.rank, n,
                                q8_tol=q8[2] if q8 else 2e-2, world=self.world_size, stats=stats)
        torch.accelerator.synchronize(self.device)
        ws.rebind_stream()
        if bad:
            raise RuntimeError(f"RTXOPT_AR_PACE self-test FAILED: {bad} mismatches (bit-exact for PACE*, bounded "
                               f"error / rank identity / clean workspace for q8) over {checked} paced calls x 4 ranks")
        self._rtx_pace = {b: c for b, c in pace.items()}
        names = {i: k for k, i in ALL_VARIANTS.items()}
        q8_sizes = sorted(b for b, c in pace.items() if names[int(c.variant)] in Q8_VARIANTS)
        if q8 is not None:
            if not q8_sizes and q8[0] != "MODULE":
                raise RuntimeError(f"RTXOPT_AR_Q8: no capture size in {sorted(q8[1])} is tuned STAGED_RING "
                                   f"(tuned {tuned}); refusing an inert arm")
            print(f"RTXOPT_AR_Q8 engaged (pid {os.getpid()}) rank={self.rank} variant={q8[0]} sizes={q8_sizes} "
                  f"module={fr.load_q8()[1]} " + (
                      "int8_off selftest=ok bitexact_vs_STAGED_RING (compiler control)" if q8[0] == "MODULE" else
                      f"tol={q8[2]:g} selftest=ok max_rel_vs_PACE_REL={stats.get('max_rel', float('nan')):.2e} "
                      f"ref_within_1ulp ranks_bitidentical (LOSSY: gate before any ship)"),
                  file=sys.stderr, flush=True)
        if label == "off":
            return
        desc = " ".join(f"{b}:{names[int(c.variant)]}/{c.blocks}x{c.threads}" for b, c in sorted(pace.items()))
        unused = sorted(set(vmap.values()) - {names[int(c.variant)] for c in pace.values()})
        mspec = os.environ.get("RTXOPT_AR_PACE_MAP", "").strip()
        kept = " ".join(f"{b}:{t[2]}/{t[0]}x{t[1]}" for b, t in sorted(tuned.items()) if b not in pace)
        print(f"RTXOPT_AR_PACE={variant} engaged (pid {os.getpid()}) rank={self.rank} "
              f"map={mspec or variant + '@' + os.environ.get('RTXOPT_AR_PACE_TOKENS', '4-64')} "
              f"{'RTXOPT_AR_PACE_STAGED=1 ' if inc_staged else ''}"
              f"module={fr.NAME_Q8 if q8 else fr.NAME} paced=[{desc}] unused_variants={unused or '-'} kept_tuned=[{kept}] selftest=ok calls={checked}x4ranks "
              f"bitexact_vs_STAGED_RING{' (q8 sizes: bounded error, see the RTXOPT_AR_Q8 line)' if q8_sizes else ''}",
              file=sys.stderr, flush=True)

    def all_reduce(self, inp):
        cfg = getattr(self, "_rtx_pace", None)
        cfg = cfg.get(inp.shape[0]) if cfg else None
        if cfg is not None:
            return self.workspace.all_reduce(inp, config=cfg)
        return orig_ar(self, inp)

    cls.setup = setup
    cls.all_reduce = all_reduce
    cls._rtxopt_pace = True
