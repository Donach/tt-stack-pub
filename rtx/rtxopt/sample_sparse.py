"""RTXOPT_SAMPLE_SPARSE=1: run top-k/top-p and the MTP rejection on the candidates of RTXOPT_TOPK_GATHER instead of
rebuilding 248,320-wide vocab rows for the stock sampler (registered by rtxopt/sitecustomize.py after TOPK_GATHER,
which it requires).

What it replaces. With TOPK_GATHER, an eligible verify step gathers each rank's top-KLOC (values, ids), so every row
has C = tp*KLOC = 128 candidates, then rebuilds a full-vocab row (candidates at their ids, FILL below them) and calls
the stock RejectionSampler: fp32 copy, thinking-budget forcing, temperature, the Triton top-k/top-p kernel over the
whole row (0.36 ms per B8 step), the per-8192-block logit stats over target AND draft logits, the rejection kernel,
and the per-1024-block Gumbel resample. That is ~0.75-0.85 ms of GPU time per step at B4/B8 (profile 11-09,
docs/walkthroughs/2026-11-09-rtx-full-cudagraph-scoping.md). This lever keeps TOPK_GATHER's candidates and runs
the same math on [rows, 128] in two Triton kernels:
  _ss_rows_kernel (one program per logits row): thinking-budget forcing, temperature, exact top-k (ties to the lower
    vocab id), top-p (a token stays iff the mass of the tokens ranked above it is < top_p), the target log-sum-exp,
    the greedy argmax (lowest id on ties), and the draft log-sum-exp over q's support;
  _ss_accept_kernel (one program per request): the stock acceptance loop (same uniform tl_rand32(seed, pos), same
    test log p(x) > log u + log q(x), greedy argmax match), then the residual max(p - q, 0) or the bonus row,
    sampled with vLLM's own gumbel_noised_argmax keyed by the VOCAB ID (not the column), so the draw is the one the
    stock resample kernel makes. Its final equal-score ties use the lowest vocab id too.

Why it is exact (relative to the TOPK_GATHER path that serves today). Let R be the rebuilt row: the C candidates at
their ids with their exact values, every other id at FILL < min(candidates) (TOPK_GATHER proves R agrees with the
true logits on every entry >= the k-th value; its boundary_ties counter flags the rows where it may not).
 1. Top-k on R keeps k <= KLOC <= C entries. FILL is below every candidate, so the kept entries are candidates, and
    their order (value desc, id asc) only reads candidate values and ids: the compact top-k keeps the same set.
 2. Top-p then only reads the kept values (probabilities exp(x - max) / sum over the kept set): same set, same rule.
 3. Every id outside the kept set is -inf after top-k/top-p in both, so the target log-probs, the greedy argmax, the
    residual max(p - q, 0) (-inf wherever p is -inf) and its Gumbel argmax only involve candidate ids. The noise is
    murmur3(seed, pos, vocab id) in both, so the draw is the same.
 4. Draft q (RTXOPT_PROB_DRAFT): draft_logits[slot, step] is -inf outside the <= PROB_DRAFT_K ids prob_draft wrote,
    and prob_draft records exactly those ids per (slot, step) in its prev_ids buffer. So q's log-sum-exp is computed
    over that support (the same values / T), and q(x) is read from draft_logits at x, as the stock kernel does.
    One-hot drafts (no draft_logits) use log q = 0 and the one-hot residual, as stock.
 5. Thinking budget: the stock ThinkingBudgetState.apply() runs unchanged (it also advances its marker cache once per
    step) on a strided scratch view whose rows are only `span` floats apart, so its single 1e9 store per forced row
    lands at a known slot; _ss_rows_kernel reads and clears it. A forced id that is a candidate gets 1e9; otherwise it
    replaces the candidate ranked last (value asc, id desc). That candidate is never kept: with the forced entry
    there are C+1 entries above FILL and top-k keeps k <= C of them, so rank C is dropped in R too.
 6. Temperature is the same fp32 Triton division (x / T, skipped at T in {0, 1}); 1e9 is written before it, as stock.
What is NOT bit-identical: sums. The stock target/draft log-sum-exp combines per-8192-block partials and the stock
top-p kernel sums its kept probabilities in buffer order; here they are summed over the compact row. So p(x), q(x)
and the top-p mass agree to fp32 rounding, not bitwise. A token can differ only when an acceptance test
log p(x) - log q(x) - log u, or a top-p cumulative mass - top_p, lands within a few ulp of 0 (or the stock pivot search
stops on its 18-iteration cap between two near-equal values). tests/test_sample_sparse_cpu.py runs vLLM's own kernels
(Triton CPU interpreter) on the full-vocab and the rebuilt rows and counts such events; the boot self-test and
tests/bench_sample_sparse_gpu.py require identical tokens on fixed seeds.

Eligibility: exactly TOPK_GATHER's (greedy or 1 <= top_k <= KLOC, no logprobs/penalties/bias/min_p/bad_words/
allowed ids/min_tokens/structured output; thinking budget allowed); anything else already takes the stock path.
Refused at boot (fail closed): RTXOPT_TOPK_GATHER off; draft_logits present without RTXOPT_PROB_DRAFT's state (q's
support unknown) or with a vocab width other than the target's; KLOC > C. Engine-wide refusals are TOPK_GATHER's.

Boot self-test (each TP rank, no collective, fail closed): synthetic verify batches at the served vocab through the
stock pipeline (rebuild + fp32 copy + forcing + vLLM apply_temperature + apply_top_k_top_p + rejection_sample) and
through this path, greedy / T=0.7,1.0,1.3 / top_k 1..KLOC / top_p 0.5..1, one-hot and probabilistic drafts,
placeholder drafts and forced thinking rows: identical sampled tokens and counts or the boot fails.
Synthetic q support uses the engine's actual prev_ids width, and both paths use its configured Gumbel precision,
so the self-test warms the same scalar/constexpr specializations that serving will request.
RTXOPT_SAMPLE_SPARSE_SELFTEST=0 skips it (banner selftest=skipped).
The NaN batch scan always uses fixed 32-row chunks; row count N stays runtime,
so small or larger serving batches reuse the row-count variant warmed at boot.

Banner, once per TP worker: `RTXOPT_SAMPLE_SPARSE engaged (pid N) cand=C kloc=.. tp=.. rank=.. q=prob|onehot
force=<E end ids>|off selftest=..`. TOPK_GATHER's stats line counts the engaged steps (sample_sparse=<n>).
Env: RTXOPT_SAMPLE_SPARSE=1 (needs RTXOPT_TOPK_GATHER=1), RTXOPT_SAMPLE_SPARSE_SELFTEST (1).
"""
import os
import sys

FLAG = "RTXOPT_SAMPLE_SPARSE"
NEG_INF = float("-inf")
FORCE_VALUE = 1.0e9          # what vLLM's _thinking_budget_kernel stores at the forced end-of-thinking id
BATCH_SCAN_ROWS = 32        # fixed process-wide tile; never derive a JIT constexpr from the step's row count


def env_int(name, default, env=None):
    env = os.environ if env is None else env
    v = env.get(name, "")
    return int(v) if v.strip() else default


def next_pow2(n):
    return 1 << max(0, int(n) - 1).bit_length()


# ---------------------------------------------------------------------------------------------------------------
# Kernels. Defined at module level when vLLM's Triton helpers import (vllm.triton_utils + the V2 gumbel module); the
# CPU test loads vLLM's kernel files into sys.modules first (tests/_vllm_kernels_cpu.py) and runs them interpreted.
# ---------------------------------------------------------------------------------------------------------------
try:
    from vllm.triton_utils import tl, tldevice, triton
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
except ImportError:
    triton = None

if triton is not None:
    BIG_ID = tl.constexpr(2 ** 40)

    @triton.jit
    def _ss_nan_blocks(x, ids, valid, BLOCK: tl.constexpr):
        # Stock discards a whole vocabulary block's maximum when it is NaN.
        blocks = ids // BLOCK
        nan = valid & (x != x)
        return tl.sum(((blocks[:, None] == blocks[None, :]) & nan[None, :]).to(tl.int32), axis=1) > 0

    @triton.jit
    def _ss_greedy_argmax(x, ids, valid, vocab_size, BLOCK: tl.constexpr):
        mx = tl.max(x, axis=0)
        am = tl.min(tl.where(valid & (x == mx), ids, BIG_ID), axis=0)
        if tl.sum((valid & (x != x)).to(tl.int32), axis=0) > 0:
            poisoned = _ss_nan_blocks(x, ids, valid, BLOCK)
            clean = valid & ~poisoned
            cmx = tl.max(tl.where(clean, x, float("-inf")), axis=0)
            am = tl.min(tl.where(clean & (x == cmx), ids, BIG_ID), axis=0)
            if cmx == float("-inf"):
                # If all block maxima become -inf, stock picks block 0 and its
                # local argmax (the first NaN there, or vocabulary token 0).
                first_nan = tl.min(tl.where(valid & (ids < BLOCK) & (x != x), ids, BIG_ID), axis=0)
                am = tl.where(first_nan == BIG_ID, 0, first_nan)
                finite = valid & (x > float("-inf")) & (x < float("inf"))
                if tl.sum(finite.to(tl.int32), axis=0) > 0:
                    # Rebuild's finite FILL wins in the first unpoisoned block
                    # when every finite candidate belongs to a poisoned block.
                    found = False
                    for b in range(tl.cdiv(vocab_size, BLOCK)):
                        bad = tl.sum((valid & (ids // BLOCK == b) & (x != x)).to(tl.int32), axis=0)
                        if (bad == 0) & ~found:
                            am = b.to(tl.int64) * BLOCK
                            found = True
        else:
            # No finite candidate means FILL is also -inf: stock's token 0
            # wins even when TOPK_GATHER did not retain it.
            am = tl.where(mx == float("-inf"), 0, am)
        return am

    @triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["N"])
    def _ss_rows_kernel(
        xp_ptr, idc_ptr, lse_ptr, dlse_ptr, amax_ptr,      # out [n, CP] fp32, [n, CP] int64, [n], [n], [n] int64
        vals_ptr, ids_ptr, C,                              # [n, C] fp32 / int64, contiguous
        eidx_ptr, lpos_ptr, N,                             # [n] row -> request slot, row -> local position
        temp_ptr, topk_ptr, topp_ptr, vocab_size,          # per slot
        force_ptr, force_span, end_ids_ptr, E,             # thinking-budget scratch, [E] end ids (int32)
        dl_ptr, dl_s0, dl_s1, qids_ptr, KQ, num_spec,      # draft logits [S+1, K, V] fp32, q support [(S+1)*K, KQ]
        CP: tl.constexpr, EP: tl.constexpr, QP: tl.constexpr, NP: tl.constexpr,
        HAS_FORCE: tl.constexpr, HAS_Q: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        req = tl.load(eidx_ptr + row).to(tl.int64)
        temp = tl.load(temp_ptr + req).to(tl.float32)
        offs = tl.arange(0, CP)
        valid = offs < C
        x = tl.load(vals_ptr + row * C + offs, mask=valid, other=float("-inf")).to(tl.float32)
        ids = tl.load(ids_ptr + row * C + offs, mask=valid, other=-1).to(tl.int64)

        if HAS_FORCE:
            # vLLM's thinking-budget kernel stored 1e9 at (row * span + forced id) of the scratch; read and clear it.
            fid = tl.full((), -1, tl.int64)
            for j in tl.static_range(EP):
                live = j < E
                f = tl.load(end_ids_ptr + j, mask=live, other=0).to(tl.int64)
                fv = tl.load(force_ptr + row * force_span + f, mask=live, other=0.0)
                hit = live & (fv != 0.0)
                fid = tl.where(hit & (fid < 0), f, fid)
                tl.store(force_ptr + row * force_span + f, 0.0, mask=hit)
            present = tl.max((valid & (ids == fid)).to(tl.int32), axis=0)
            # not a candidate: it takes the column of the candidate ranked last (value asc, id desc), which top-k
            # (k <= C of C+1 entries above FILL) never keeps. fid = -1 (nothing forced) matches no valid column.
            minv = tl.min(tl.where(valid, x, float("inf")), axis=0)
            last_id = tl.max(tl.where(valid & (x == minv), ids, -1), axis=0)
            repl_id = tl.where((fid >= 0) & (present == 0), last_id, -2)
            ids = tl.where(valid & (ids == repl_id), fid, ids)
            x = tl.where(valid & (ids == fid), 1.0e9, x)

        # temperature (stock _temperature_kernel: x / T for T not in {0, 1})
        do_t = (temp != 0.0) & (temp != 1.0)
        x = x / tl.where(do_t, temp, 1.0)

        mx = tl.max(x, axis=0)

        # top-k: rank = number of entries before this one in (value desc, id asc) order
        k = tl.load(topk_ptr + req)
        p = tl.load(topp_ptr + req).to(tl.float32)
        before = ((x[None, :] > x[:, None]) | ((x[None, :] == x[:, None]) & (ids[None, :] < ids[:, None])))
        before = before & valid[None, :]
        rank = tl.sum(before.to(tl.int32), axis=1)
        kk = tl.where(k >= vocab_size, CP + 1, k)          # top_k == vocab: no top-k
        keep = valid & (x > float("-inf")) & (rank < kk)
        # top-p: keep iff the mass of the kept entries ranked before it is < p (the smallest prefix reaching p)
        e = tl.where(keep, tl.exp(x - mx), 0.0)
        pr = e / tl.sum(e, axis=0)
        above = tl.sum(tl.where((rank[None, :] < rank[:, None]) & keep[None, :], pr[None, :], 0.0), axis=1)
        pth = tl.where(p >= 1.0, 2.0, p)                    # top_p == 1: no top-p (above <= 1 + rounding)
        keep = keep & (above < pth)
        xp = tl.where(keep, x, float("-inf"))
        xp = tl.where(temp == 0.0, x, xp)                   # greedy rows: only the argmax and the row max are read
        if tl.sum((valid & (x != x)).to(tl.int32), axis=0) > 0:
            # Stock's strict keep_mask removes NaNs ONLY when a finite pivot
            # actually masks the row. With no active top-k, NaNs poison the
            # standalone top-p sum/pivot and its guard leaves the row unchanged.
            # All-nonfinite rows likewise have no finite cutoff. An active
            # top-k with finite logits excludes NaNs from its pivot/probability
            # support and removes them in the final strict keep_mask.
            #
            # Stock dispatch is batch-wide: even a greedy row gets masked if
            # another request (or thinking budget) enables logits processing.
            # Read that decision on device, only in this exceptional branch.
            # NP is fixed for boot and serving. Loop over runtime N rather
            # than specializing a new kernel for each row-count power of two.
            processing = tl.full((), HAS_FORCE, tl.int1)
            for start in range(0, N, NP):
                ro = start + tl.arange(0, NP)
                slots = tl.load(eidx_ptr + ro, mask=ro < N, other=0).to(tl.int64)
                bt = tl.load(temp_ptr + slots, mask=ro < N, other=0.0)
                bk = tl.load(topk_ptr + slots, mask=ro < N, other=0)
                bp = tl.load(topp_ptr + slots, mask=ro < N, other=1.0)
                needs = (ro < N) & (bt != 0.0) & ((bt != 1.0) | (bk != vocab_size) | (bp != 1.0))
                processing |= tl.sum(needs.to(tl.int32), axis=0) > 0
            masks_nan = processing & (k < vocab_size) & (mx > float("-inf")) & (mx < float("inf"))
            xp = tl.where(masks_nan, tl.where(keep, x, float("-inf")), x)
        xp = tl.where(valid, xp, float("-inf"))
        # Verification stats must see the post-mask row, as in stock. Bonus
        # resampling reads this same row with its distinct 1024-wide blocks.
        am = _ss_greedy_argmax(xp, ids, valid, vocab_size, BLOCK=8192)
        tl.store(amax_ptr + row, am)
        mk = tl.max(xp, axis=0)
        lse = mk + tl.log(tl.sum(tl.where(xp > float("-inf"), tl.exp(xp - mk), 0.0), axis=0))
        lse = tl.where(tl.sum((valid & (xp != xp)).to(tl.int32), axis=0) > 0, float("nan"), lse)
        tl.store(xp_ptr + row * CP + offs, xp)
        tl.store(idc_ptr + row * CP + offs, ids)
        tl.store(lse_ptr + row, lse)

        dlse = 0.0
        if HAS_Q:
            lp = tl.load(lpos_ptr + row).to(tl.int64)
            qo = tl.arange(0, QP)
            use = (lp < num_spec) & (temp > 0.0)
            qm = (qo < KQ) & use
            qid = tl.load(qids_ptr + (req * num_spec + lp) * KQ + qo, mask=qm, other=-1).to(tl.int64)
            qm = qm & (qid >= 0)
            ql = tl.load(dl_ptr + req * dl_s0 + lp * dl_s1 + qid, mask=qm, other=float("-inf")).to(tl.float32)
            ql = ql / tl.where(temp > 0.0, temp, 1.0)
            qmx = tl.max(ql, axis=0)
            qs = tl.sum(tl.where(ql > float("-inf"), tl.exp(ql - qmx), 0.0), axis=0)
            dlse = tl.where(qmx > float("-inf"), qmx + tl.log(qs), float("-inf"))
        tl.store(dlse_ptr + row, dlse)

    @triton.jit
    def _ss_accept_kernel(
        sampled_ptr, sampled_stride, num_sampled_ptr,      # out [num_reqs, K+1] int64, [num_reqs] int32
        xp_ptr, idc_ptr, lse_ptr, dlse_ptr, amax_ptr,      # from _ss_rows_kernel
        draft_sampled_ptr, pos_ptr,                        # [n]
        cu_ptr, idx_mapping_ptr,                           # [num_reqs + 1], [num_reqs]
        temp_ptr, seed_ptr,                                # per slot
        dl_ptr, dl_s0, dl_s1, vocab_size,
        CP: tl.constexpr, HAS_Q: tl.constexpr, USE_FP64: tl.constexpr,
    ):
        r = tl.program_id(0)
        req = tl.load(idx_mapping_ptr + r).to(tl.int64)
        start = tl.load(cu_ptr + r).to(tl.int64)
        end = tl.load(cu_ptr + r + 1)
        num_draft = end - start - 1
        seed = tl.load(seed_ptr + req)
        temp = tl.load(temp_ptr + req).to(tl.float32)
        is_greedy = temp == 0.0
        offs = tl.arange(0, CP)

        # stock _rejection_kernel (Leviathan acceptance / greedy argmax match), same control flow
        accepted_length = tl.zeros((), tl.int64)
        verifying = True
        for i in range(num_draft):
            logit_idx = start + i
            draft = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
            is_valid_draft = draft >= 0
            draft = tl.maximum(0, draft)
            if not is_greedy:
                verifying &= is_valid_draft
            if verifying:
                pos = tl.load(pos_ptr + logit_idx)
                u = tl_rand32(seed, pos, includes_zero=False)
                if is_greedy:
                    target_argmax = tl.load(amax_ptr + logit_idx)
                    accepted = (target_argmax == draft) & is_valid_draft
                    verifying = accepted
                    accepted_length += accepted
                    tok = tl.where(accepted, draft, target_argmax)
                    tl.store(sampled_ptr + r * sampled_stride + i,
                             tl.where((tok >= 0) & (tok < vocab_size), tok, 0))
                else:
                    xr = tl.load(xp_ptr + logit_idx * CP + offs)
                    ir = tl.load(idc_ptr + logit_idx * CP + offs)
                    target_logit = tl.max(tl.where(ir == draft, xr, float("-inf")), axis=0)
                    target_logprob = target_logit - tl.load(lse_ptr + logit_idx)
                    if HAS_Q:
                        draft_logit = tl.load(dl_ptr + req * dl_s0 + i * dl_s1 + draft).to(tl.float32) / temp
                        draft_logprob = draft_logit - tl.load(dlse_ptr + logit_idx)
                    else:
                        draft_logprob = 0.0
                    accepted = target_logprob > tl.log(u) + draft_logprob
                    verifying = accepted
                    accepted_length += accepted
                    tl.store(sampled_ptr + r * sampled_stride + i,
                             tl.where((draft >= 0) & (draft < vocab_size), draft, 0))

        tl.store(num_sampled_ptr + r, (accepted_length + 1).to(tl.int32))
        # stock _resample_kernel + _insert_resampled_kernel
        rr = start + accepted_length
        is_bonus = rr == end - 1
        if (not is_greedy) or is_bonus:
            if is_greedy:
                # Bonus resampling uses 1024-wide blocks, whereas verification
                # stats use 8192. They differ on NaN rows, so mirror both.
                x = tl.load(xp_ptr + rr * CP + offs)
                ids = tl.load(idc_ptr + rr * CP + offs)
                tok = _ss_greedy_argmax(x, ids, ids >= 0, vocab_size, BLOCK=1024)
            else:
                rej = tl.load(draft_sampled_ptr + rr + 1, mask=not is_bonus, other=0)
                use_target = is_bonus | (rej < 0)
                x = tl.load(xp_ptr + rr * CP + offs)
                ids = tl.load(idc_ptr + rr * CP + offs)
                valid = ids >= 0
                if HAS_Q:
                    target_log_probs = x - tl.load(lse_ptr + rr)
                    dmask = valid & (tl.where(use_target, 0, 1) != 0)
                    dlg = tl.load(dl_ptr + req * dl_s0 + accepted_length * dl_s1 + ids, mask=dmask,
                                  other=float("-inf")).to(tl.float32) / temp
                    draft_log_probs = dlg - tl.load(dlse_ptr + rr)
                    ratio = tl.exp(draft_log_probs - target_log_probs)
                    resid = tl.where(ratio < 1.0, target_log_probs + tldevice.log1p(-ratio), float("-inf"))
                    resid = resid.to(tl.float32)
                else:
                    resid = tl.where(ids != rej, x, float("-inf"))
                resid = tl.where(use_target, x, resid)
                # The stock helper breaks final noised-score ties by column.
                # Sort only here, after all probability reductions, so columns
                # follow vocabulary order without changing logits or noise keys.
                order = tl.sort(tl.where(valid, ids, BIG_ID) * CP + offs, descending=False)
                cols = (order % CP).to(tl.int32)
                resid = tl.gather(resid, cols, axis=0)
                ids = tl.gather(ids, cols, axis=0)
                valid = ids >= 0
                first_nan = tl.full((), BIG_ID, tl.int64)
                if tl.sum((valid & (resid != resid)).to(tl.int32), axis=0) > 0:
                    first_nan = tl.min(tl.where(valid & (ids < 1024) & (resid != resid), ids, BIG_ID), axis=0)
                    resid = tl.where(_ss_nan_blocks(resid, ids, valid, BLOCK=1024), float("-inf"), resid)
                pos = tl.load(pos_ptr + rr)
                value, j = gumbel_noised_argmax(resid, ids, valid, seed, pos, temp, IS_DRAFTING=False,
                                                USE_FP64=USE_FP64, APPLY_TEMPERATURE=False)
                tok = tl.sum(tl.where(offs == j, ids, 0), axis=0)
                # With no surviving maximum, stock chooses block 0's local
                # argmax: the first NaN there, or token 0 for an all--inf block.
                fallback = tl.where(first_nan == BIG_ID, 0, first_nan)
                tok = tl.where((value != value) | (value == float("-inf")), fallback, tok)
            tl.store(sampled_ptr + r * sampled_stride + accepted_length,
                     tl.where((tok >= 0) & (tok < vocab_size), tok, 0))


def sample_core(vals, ids, draft_sampled, pos, cu, idx_mapping, eidx, lpos, temperature, seeds, top_k, top_p,
                vocab_size, num_spec, draft_logits=None, q_ids=None, force=None, use_fp64=False):
    """The lever on candidate tensors. vals/ids [n, C] (fp32 exact values / int64 vocab ids), draft_sampled/pos [n],
    cu [num_reqs+1] int32, idx_mapping [num_reqs], eidx/lpos [n], temperature/seeds/top_k/top_p per slot,
    draft_logits [S+1, K, V] fp32 or None, q_ids [(S+1)*K, KQ] int64 (q's support per (slot, step)) when
    draft_logits is given, force = (scratch fp32, span, end_ids int32 [E]) or None.
    Returns (sampled [num_reqs, K+1] int64, num_sampled [num_reqs] int32) as stock rejection_sample."""
    import torch
    if triton is None:
        raise RuntimeError(f"{FLAG}: vllm.triton_utils / gumbel helpers not importable")
    n, C = vals.shape
    nreq = cu.shape[0] - 1
    dev = vals.device
    CP = next_pow2(C)
    vals = vals.float().contiguous()
    ids = ids.to(torch.int64).contiguous()
    xp = torch.empty((n, CP), dtype=torch.float32, device=dev)
    idc = torch.empty((n, CP), dtype=torch.int64, device=dev)
    lse = torch.empty(n, dtype=torch.float32, device=dev)
    dlse = torch.empty(n, dtype=torch.float32, device=dev)
    amax = torch.empty(n, dtype=torch.int64, device=dev)
    has_q = draft_logits is not None
    if has_q:
        dl, s0, s1 = draft_logits, draft_logits.stride(0), draft_logits.stride(1)
        qids, kq = q_ids, q_ids.shape[1]
    else:
        dl, s0, s1, qids, kq = vals, 0, 0, ids, 1
    if force is not None:
        fbuf, span, end_ids = force
        ne = end_ids.shape[0]
    else:
        fbuf, span, end_ids, ne = vals, 0, cu, 0
    _ss_rows_kernel[(n,)](
        xp, idc, lse, dlse, amax, vals, ids, C, eidx, lpos, n, temperature, top_k, top_p, vocab_size,
        fbuf, span, end_ids, ne, dl, s0, s1, qids, kq, num_spec,
        CP=CP, EP=max(1, next_pow2(ne)), QP=next_pow2(kq), NP=BATCH_SCAN_ROWS, HAS_FORCE=force is not None, HAS_Q=has_q,
        num_warps=4)
    sampled = torch.empty((nreq, num_spec + 1), dtype=torch.int64, device=dev)
    num_sampled = torch.empty(nreq, dtype=torch.int32, device=dev)
    _ss_accept_kernel[(nreq,)](
        sampled, sampled.stride(0), num_sampled, xp, idc, lse, dlse, amax, draft_sampled, pos, cu, idx_mapping,
        temperature, seeds, dl, s0, s1, vocab_size, CP=CP, HAS_Q=has_q, USE_FP64=bool(use_fp64), num_warps=2)
    return sampled, num_sampled


# ---------------------------------------------------------------------------------------------------------------
# The stock path the lever replaces (RejectionSampler._verify on TOPK_GATHER's rebuilt row), for the self-test, the
# CPU test and the GPU microbench. `k` holds the vLLM kernel modules: gumbel (apply_temperature), topk_topp
# (apply_top_k_top_p_triton), rs_utils (rejection_sample).
# ---------------------------------------------------------------------------------------------------------------
def stock_core(k, logits, draft_sampled, pos, cu, idx_mapping, eidx, lpos, temperature, seeds, top_k, top_p,
               vocab_size, num_spec, draft_logits=None, force_fn=None, uses_budget=False, use_fp64=False,
               slots_np=None, temp_np=None, topk_np=None, topp_np=None):
    """logits [n, V] (the row the stock sampler gets: TOPK_GATHER's rebuild, or the true full row). Mirrors
    Sampler.apply_sampling_params (fp32 copy only when a request needs processing, thinking budget, temperature
    skipped when every T is 0 or 1, top-k/top-p skipped when no row uses them) and rejection_sample. force_fn(x):
    the thinking-budget step on the fp32 [n, V] logits (ThinkingBudgetState.apply, or a stand-in). The *_np host
    arrays are per batch request (the sampler's host-side decisions)."""
    import numpy as np
    import torch
    t, kk, pp = temp_np[slots_np], topk_np[slots_np], topp_np[slots_np]
    needs = ((t != 0.0) & ((t != 1.0) | (kk != vocab_size) | (pp != 1.0))) | uses_budget
    x = logits
    if np.any(needs):
        x = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
        if force_fn is not None:
            force_fn(x)
        if not np.all((t == 0.0) | (t == 1.0)):
            k.gumbel.apply_temperature(x, eidx, temperature)
        do_k, do_p = np.any(kk != vocab_size), np.any(pp != 1.0)
        if do_k or do_p:
            x = k.topk_topp.apply_top_k_top_p_triton(x, top_k[eidx.long()] if do_k else None,
                                                     top_p[eidx.long()] if do_p else None)
    return k.rs_utils.rejection_sample(x, draft_logits, draft_sampled, cu, pos, idx_mapping, eidx, lpos, temperature,
                                       seeds, num_spec, None, use_fp64=use_fp64)


# ---------------------------------------------------------------------------------------------------------------
# Synthetic verify batches (self-test, CPU test, GPU microbench)
# ---------------------------------------------------------------------------------------------------------------
def make_batch(gen, nreq, num_spec, vocab, tp, kloc, dev, kind="mix", kq=20, prob_q=True, force=False,
               placeholders=True, n_slots=None, bf16=True):
    """A verify batch shaped like the served one: per request 1..K+1 logits rows, logits [n, V] like an LM step
    (bulk + a few dominant tokens, bf16), TOPK_GATHER candidates from tp equal shards, drafts drawn from q (prob)
    or from the target top (one-hot), q written like prob_draft (draft_logits -inf outside <= kq ids, q_ids =
    those ids). Returns a dict of tensors + host arrays."""
    import numpy as np
    import torch
    S = n_slots or (nreq + 3)
    slots = torch.randperm(S, generator=gen)[:nreq]
    nrows = []
    for r in range(nreq):
        nrows.append(num_spec + 1 if (kind != "ragged" or r % 3) else int(torch.randint(1, num_spec + 2, (1,),
                                                                                         generator=gen)))
    n = sum(nrows)
    cu = np.concatenate([[0], np.cumsum(nrows)]).astype(np.int32)
    eidx = np.concatenate([[int(slots[r])] * nrows[r] for r in range(nreq)]).astype(np.int32)
    lpos = np.concatenate([np.arange(nrows[r]) for r in range(nreq)]).astype(np.int32)
    temp = np.zeros(S, np.float32)
    topk = np.full(S, vocab, np.int32)
    topp = np.ones(S, np.float32)
    seeds = np.array([int(v) for v in torch.randint(-2 ** 62, 2 ** 62, (S,), generator=gen)], np.int64)
    choices = [(0.0, vocab, 1.0), (1.0, 20, 0.95), (1.0, 20, 0.95), (0.7, 5, 0.9), (1.3, kloc, 1.0),
               (1.0, 1, 0.95), (1.0, 20, 0.5), (0.0, 20, 0.95), (1.0, kloc, 0.95)]
    for r in range(nreq):
        c = choices[int(torch.randint(len(choices), (1,), generator=gen))] if kind != "served" else (1.0, 20, 0.95)
        temp[int(slots[r])], topk[int(slots[r])], topp[int(slots[r])] = c
    x = torch.randn(n, vocab, generator=gen) * 2.0
    for i in range(n):
        nd = int(torch.randint(1, 12, (1,), generator=gen))
        idx = torch.randint(vocab, (nd,), generator=gen)
        x[i, idx] += torch.linspace(float(torch.rand(1, generator=gen)) * 10 + 4, 3.0, nd)
    if kind == "ties":
        x = (x * 0.5 + 20).round()           # many exact ties among the top
    logits = x.to(torch.bfloat16 if bf16 else torch.float32)
    vals, ids = candidates(logits, tp, kloc)
    # draft distribution q per (slot, step): top-kq of a perturbed copy, truncated like prob_draft
    dl = torch.full((S + 1, num_spec, vocab), NEG_INF) if prob_q else None
    q_ids = torch.full(((S + 1) * num_spec, kq), -1, dtype=torch.int64)
    draft = np.full(n, -1, np.int64)
    pos = np.zeros(n, np.int64)
    for r in range(nreq):
        s = int(slots[r])
        noise = float(torch.rand(1, generator=gen)) * 1.5   # draft head = target + noise: 0 = near-perfect drafts
        base = int(torch.randint(100, 30000, (1,), generator=gen))
        for j in range(nrows[r]):
            row = cu[r] + j
            pos[row] = base + j
            if j == 0:
                draft[row] = int(torch.randint(vocab, (1,), generator=gen))   # the last sampled token
                continue
            prev = row - 1                                                      # the draft verified on row-1
            if prob_q:
                h = logits[prev].float() + torch.randn(vocab, generator=gen) * noise
                hv, hi = torch.topk(h, kq)
                t = float(temp[s]) if temp[s] > 0 else 1.0
                qv = hv.clone()
                nk = max(1, min(kq, int(torch.randint(1, kq + 1, (1,), generator=gen))))
                qv[nk:] = NEG_INF
                dl[s, j - 1, hi[:nk]] = qv[:nk]
                q_ids[s * num_spec + j - 1, :nk] = hi[:nk]
                pq = torch.softmax(qv / t, dim=-1)
                d = int(hi[int(torch.multinomial(pq, 1, generator=gen))])
            else:
                d = int(torch.topk(logits[prev].float(), 3).indices[int(torch.randint(3, (1,), generator=gen))])
            draft[row] = d
        if placeholders and nrows[r] > 2 and float(torch.rand(1, generator=gen)) < 0.1:
            draft[cu[r] + nrows[r] - 1] = -1
    fr = None
    if force:
        rows = [i for i in range(n) if float(torch.rand(1, generator=gen)) < 0.3]
        fr = (torch.tensor(rows, dtype=torch.int64), torch.zeros(len(rows), dtype=torch.int64))
    T = lambda a, dt=None: torch.as_tensor(a, dtype=dt).to(dev)  # noqa: E731
    return dict(
        logits=logits.to(dev), vals=vals.to(dev), ids=ids.to(dev), cu=T(cu), eidx=T(eidx), lpos=T(lpos),
        idx_mapping=T(slots.numpy().astype(np.int32)), slots_np=slots.numpy(), temp=T(temp), seeds=T(seeds),
        top_k=T(topk), top_p=T(topp), temp_np=temp, topk_np=topk, topp_np=topp, draft=T(draft), pos=T(pos),
        draft_logits=None if dl is None else dl.to(dev), q_ids=q_ids.to(dev), force_rows=fr, n=n, S=S)


def candidates(logits, tp, kloc):
    """TOPK_GATHER's candidates from tp equal vocab shards: (vals [n, tp*kloc] fp32, ids int64), rank-major."""
    import torch
    per = logits.shape[1] // tp
    pv, pi = [], []
    for s in range(tp):
        v, i = torch.topk(logits[:, s * per:(s + 1) * per].float(), kloc, dim=-1)
        pv.append(v)
        pi.append(i + s * per)
    return torch.cat(pv, dim=-1), torch.cat(pi, dim=-1)


def rebuild(vals, ids, vocab, dtype):
    """TOPK_GATHER's rebuilt row (FILL floor), without importing topk_gather (same formula)."""
    import torch
    cmin = vals.amin(dim=-1)
    f = (cmin - 2.0 - cmin.abs() / 32.0).to(dtype)
    out = f[:, None].expand(vals.shape[0], vocab).contiguous()
    out.scatter_(1, ids, vals.to(dtype))
    return out


def force_span(end_ids):
    return max(end_ids) - min(end_ids) + 1


def strided_scratch(buf, n, vocab, span):
    """The [n, vocab] 'logits' view the thinking-budget kernel writes into: rows `span` floats apart, so its one
    store per forced row (at an end id) lands at buf[row * span + id] without a [n, vocab] allocation."""
    import torch
    return torch.as_strided(buf, (n, vocab), (span, 1))


def force_scratch(force_fn, n, vocab, end_ids, dev):
    """Lever-side forcing input: a zeroed scratch, force_fn applied to its strided view (as SampleSparse.run applies
    ThinkingBudgetState.apply), returned as sample_core's `force` argument."""
    import torch
    span = force_span(end_ids)
    buf = torch.zeros((n - 1) * span + vocab, dtype=torch.float32, device=dev)
    force_fn(strided_scratch(buf, n, vocab, span))
    return buf, span, torch.as_tensor(end_ids, dtype=torch.int32, device=dev)


def rows_force_fn(rows, cols):
    """A thinking-budget stand-in: 1e9 at (rows[i], cols[i]) of whatever [n, V] tensor it is given."""
    def fn(x):
        for r, c in zip(rows.tolist(), cols.tolist()):
            x[r, c] = FORCE_VALUE
    return fn


def compare(b, out_a, out_b, nreq):
    """Number of requests whose (num_sampled, sampled[:num_sampled]) differ."""
    sa, na = out_a
    sb, nb = out_b
    sa, na, sb, nb = sa.cpu(), na.cpu(), sb.cpu(), nb.cpu()
    bad = 0
    for r in range(nreq):
        m = int(na[r])
        if int(nb[r]) != m or not bool((sa[r, :m] == sb[r, :m]).all()):
            bad += 1
    return bad


# ---------------------------------------------------------------------------------------------------------------
# vLLM glue
# ---------------------------------------------------------------------------------------------------------------
class VllmOps:
    def __init__(self):
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
        self.gather_draft_sampled = gather_draft_sampled
        self.get_num_sampled_and_rejected = get_num_sampled_and_rejected
        self.SamplerOutput = SamplerOutput
        self.LogitsContext = LogitsContext


class SampleSparse:
    def __init__(self, tg, ops=None):
        """tg: the runner's TopkGather (rtxopt/topk_gather.py), already built and self-tested."""
        import torch
        self.tg = tg
        self.runner = tg.runner
        self.rs = tg.rs
        self.sampler = tg.sampler
        self.ops = ops if ops is not None else VllmOps()
        self.C = tg.tp * tg.kloc
        self.vocab = tg.vocab
        self.num_spec = int(self.rs.num_speculative_steps)
        self.steps = 0
        dev = getattr(self.runner, "device", "cpu")
        self.dev = dev
        ts = getattr(self.sampler, "thinking_budget_state", None)
        self.ts = ts if (ts is not None and getattr(ts, "enabled", False)) else None
        self.force_ids = []
        self.fbuf = None
        if self.ts is not None:
            self.force_ids = [int(v) for v in self.ts.reasoning_end_token_ids.tolist()]
            self.end_ids = self.ts.reasoning_end_token_ids.to(torch.int32)
            self.span = force_span(self.force_ids)
            self._alloc_force(int(self.runner.max_num_reqs) * (self.num_spec + 1))

    def _alloc_force(self, rows):
        import torch
        self.force_cap = rows
        self.fbuf = torch.zeros((rows - 1) * self.span + self.vocab, dtype=torch.float32, device=self.dev)

    def q_state(self):
        """(draft_logits, q_ids) for probabilistic drafts, (None, None) for one-hot drafts."""
        spec = self.runner.speculator
        dl = getattr(spec, "draft_logits", None)
        if dl is None:
            return None, None
        pd = getattr(spec, "_rtxopt_pd", None)
        return dl, pd.prev_ids

    def check_config(self):
        import torch
        bad = []
        if self.tg.kloc > self.C:
            bad.append(f"KLOC {self.tg.kloc} > candidates {self.C}")
        spec = self.runner.speculator
        dl = getattr(spec, "draft_logits", None)
        if dl is not None:
            pd = getattr(spec, "_rtxopt_pd", None)
            if pd is None:
                bad.append("draft_logits without RTXOPT_PROB_DRAFT state (q's support is unknown)")
            else:
                if dl.dtype != torch.float32 or dl.dim() != 3:
                    bad.append(f"draft_logits {dl.dtype} {tuple(dl.shape)} (want fp32 [S+1, K, V])")
                if int(dl.shape[-1]) != self.vocab:
                    bad.append(f"draft_logits vocab {dl.shape[-1]} != target {self.vocab}")
                if int(dl.shape[1]) != self.num_spec:
                    bad.append(f"draft_logits steps {dl.shape[1]} != num_speculative_steps {self.num_spec}")
                if tuple(pd.prev_ids.shape) != (int(dl.shape[0]) * int(dl.shape[1]), int(pd.kloc)):
                    bad.append(f"prob_draft prev_ids {tuple(pd.prev_ids.shape)} vs draft_logits {tuple(dl.shape)}")
        if getattr(self.sampler, "use_fp64_gumbel", False) not in (False, True):
            bad.append("use_fp64_gumbel")
        if bad:
            raise ValueError(f"{FLAG}=1 refuses this engine config: {'; '.join(bad)}")

    def run(self, vals, ids, input_batch):
        """The eligible verify step (TopkGather decided eligibility). Returns a stock SamplerOutput."""
        import numpy as np
        import torch
        ops, s = self.ops, self.sampler
        ss = s.sampling_states
        nreq = input_batch.num_reqs
        n = int(input_batch.cu_num_logits_np[nreq])
        draft_sampled, pos = ops.gather_draft_sampled(
            input_batch.input_ids, input_batch.positions, input_batch.logits_indices,
            input_batch.expanded_idx_mapping, input_batch.expanded_local_pos, s.req_states.prefill_len.gpu)
        draft_sampled, pos = draft_sampled[:n], pos[:n]
        eidx = input_batch.expanded_idx_mapping[:n]
        lpos = input_batch.expanded_local_pos[:n]
        idx_mapping = input_batch.idx_mapping[:nreq]
        idx_np = input_batch.idx_mapping_np[:nreq]
        cu = input_batch.cu_num_logits[:nreq + 1]
        force = None
        if self.ts is not None and np.any(self.ts.use_thinking_budget[idx_np]):
            if n > self.force_cap:
                self._alloc_force(n)
            view = strided_scratch(self.fbuf, n, self.vocab, self.span)
            ctx = ops.LogitsContext(expanded_idx_mapping=eidx, idx_mapping=idx_mapping, idx_mapping_np=idx_np,
                                    expanded_local_pos=lpos, input_ids=draft_sampled, pos=pos,
                                    seq_lens_upper_bound_np=input_batch.seq_lens_cpu_upper_bound.numpy()[:nreq])
            self.ts.apply(view, ctx)       # stock: also advances its marker cache, once per step as in stock
            force = (self.fbuf, self.span, self.end_ids)
        dl, qids = self.q_state()
        sampled, num_sampled = sample_core(
            vals[:n], ids[:n], draft_sampled, pos, cu, idx_mapping, eidx, lpos, ss.temperature.gpu, ss.seeds.gpu,
            ss.top_k.gpu, ss.top_p.gpu, int(ss.vocab_size), self.num_spec, draft_logits=dl, q_ids=qids,
            force=force, use_fp64=bool(s.use_fp64_gumbel))
        num_sampled, num_rejected = ops.get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            s.req_states.prefill_len.gpu)
        self.steps += 1
        return ops.SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                                 num_sampled=num_sampled, num_rejected=num_rejected)

    # -- boot self-test --------------------------------------------------------------------------------------
    def self_test(self, kernels=None, trials=12):
        """Rank-local (no collective). Synthetic batches at the served vocab through stock_core (vLLM's kernels on
        TOPK_GATHER's rebuilt row) and sample_core; raises on any token difference."""
        import torch
        if kernels is None:
            import types
            from vllm.v1.sample.ops import topk_topp_triton
            from vllm.v1.worker.gpu.sample import gumbel
            from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils
            kernels = types.SimpleNamespace(gumbel=gumbel, topk_topp=topk_topp_triton, rs_utils=rejection_sampler_utils)
        gen = torch.Generator().manual_seed(20261109)
        end_ids = self.force_ids or [self.vocab - 7]
        _, q_ids = self.q_state()
        kq = int(q_ids.shape[1]) if q_ids is not None else 20
        use_fp64 = bool(self.sampler.use_fp64_gumbel)
        nreqs = total = 0
        for t in range(trials):
            prob_q, force = t % 2 == 0, t % 3 == 1
            kind = ("mix", "ragged", "ties", "served")[t % 4]
            b = make_batch(gen, 4 + t % 5, self.num_spec, self.vocab, self.tg.tp, self.tg.kloc, self.dev, kind=kind,
                           prob_q=prob_q, force=force, kq=kq)
            if force:
                fr = b["force_rows"]
                b["force_rows"] = (fr[0], torch.full_like(fr[1], end_ids[t % len(end_ids)]))
            nreq = b["cu"].shape[0] - 1
            reb = rebuild(b["vals"], b["ids"], self.vocab, b["logits"].dtype)
            common = (b["draft"], b["pos"], b["cu"], b["idx_mapping"], b["eidx"], b["lpos"], b["temp"], b["seeds"],
                      b["top_k"], b["top_p"], self.vocab, self.num_spec)
            ffn = rows_force_fn(*b["force_rows"]) if force else None
            want = stock_core(kernels, reb, *common, draft_logits=b["draft_logits"], force_fn=ffn,
                              uses_budget=force, slots_np=b["slots_np"], temp_np=b["temp_np"],
                              topk_np=b["topk_np"], topp_np=b["topp_np"], use_fp64=use_fp64)
            fa = force_scratch(ffn, b["n"], self.vocab, end_ids, self.dev) if force else None
            got = sample_core(b["vals"], b["ids"], *common, draft_logits=b["draft_logits"], q_ids=b["q_ids"],
                              force=fa, use_fp64=use_fp64)
            bad = compare(b, want, got, nreq)
            if bad:
                raise RuntimeError(f"{FLAG} self-test: trial {t} ({kind}, q={'prob' if prob_q else 'onehot'}, "
                                   f"force={force}): {bad}/{nreq} requests differ from the stock sampler")
            nreqs += nreq
            total += int(want[1].sum())
        try:
            kernels.topk_topp.reset_buffer_cache()
        except Exception:  # noqa: BLE001 - memory hygiene only
            pass
        return f"ok trials={trials} reqs={nreqs} tokens={total}"


def patch_model_runner(mod):
    """Registered after topk_gather.patch_model_runner on vllm.v1.worker.gpu.model_runner."""
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_ss", False):
        return
    if os.environ.get("RTXOPT_TOPK_GATHER") != "1" or not getattr(cls, "_rtxopt_tg", False):
        raise RuntimeError(f"{FLAG}=1 needs RTXOPT_TOPK_GATHER=1 (its candidates are this lever's input)")
    if triton is None:
        raise RuntimeError(f"{FLAG}=1: vllm.triton_utils / vllm.v1.worker.gpu.sample.gumbel not importable")
    orig_load = cls.load_model

    def load_model(self, *a, **kw):
        out = orig_load(self, *a, **kw)
        import torch
        tg = getattr(self, "_rtxopt_topk_gather", None)
        if tg is None:
            raise RuntimeError(f"{FLAG}: the runner has no TOPK_GATHER state after load_model")
        ss = SampleSparse(tg)
        ss.check_config()
        st = "skipped"
        if env_int("RTXOPT_SAMPLE_SPARSE_SELFTEST", 1) == 1:
            st = ss.self_test()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        tg.sparse = ss
        dl, _ = ss.q_state()
        print(f"{FLAG} engaged (pid {os.getpid()}) cand={ss.C} kloc={tg.kloc} tp={tg.tp} rank={tg.tp_rank} "
              f"vocab={ss.vocab} q={'prob' if dl is not None else 'onehot'} "
              f"force={','.join(map(str, ss.force_ids)) if ss.ts is not None else 'off'} selftest={st}",
              file=sys.stderr, flush=True)
        return out

    cls.load_model = load_model
    cls._rtxopt_ss = True
