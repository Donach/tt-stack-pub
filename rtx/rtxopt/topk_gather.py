"""RTXOPT_TOPK_GATHER=1: gather only the per-rank top-KLOC of the MTP verify logits and rebuild the full-vocab logits
tensor from them (registered by rtxopt/sitecustomize.py on vllm.v1.worker.gpu.model_runner).

What it replaces (vLLM 0.32 V2 runner, GPUModelRunner.sample, eager: it runs after the FULL CUDA graph of the verify
forward, so nothing here is graph-captured). Stock: `model.compute_logits` = lm_head GEMM on each TP rank, then
LogitsProcessor._gather_logits, one NCCL all-gather of [rows, 62,080] bf16 per rank (~1.06-1.15 ms per B8 x 32k verify
step in bench/runs/pd-draft-tune-20261106/prof/b8-32k-r3/profsum.txt), then the stock rejection sampler.

The path, when every request of the verify batch is eligible:
  1. the same lm_head GEMM through the same LogitsProcessor (`skip_gather=True`, i.e. compute_logits_local: the
     shard's logits, bit-identical to what the stock path all-gathers);
  2. each rank: top-KLOC (values, global ids) of its shard (LogitsProcessor._topk = FlashInfer radix top-k, sorted);
  3. ONE all-gather of [rows, 2*KLOC] fp32 (values, ids; bf16 values and ids < 2^24 are exact in fp32), as
     LogitsProcessor.get_top_k_tokens does with its pair;
  4. a full-vocab [rows, V] tensor in the stock dtype: the union of the tp*KLOC candidates written at their ids with
     their exact values, every other column = FILL (below);
  5. the stock rejection sampler on it, unchanged: temperature, top-k/top-p (Triton _topk_topp_kernel), softmax,
     p/q acceptance, residual, Gumbel noise keyed by token id, bonus token.

FILL (RTXOPT_TOPK_GATHER_FILL): `floor` (default) = per row, a value strictly below the row's smallest candidate
(c_min - 2 - |c_min|/32, rounded to the logits dtype, still strictly below); `ninf` = -inf. Both are exact (below).
Why floor is the default: the stock Triton top-k kernel estimates an outlier pivot from the mean/std of the first
8192-column tile, excluding -inf. With `ninf`, that tile holds only the few candidates that happen to have low ids,
so the pivot can land above the k-th value; the kernel then falls back to a ternary search over the FULL row (up to
18 passes of 1 MB per row) instead of over its small outlier buffer. With `floor` the tile statistics look like a
real row (a bulk plus a few outliers) and every candidate is an outlier, so the search stays in the buffer.

Why it is exact. Let k be a row's top_k (1 <= k <= KLOC; greedy rows: k = 1, the argmax). Every vocab entry whose
value is >= v_k (the k-th largest value of the row) is a candidate: entries above v_k number < k <= KLOC, so on every
rank they are inside that rank's top-KLOC, and an entry equal to v_k is missed only if its rank's KLOC-th value equals
v_k (a tie straddling that rank's boundary; counted on the device as `boundary_ties`, see below). So the rebuilt row
and the stock row agree on every entry >= v_k, at the same column, with the same value, and every other rebuilt entry
is < v_k (FILL < c_min <= v_k). The stock top-k keeps exactly k entries (ties to the lower index, the kernel's
duplicate handling); that choice only reads entries >= v_k and their column order, so the kept set is the same; top-p
then runs over the kept set only. Temperature divides by T > 0, which keeps FILL strictly below (the gap is >= 2).
After top-k/top-p every non-kept column is -inf in both rows, so the processed rows are identical, and so are the
target probabilities, the rejection decisions, the residual and the Gumbel draws (keyed by token id). Greedy rows:
the rejection kernel only uses the argmax; the max is a candidate and FILL creates no new tie at the max. The draft
logits (q) are untouched.
Inexact cases, all at the level of the stock kernel's own float behaviour: (a) a value tie at v_k that straddles a
rank's KLOC boundary (counted: `boundary_ties`, conservative); (b) the stock Triton top-k/top-p is a pivot search: when
its search terminates on its 18-iteration cap instead of an exact bracket, or when the top-p mass lands within an
ulp of top_p, the dense row and the rebuilt row can resolve differently because the kernel sums the same kept values
in a different reduction order (different buffer positions). Neither changes the target distribution beyond fp32
rounding of the stock kernel itself.

Eligibility, per step on the host from request state (no device sync), counted by reason when not met:
every request of the batch has T == 0 or 1 <= top_k <= KLOC, and no logprobs, prompt_logprobs, structured output
(per request, or any grammar this step), penalties, logit_bias, allowed_token_ids, min_tokens stop suppression,
bad_words or min_p. A thinking_token_budget is allowed: its kernel writes 1e9 at the forced end-of-thinking id
(it never masks), so the forced id becomes the top entry in both rows and the remaining k-1 kept entries are still
>= v_k of the other ids, all candidates. Engine-wide incompatibilities refuse the boot (fail closed): no rejection
sampler / speculator, a custom sampler or rejection sampler, watermarking, synthetic/block/adaptive verification,
VLLM_COMPUTE_NANS_IN_LOGITS, sampling masks, trace replay, custom logits processors, batch-sharded sampling, PCP,
LoRA, logits_as_input, a padded or extended vocab shard, RTXOPT_SPARSE_VERIFY (both replace the same sample()).

Boot self-test (every TP rank together, inside load_model, fail closed): random hidden states through the stock
`compute_logits` (full all-gather) and through this path; the candidates must sit at the right columns with the
stock values, hold the stock top-KLOC, FILL must be strictly below, and the stock Triton apply_top_k_top_p (k=20,
p=0.95, T=1 and 0.7) must give identical processed rows; greedy argmax identical.
RTXOPT_TOPK_GATHER_SELFTEST=0 skips it (banner says selftest=skipped).

Banner, once per TP worker: `RTXOPT_TOPK_GATHER engaged (pid N) kloc=K fill=.. rank=.. tp=.. selftest=..`.
Every RTXOPT_TOPK_GATHER_LOG_EVERY (1000) verify steps TP rank 0 logs
`RTXOPT_TOPK_GATHER stats ... engaged=<n> fallback={reason: steps} ... boundary_ties=<rows>` (the engine's own
_warmup_* steps are counted apart as warmup_fallback).

Env: RTXOPT_TOPK_GATHER=1, RTXOPT_TOPK_GATHER_K (KLOC, default 32, 1..1024), RTXOPT_TOPK_GATHER_FILL (floor|ninf),
RTXOPT_TOPK_GATHER_LOG_EVERY (1000), RTXOPT_TOPK_GATHER_STATS (1: device boundary-tie counter on),
RTXOPT_TOPK_GATHER_SELFTEST (1).

The math above the vLLM glue is pure torch and runs on CPU in tests/test_topk_gather_ref.py.
"""
import os
import sys

FLAG = "RTXOPT_TOPK_GATHER"
NEG_INF = float("-inf")

# Per-request reasons, in check order. Code 0 = eligible; the last code marks a slot no add_request has filled.
REASONS = ("logprobs", "prompt_logprobs", "structured_output", "penalties", "logit_bias", "allowed_token_ids",
           "min_tokens", "bad_words", "min_p", "top_k")
PROC_REASON = {"LogitBiasState": "logit_bias", "PenaltiesState": "penalties", "BadWordsState": "bad_words"}
FILLS = ("floor", "ninf")


def env_int(name, default, env=None):
    env = os.environ if env is None else env
    v = env.get(name, "")
    return int(v) if v.strip() else default


def kloc_from_env(env=None):
    k = env_int("RTXOPT_TOPK_GATHER_K", 32, env)
    if not 1 <= k <= 1024:
        raise ValueError(f"RTXOPT_TOPK_GATHER_K={k}: must be in [1, 1024]")
    return k


def fill_from_env(env=None):
    env = os.environ if env is None else env
    f = (env.get("RTXOPT_TOPK_GATHER_FILL", "") or "floor").strip()
    if f not in FILLS:
        raise ValueError(f"RTXOPT_TOPK_GATHER_FILL={f!r}: expected one of {FILLS}")
    return f


# ----------------------------------------------------------------------------------------------------- eligibility

def request_reason(sp, kloc, proc_flags=()):
    """First reason why request `sp` (a SamplingParams) cannot take the top-k gather, or None.
    proc_flags: (reason, active) pairs from the sampler's own logits processors (what vLLM decided at add_request)."""
    if getattr(sp, "logprobs", None) is not None:
        return "logprobs"
    if getattr(sp, "prompt_logprobs", None) is not None:
        return "prompt_logprobs"
    if getattr(sp, "structured_outputs", None) is not None:
        return "structured_output"
    if (float(getattr(sp, "presence_penalty", 0.0) or 0.0) != 0.0
            or float(getattr(sp, "frequency_penalty", 0.0) or 0.0) != 0.0
            or float(getattr(sp, "repetition_penalty", 1.0) or 1.0) != 1.0):
        return "penalties"
    if getattr(sp, "logit_bias", None):
        return "logit_bias"
    if getattr(sp, "allowed_token_ids", None):
        return "allowed_token_ids"
    if int(getattr(sp, "min_tokens", 0) or 0) > 0 and getattr(sp, "all_stop_token_ids", None):
        return "min_tokens"
    if getattr(sp, "bad_words", None) or getattr(sp, "_bad_words_token_ids", None):
        return "bad_words"
    for name, active in proc_flags:
        if active:
            return name
    if float(getattr(sp, "min_p", 0.0) or 0.0) != 0.0:
        return "min_p"
    if float(sp.temperature) == 0.0:
        return None  # greedy: only the argmax matters, and it is always a candidate
    k = int(getattr(sp, "top_k", 0) or 0)
    if not 1 <= k <= kloc:
        return "top_k"
    return None


# ------------------------------------------------------------------------------------------------------- the math

def local_payload(local_logits, vocab_start, kloc, topk=None):
    """One rank's all-gather payload [rows, 2*kloc] fp32: its top-kloc values (descending) then their global ids.
    local_logits [rows, m] in the logits dtype; topk(x, k) -> (values, indices) sorted descending (default
    torch.topk)."""
    import torch
    if topk is None:
        v, i = torch.topk(local_logits, kloc, dim=-1)
    else:
        v, i = topk(local_logits, kloc)
    return torch.cat([v.float(), (i.to(torch.int64) + vocab_start).float()], dim=-1)


def merge_payload(gathered, tp, kloc):
    """gathered [rows, tp*2*kloc] (all_gather along the last dim, rank-major) -> vals [rows, tp*kloc] fp32 and
    ids [rows, tp*kloc] int64: the union of every rank's candidates (disjoint id sets)."""
    import torch
    rows = gathered.shape[0]
    g = gathered.view(rows, tp, 2, kloc)
    return g[:, :, 0].reshape(rows, tp * kloc), g[:, :, 1].reshape(rows, tp * kloc).to(torch.int64)


def fill_values(vals, dtype, mode):
    """Per-row FILL [rows] in `dtype`: -inf (ninf), or strictly below the row's smallest finite candidate (floor),
    also after rounding to `dtype` and after division by any temperature T > 0 (the gap is >= 2)."""
    import torch
    rows = vals.shape[0]
    if mode == "ninf":
        return torch.full((rows,), NEG_INF, dtype=dtype, device=vals.device)
    fin = torch.isfinite(vals)
    cmin = torch.where(fin, vals, torch.full_like(vals, float("inf"))).amin(dim=-1)
    f = cmin - 2.0 - cmin.abs() / 32.0
    f = torch.where(torch.isfinite(f), f, torch.full_like(f, NEG_INF)).to(dtype)
    # bf16/fp16 rounding is at most |f|/256 (bf16) away; the gap is >= 2 + |cmin|/32, so f < cmin still holds.
    return f


def rebuild(vals, ids, vocab, dtype, mode="floor"):
    """[rows, vocab] logits in `dtype`: the candidates at their ids, FILL elsewhere."""
    rows = vals.shape[0]
    fill = fill_values(vals, dtype, mode)
    out = fill[:, None].expand(rows, vocab).contiguous()
    out.scatter_(1, ids, vals.to(dtype))
    return out


def boundary_ties(vals, tp, kloc, top_k_rows, temp_rows):
    """Rows where a tie at the row's k-th value may straddle some rank's KLOC boundary (k = top_k, or 1 for greedy
    rows): some rank's KLOC-th (smallest) candidate equals the row's k-th largest candidate. Only such rows can
    differ from the stock path. Conservative (equality of the rank's last candidate is necessary, not sufficient)."""
    import torch
    rows = vals.shape[0]
    k = torch.where(temp_rows > 0, top_k_rows.to(torch.int64).clamp(1, kloc), torch.ones_like(top_k_rows,
                                                                                             dtype=torch.int64))
    srt = torch.sort(vals, dim=-1, descending=True).values
    vk = srt.gather(-1, (k - 1)[:, None]).squeeze(-1)
    last = vals.view(rows, tp, kloc)[:, :, kloc - 1]
    return ((last == vk[:, None]) & torch.isfinite(last)).any(dim=-1).sum()


# ------------------------------------------------------------------------------------------------- vLLM glue

def resolve_lm(model):
    """The module that owns `logits_processor` and `lm_head` (Qwen3_5ForConditionalGeneration -> language_model)."""
    seen = []
    cands = [model, getattr(model, "language_model", None)]
    get_lm = getattr(model, "get_language_model", None)
    if callable(get_lm):
        try:
            cands.append(get_lm())
        except Exception:  # noqa: BLE001 - optional accessor
            pass
    for m in cands:
        if m is None or any(m is s for s in seen):
            continue
        seen.append(m)
        if getattr(m, "logits_processor", None) is not None and getattr(m, "lm_head", None) is not None:
            return m
    raise ValueError(f"{FLAG}: {type(model).__name__} has no logits_processor/lm_head")


class TopkGather:
    def __init__(self, runner, kloc, fill, tp_rank=0, tp=1, all_gather=None, topk=None, log=None, stats=None,
                 log_every=None):
        import numpy as np
        import torch
        self.runner = runner
        self.kloc = kloc
        self.fill = fill
        self.tp_rank = tp_rank
        self.tp = tp
        self.all_gather = all_gather
        self.topk = topk
        self.log = log or (lambda s: print(s, file=sys.stderr, flush=True))
        self.stats_on = env_int("RTXOPT_TOPK_GATHER_STATS", 1) == 1 if stats is None else stats
        self.log_every = log_every or env_int("RTXOPT_TOPK_GATHER_LOG_EVERY", 1000)
        self.lm = resolve_lm(runner.model)
        self.rs = getattr(runner, "rejection_sampler", None)
        self.sampler = self.rs.sampler if self.rs is not None else None
        self.reason_names = ("ok",) + REASONS + tuple(f"proc:{n}" for n in PROC_REASON.values()) + ("unregistered",)
        self._code = {n: i for i, n in enumerate(self.reason_names)}
        self.req_code = np.full(int(runner.max_num_reqs), self._code["unregistered"], dtype=np.int16)
        self.proc_flags = {}
        self.verify_steps = 0
        self.engaged_steps = 0
        self.fallback = {}
        self.warmup_fallback = 0
        self.first_logged = False
        self.sparse = None  # RTXOPT_SAMPLE_SPARSE (rtxopt/sample_sparse.py) attaches its sampler here after load_model
        dev = getattr(runner, "device", "cpu")
        self.dev_ties = torch.zeros((), dtype=torch.int64, device=dev)
        pin = str(dev).startswith("cuda")
        self.host_ties = torch.zeros((), dtype=torch.int64, pin_memory=pin)
        self.copy_evt = None
        lp, head = self.lm.logits_processor, self.lm.lm_head
        self.vocab = int(lp.org_vocab_size)
        si = head.shard_indices
        self.vocab_start = int(si.org_vocab_start_index)

    # -- boot ------------------------------------------------------------------------------------------------
    def check_config(self, sampler_cls=None, rejection_sampler_cls=None):
        r = self.runner
        bad = []
        if self.rs is None:
            bad.append("no rejection sampler (needs --speculative-config)")
        if getattr(r, "speculator", None) is None:
            bad.append("no speculator")
        if rejection_sampler_cls is not None and type(self.rs) is not rejection_sampler_cls:
            bad.append(f"custom rejection sampler {type(self.rs).__name__}")
        if sampler_cls is not None and type(self.sampler) is not sampler_cls:
            bad.append(f"custom sampler {type(self.sampler).__name__} (watermarking?)")
        if self.rs is not None:
            if getattr(self.rs, "watermark_key", None) is not None:
                bad.append("watermarking")
            if getattr(self.rs, "synthetic_conditional_rates", None) is not None:
                bad.append("synthetic rejection")
            if getattr(self.rs, "use_block_verification", False):
                bad.append("block verification")
            if getattr(self.rs, "enable_adaptive_verification", False):
                bad.append("adaptive verification")
        if self.sampler is not None:
            if getattr(self.sampler, "compute_nans", False):
                bad.append("VLLM_COMPUTE_NANS_IN_LOGITS")
            if getattr(self.sampler, "return_sampling_mask", False):
                bad.append("return_sampling_mask")
            if getattr(self.sampler, "trace_replay_state", None) is not None:
                bad.append("trace replay")
            procs = list(getattr(self.sampler, "logits_processors", []))
            custom = [type(p).__name__ for p in procs if type(p).__name__ not in PROC_REASON]
            if custom:
                bad.append(f"custom logits processors {custom}")
        if getattr(r, "batch_sharder", None) is not None:
            bad.append("batch-sharded sampling")
        if getattr(r, "pcp_manager", None) is not None:
            bad.append("prefill context parallel")
        if getattr(r, "lora_config", None):
            bad.append("LoRA")
        lp, head = self.lm.logits_processor, self.lm.lm_head
        if getattr(lp, "logits_as_input", False):
            bad.append("logits_as_input")
        si = head.shard_indices
        per = int(getattr(head, "num_embeddings_per_partition", 0))
        if int(si.num_org_vocab_padding) != 0 or int(si.num_added_elements) != 0:
            bad.append(f"padded/extended vocab shard (padding {si.num_org_vocab_padding}, added "
                       f"{si.num_added_elements})")
        if int(si.org_vocab_start_index) != self.tp_rank * per or per * self.tp != self.vocab:
            bad.append(f"shard layout start={si.org_vocab_start_index} per={per} tp={self.tp} vocab={self.vocab}")
        if self.kloc > per:
            bad.append(f"KLOC {self.kloc} > the lm_head shard ({per})")
        if self.vocab >= 2 ** 24:
            bad.append(f"vocab {self.vocab} >= 2^24 (ids are sent as fp32)")
        if self.tp > 1 and self.all_gather is None:
            bad.append("no tensor-parallel all_gather")
        if bad:
            raise ValueError(f"{FLAG}=1 refuses this engine config: {'; '.join(bad)}")

    def hook_sampler(self):
        """Record per request what the sampler's own processors decided at add_request, then classify it."""
        import numpy as np
        s = self.sampler
        for p in list(s.logits_processors):
            name = PROC_REASON.get(type(p).__name__)
            if name is None:
                continue
            flags = self.proc_flags.setdefault(f"proc:{name}", np.zeros(len(self.req_code), dtype=bool))
            orig = p.add_request

            def add_request(req_idx, sampling_params, _orig=orig, _flags=flags):
                active = _orig(req_idx, sampling_params)
                _flags[req_idx] = bool(active)
                return active

            p.add_request = add_request
        orig_add = s.add_request

        def sampler_add_request(req_idx, sampling_params, _orig=orig_add):
            _orig(req_idx, sampling_params)
            self.on_add_request(req_idx, sampling_params)

        s.add_request = sampler_add_request

    def on_add_request(self, req_idx, sp):
        flags = tuple((n, bool(f[req_idx])) for n, f in self.proc_flags.items())
        reason = request_reason(sp, self.kloc, flags)
        self.req_code[req_idx] = 0 if reason is None else self._code[reason]

    # -- per step ----------------------------------------------------------------------------------------------
    def batch_reason(self, input_batch, grammar_output):
        if grammar_output is not None:
            return "structured_output"
        codes = self.req_code[input_batch.idx_mapping_np]
        nz = codes[codes > 0]
        if nz.size:
            return self.reason_names[int(nz[0])]
        return None

    def candidates(self, hidden):
        """(vals [rows, tp*KLOC] fp32, ids [rows, tp*KLOC] int64, logits dtype) for sample hidden states [rows, H]
        (a collective on TP > 1)."""
        lp, head = self.lm.logits_processor, self.lm.lm_head
        local = lp(head, hidden, skip_gather=True)          # = compute_logits_local: the shard stock all-gathers
        pay = local_payload(local, self.vocab_start, self.kloc, self.topk)
        gathered = pay if self.tp == 1 else self.all_gather(pay, dim=-1)
        vals, ids = merge_payload(gathered, self.tp, self.kloc)
        return vals, ids, local.dtype

    def logits(self, hidden):
        """The rebuilt full-vocab logits [rows, V] for sample hidden states [rows, H] (a collective on TP > 1)."""
        vals, ids, dtype = self.candidates(hidden)
        out = rebuild(vals, ids, self.vocab, dtype, self.fill)
        return out, vals

    def run(self, hidden_states, input_batch):
        """The stock non-sharded verify branch of GPUModelRunner.sample with the rebuilt logits."""
        r = self.runner
        if self.sparse is not None:  # RTXOPT_SAMPLE_SPARSE: sample on the candidates, no rebuilt rows
            vals, ids, _ = self.candidates(hidden_states[input_batch.logits_indices])
            out = self.sparse.run(vals, ids, input_batch)
        else:
            logits, vals = self.logits(hidden_states[input_batch.logits_indices])
            out = self.rs(logits, input_batch, r.speculator.draft_logits, None)
        rows = vals.shape[0]
        if self.stats_on:
            ss = self.sampler.sampling_states
            e = input_batch.expanded_idx_mapping[:rows].to(vals.device).long()
            self.dev_ties += boundary_ties(vals, self.tp, self.kloc, ss.top_k.gpu[e], ss.temperature.gpu[e])
        self.verify_steps += 1
        self.engaged_steps += 1
        if not self.first_logged and self.tp_rank == 0:
            self.first_logged = True
            self.log(f"{FLAG} first engaged verify step (pid {os.getpid()}) reqs={input_batch.num_reqs} "
                     f"rows={rows} kloc={self.kloc} fill={self.fill} sample_sparse={int(self.sparse is not None)}")
        self.maybe_log()
        return out

    def count_fallback(self, reason, warmup=False):
        self.verify_steps += 1
        if warmup:
            self.warmup_fallback += 1
        else:
            self.fallback[reason] = self.fallback.get(reason, 0) + 1
        self.maybe_log()

    def maybe_log(self):
        if self.verify_steps % self.log_every or self.tp_rank != 0:
            return
        prev = "pending"
        if self.copy_evt is None or self.copy_evt.query():
            prev = f"boundary_ties={int(self.host_ties)}"
        if self.stats_on:
            self.host_ties.copy_(self.dev_ties, non_blocking=True)
            try:
                import torch
                if self.dev_ties.is_cuda:
                    self.copy_evt = torch.cuda.Event()
                    self.copy_evt.record()
            except Exception:  # noqa: BLE001 - stats only
                self.copy_evt = None
        fb = ", ".join(f"{k}: {v}" for k, v in sorted(self.fallback.items()))
        self.log(f"{FLAG} stats (pid {os.getpid()}) verify_steps={self.verify_steps} engaged={self.engaged_steps} "
                 f"fallback={{{fb}}} fallback_total={sum(self.fallback.values())} "
                 f"warmup_fallback={self.warmup_fallback} "
                 f"sample_sparse={self.sparse.steps if self.sparse is not None else 'off'} "
                 f"[device counter as of the previous stats line: {prev}]")

    # -- boot self-test -----------------------------------------------------------------------------------------
    def self_test(self, rows=8, apply_top_k_top_p=None):
        """Every TP rank together (two collectives). Random hidden states through the stock compute_logits and through
        this path; raises on any disagreement. Returns a short summary string for the banner."""
        import torch
        head = self.lm.lm_head
        dev = head.weight.device
        hdim = int(head.weight.shape[-1])
        dtype = getattr(self.runner, "dtype", None) or head.weight.dtype
        g = torch.Generator().manual_seed(20261108)
        h = torch.randn(rows, hdim, generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
        with torch.no_grad():
            stock = self.lm.logits_processor(head, h)
            mine, vals = self.logits(h)
        if stock.shape != mine.shape or stock.dtype != mine.dtype:
            raise RuntimeError(f"{FLAG} self-test: shape/dtype {tuple(mine.shape)} {mine.dtype} vs stock "
                               f"{tuple(stock.shape)} {stock.dtype}")
        ncand = self.tp * self.kloc
        cmin = vals.amin(dim=-1)                           # the row's smallest gathered candidate value
        is_cand = mine.float() >= cmin[:, None]            # FILL is below it, so these are exactly the candidates
        if int(is_cand.sum()) != rows * ncand:
            raise RuntimeError(f"{FLAG} self-test: {int(is_cand.sum())} candidate columns, want {rows * ncand}")
        if not torch.equal(mine[is_cand], stock[is_cand]):
            raise RuntimeError(f"{FLAG} self-test: candidate values differ from the stock all-gathered logits")
        top = torch.topk(stock.float(), self.kloc, dim=-1)
        if not bool((top.values >= cmin[:, None]).all()):
            raise RuntimeError(f"{FLAG} self-test: the stock top-{self.kloc} is not inside the candidates")
        rest_max = torch.where(is_cand, torch.full_like(mine, NEG_INF), mine).float().amax(dim=-1)
        if not bool((rest_max < cmin).all()):
            raise RuntimeError(f"{FLAG} self-test: FILL is not strictly below the smallest candidate")
        if not torch.equal(stock.float().argmax(dim=-1), mine.float().argmax(dim=-1)):
            raise RuntimeError(f"{FLAG} self-test: greedy argmax differs")
        if apply_top_k_top_p is None:
            from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
        kk = torch.full((rows,), min(20, self.kloc), dtype=torch.int32, device=dev)
        pp = torch.full((rows,), 0.95, dtype=torch.float32, device=dev)
        kept = []
        for t in (1.0, 0.7):
            a = apply_top_k_top_p((stock.float() / t).contiguous(), kk, pp)
            b = apply_top_k_top_p((mine.float() / t).contiguous(), kk, pp)
            if not torch.equal(a, b):
                nd = int((a != b).any(dim=-1).sum())
                raise RuntimeError(f"{FLAG} self-test: processed rows differ after top-k/top-p at T={t} ({nd} rows)")
            kept.append(int(torch.isfinite(a).sum()))
        del stock, mine, is_cand
        return f"ok rows={rows} kept={kept}"


def is_warmup_batch(input_batch):
    """vLLM's kernel warm-up (worker/gpu/warmup.py) names its requests _warmup_<i>_."""
    return any(str(r).startswith("_warmup_") for r in (getattr(input_batch, "req_ids", None) or ()))


def patch_model_runner(mod):
    """Patch vllm.v1.worker.gpu.model_runner.GPUModelRunner (stock or the overlay-sl build): load_model builds the
    gatherer (fail closed, self-test), sample() takes the top-k gather on eligible verify steps."""
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_tg", False):
        return
    if os.environ.get("RTXOPT_SPARSE_VERIFY") == "1":
        raise RuntimeError(f"{FLAG}=1 and RTXOPT_SPARSE_VERIFY=1 both replace GPUModelRunner.sample; pick one")
    kloc = kloc_from_env()
    fill = fill_from_env()
    orig_load, orig_sample = cls.load_model, cls.sample

    def load_model(self, *a, **kw):
        out = orig_load(self, *a, **kw)
        import torch
        from vllm.distributed import (get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
                                      tensor_model_parallel_all_gather)
        from vllm.model_executor.layers.logits_processor import _topk
        from vllm.v1.worker.gpu.sample.sampler import Sampler
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
        rank, tp = get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()
        tg = TopkGather(self, kloc, fill, tp_rank=rank, tp=tp, all_gather=tensor_model_parallel_all_gather,
                        topk=_topk)
        tg.check_config(sampler_cls=Sampler, rejection_sampler_cls=RejectionSampler)
        tg.hook_sampler()
        st = "skipped"
        if env_int("RTXOPT_TOPK_GATHER_SELFTEST", 1) == 1:
            st = tg.self_test()
            torch.cuda.synchronize()
            try:  # drop the self-test's Triton top-k buffer; the stock path re-creates it lazily at its own size
                from vllm.v1.sample.ops.topk_topp_triton import reset_buffer_cache
                reset_buffer_cache()
            except Exception:  # noqa: BLE001 - memory hygiene only
                pass
            torch.cuda.empty_cache()
        self._rtxopt_topk_gather = tg
        print(f"{FLAG} engaged (pid {os.getpid()}) kloc={kloc} fill={fill} rank={rank} tp={tp} "
              f"vocab={tg.vocab} lm={type(tg.lm).__name__} selftest={st} log_every={tg.log_every} "
              f"stats={int(tg.stats_on)}", file=sys.stderr, flush=True)
        return out

    def sample(self, hidden_states, input_batch, grammar_output):
        tg = getattr(self, "_rtxopt_topk_gather", None)
        if (tg is None or input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0
                or self.rejection_sampler is None or self.batch_sharder is not None):
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        reason = tg.batch_reason(input_batch, grammar_output)
        if reason is not None:
            tg.count_fallback(reason, warmup=is_warmup_batch(input_batch))
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        out = tg.run(hidden_states, input_batch)
        return out, out.num_sampled, out.num_rejected

    cls.load_model = load_model
    cls.sample = sample
    cls._rtxopt_tg = True
