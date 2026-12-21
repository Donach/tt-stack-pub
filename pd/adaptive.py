"""Adaptive P/D routing: where a request DECODES, decided late (PD-SPLIT-DESIGN §8.17). Estimates only, never a
measurement. Shared by the live router (router.py, --adaptive) and the simulator (handoff/pdsim.py) so both run one rule.

Owner spec (2026-11-06): every prefill runs on TT; when TT finishes prefilling, the router picks where the request
decodes. The default is the RTX. When the RTX is too busy and no prefill is queued on TT, TT decodes the request itself.
The router predicts TTFT and TTLT (time to last token) per route and picks the best.

Routes (the decode target):
  "rtx"         C5 path: TT exported the KV; the RTX imports it and decodes. Default.
  "tt-resubmit" late binding, option (a): TT already prefilled ids[:n_export] for the export. The router sends the
                whole request to TT, which hits its own prefix tiers up to floor(n_export / 2048) * 2048 and re-prefills
                the rest. Then it decodes in place. The export it already made is dropped (the broker times it out).
  "tt-direct"   decided at arrival: TT prefills AND decodes the request, with no export, wire or re-prefill. Taken only
                under the same conditions as tt-resubmit, holding at arrival. It is the "skip the P/D split" route
                when its outcome is already clear.

The rule, choose():
  * TT decodes only when (0) the RTX is busy (running + waiting >= rtx_busy_seqs, or the request would wait for an RTX
    slot or KV) -- the RTX stays the default otherwise, whatever the TTLT estimates say, (1) TT has no other prefill queued or running (owner rule: TT prefill keeps priority),
    (2) TT runs fewer than tt_decode_cap decodes (a TT decode batch stalls on every TT prefill; the cap bounds the
    added TTFT of later arrivals and keeps TT TG/user up), and (3) its predicted TTLT beats the RTX's by the margin:
    tt < margin_in * rtx, or tt < margin_stay * rtx for a session whose previous turn decoded on TT (hysteresis:
    TT's prefix tiers hold that session; its next short turn would otherwise flap back).
  * Otherwise "rtx" (arrival: "export", i.e. the existing C5 decision applies unchanged).

Predictions (predict()), all in seconds from now:
  RTX: ttft = pending + slot_wait + import_s + step_s, where pending is the remaining export/wire time (0 at the
       prefill-done stage). slot_wait is when the RTX can admit the request: a free sequence slot
       (running + waiting < max_seqs) and enough free KV for n + out tokens. Otherwise it is the time until enough
       in-flight RTX requests finish (each one's remaining tokens / its TG per user). ttlt = ttft + out / TG_rtx(B, ctx),
       with B = the RTX batch after admission.
  TT:  ttft = overhead + uncached / tt_pp + step_s, where uncached = n - tt_hit.
       ttlt = ttft + out / (TG_tt(B, ctx) * (1 - tt_prefill_util)), with B = TT decodes + 1. tt_prefill_util is the
       recent fraction of TT time spent prefilling (EWMA, from the router's own TT prefill records): decode on TT
       stalls on every prefill.
  TG(B, ctx): measured tables, linear in B, log-linear in ctx between the 4k and 32k cells, clamped outside them.

Opt-in refinements (default off; PD-SPLIT-DESIGN §8.17.1):
  stall_guard   A TT prefill stalls every TT decoder for its whole duration (adw2 probe 2026-11-07: a 32k prefill
                gaps 1, 2 and 4 decoders by 4.5-4.9 s). The (1 - tt_prefill_util) term above already charges the
                EXPECTED stall: decoding D_free = out / TG seconds while prefill seconds arrive at rate u takes
                D_free / (1 - u), i.e. D_free * u / (1 - u) of stall. The mean hides the tail, so the guard bounds it:
                n_pf = (TT prefills per second, recent) * D_free / (1 - u) prefills land during the decode; the
                median of the largest one is the recent prefill-duration quantile 1 - ln2 / n_pf (0 when
                n_pf <= ln2). TT decodes only if that median max stall, and the request's own prefill when it would
                stall decoders already on TT, are <= stall_max_s.
  prefix_aware  TT's ttft uses the probe-calibrated prefill cost: a prefix hit costs tt_hit_fixed_s + hit /
                tt_restore_tok_s + the uncached tail, a cold prompt tt_cold_fixed_s + the whole prompt, where the
                compute of tokens [h, n) is (n - h) / tt_pp_lin_tok_s + tt_pp_quad * (n^2 - h^2) (attention grows
                with depth). The live router feeds tt_held from a TT prefix tracker over every prompt it sent to TT
                (any session), not only the session's last one. A request whose prefix TT holds (>= prefix_min_frac
                of the prompt) is treated like a sticky session: TT keeps it at margin_stay (TT re-prefill is cheap).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

TT_BLOCK = 2048

# Measured TG tok/s/user (T=1.0, top_p 0.95, top_k 20), per batch: (4k, 32k).
# RTX: deployed decode.env.pdq8-fipcie1-gmu845-dva, pd-draft-tune ABBA 2026-11-06 (bench/runs/pd-draft-tune-20261106).
# TT:  production arm s12-prefix-host-vsplit-sf L1234 (docs/STATUS.md, latest TT cells per B; B2 interpolated).
RTX_TG = {1: (166.6, 146.0), 2: (150.0, 127.3), 4: (136.8, 104.0), 8: (92.0, 65.1)}
TT_TG = {1: (68.1, 63.7), 2: (71.6, 63.4), 4: (75.1, 63.0), 8: (60.8, 53.4)}


def merge_tg(base: dict, spec: str) -> dict:
    """base updated with "B:tg4k/tg32k,..." (router --adaptive-rtx-tg, e.g. "12:80/56,16:62/45"); "" keeps base.
    No quotes or spaces, so it survives the word-split ROUTER_ARGS of router.env."""
    out = dict(base)
    for item in filter(None, (spec or "").split(",")):
        try:
            b, v = item.split(":")
            t4, t32 = (float(x) for x in v.split("/"))
            b = int(b)
        except ValueError:
            raise ValueError(f"--adaptive-rtx-tg: bad entry {item!r} (want B:tg4k/tg32k)") from None
        if b < 1 or t4 <= 0 or t32 <= 0:
            raise ValueError(f"--adaptive-rtx-tg: bad entry {item!r}")
        out[b] = (t4, t32)
    return out


def tg(table: dict, b: int, ctx: int) -> float:
    """TG tok/s/user at batch b (clamped to the table's range) and context ctx (log-linear, 4k..32k, clamped)."""
    ks = sorted(table)
    b = min(max(b, ks[0]), ks[-1])
    lo = max(k for k in ks if k <= b)
    hi = min(k for k in ks if k >= b)
    f = 0.0 if hi == lo else (b - lo) / (hi - lo)
    t4 = table[lo][0] + f * (table[hi][0] - table[lo][0])
    t32 = table[lo][1] + f * (table[hi][1] - table[lo][1])
    c = min(max(ctx, 4096), 32768)
    g = (math.log(c) - math.log(4096)) / (math.log(32768) - math.log(4096))
    return t4 + g * (t32 - t4)


@dataclass
class AdaptiveParams:
    rtx_max_seqs: int = 8  # --max-num-seqs of the deployed RTX arm
    tt_decode_cap: int = 4  # TT decodes the router allows at once (TT TG/user peaks at B4)
    margin_in: float = 0.9  # TT must predict <= 90% of the RTX TTLT (pdsim 2026-11-06: 0.9 > 0.8 > 0.7, which never fires)
    margin_stay: float = 1.1  # ... or <= 110% for a session whose previous turn decoded on TT
    # Owner rule: the RTX is the default; TT decodes only when the RTX is "already too busy": its running + waiting
    # sequences reach rtx_busy_seqs, or the request would wait for an RTX slot / KV. 0 = rtx_max_seqs.
    rtx_busy_seqs: int = 0
    tt_pp_tok_s: float = 5_500.0  # TT re-prefill rate for a short uncached span (STATUS: 5.3-5.9k at 4k)
    tt_overhead_s: float = 0.15  # HTTP + scheduling + the prefix-tier restore on TT (to measure: §8.17)
    tt_step_s: float = 0.016  # one TT decode step (B1 TG ~64-68 tok/s with MTP)
    rtx_import_s: float = 0.35  # connector import at the RTX's first step (C5 handoffs, §8.15 order of magnitude)
    rtx_step_s: float = 0.03
    default_out_tokens: int = 600  # expected output when the router has no estimate yet
    # ---- stall guard (opt-in, §8.17.1) ----
    stall_guard: bool = False
    stall_max_s: float = 4.0  # bound on the median largest TT-prefill stall a TT-decoded request would see
    stall_util_max: float = 1.0  # bound on the expected stall share of the decode (= TT prefill duty u); 1.0 = off
    # ---- prefix-aware TT cost (opt-in, §8.17.1); calibrated on adaptive_probe adw2 2026-11-07 (TTFT incl. one step):
    # cold 8k 1.10 s, 32k 4.50 s; re-prefill of a 2048-token tail over a 6144 / 30720 hit 0.58 / 0.79 s
    prefix_aware: bool = False
    tt_cold_fixed_s: float = 0.05
    tt_hit_fixed_s: float = 0.265  # prefix-tier restore setup on a hit
    tt_restore_tok_s: float = 135_000.0  # held tokens restored per second
    tt_pp_lin_tok_s: float = 8_000.0
    tt_pp_quad: float = 3.27e-10  # s per token^2 (attention over the depth)
    prefix_min_frac: float = 0.5  # TT holds at least this share of the prompt -> margin_stay (prefer TT)
    tt_prefix_capacity: int = 1_000_000  # tokens the router's TT prefix tracker assumes resident (TT device pool 1M)
    # ---- KV overflow (opt-in; incident 2026-11-16) ----
    # kv_committed: the RTX's free KV is also bounded by pool - sum(ctx + remaining) of every request the router has on
    # the RTX (running AND waiting). vLLM's usage only counts admitted requests, so with 100-213k prompts queued on
    # "capacity" the RTX looked 50% free while it was oversubscribed 1.6x.
    kv_committed: bool = False
    # kv_overflow_tt: a request that does not fit the RTX's free KV now (rtx_free_kv < n + out) decodes on TT (under
    # tt_decode_cap) even with a TT prefill queued and whatever the TTLT margin. Its handoff would otherwise sit in the
    # broker until evicted (evict-min-age 60 s) and the RTX re-prefill the whole prompt locally at ~0.9k tok/s,
    # stalling every RTX decode for minutes (2026-11-16 18:03-18:26 and 21:11-21:30 CET: RTX TG 3-8 tok/s total).
    # Fit-now, not slot_wait: rtx_slot_wait assumes the table TG and predicted 8 s with the RTX 345k tokens over.
    kv_overflow_tt: bool = False
    # ---- RTX admission wait model (opt-in; incident 2026-11-16) ----
    # "table" (default): rtx_slot_wait as before. "queue": an event simulation of the RTX's FCFS queue -- the router's
    # requests on the RTX with no first token yet are QUEUED (they hold no KV and finish nothing until admitted, and are
    # admitted ahead of this request, each needing its ctx + out of KV), the decoding ones finish at their remaining
    # tokens / TG and free their KV, and TG is the observed per-user TG of the RTX's streams (Live.rtx_tg_obs) when the
    # router has one, else the table. "table" treated queued 150k-token requests as decoding (finishing in seconds and
    # freeing their KV) and predicted 8 s with the RTX oversubscribed by 345k tokens.
    slot_wait_model: str = "table"
    slot_wait_cap_s: float = 3600.0  # the queue model's answer when the request can never be admitted
    # overflow_policy (with kv_overflow_tt): "tt" (default) sends a request that does not fit the RTX's free KV to TT
    # decode whenever TT has a decode slot. "cost": only when TT's TG/user (observed, else the table derated by TT's
    # prefill duty) is at least tt_tg_floor AND its TTLT beats the RTX's predicted TTLT after waiting for KV
    # (overflow_choice); otherwise the request stays on the RTX route, and with the router's admission hold waits in
    # the router until it fits. 2026-11-16 20:30-20:45 UTC: the 20 kv-overflow requests decoded on TT at TG/user p50
    # 22.4 / p10 15.4 (TT decode stalls behind 100-220k prefills) vs p50 100.5 on the RTX.
    overflow_policy: str = "tt"
    tt_tg_floor: float = 30.0  # tok/s/user, overflow_policy "cost" and tt_last_resort only (owner 2026-11-16); 0 = none
    # ---- TT decode as a last resort (opt-in; owner policy 2026-11-16) ----
    # "TT should decode only in case RTX is fully busy with long queue": every TT decode route (tt-direct, tt-resubmit,
    # kv-overflow; the router's tt-rescue follows the same rule) is taken only when the RTX cannot admit the request now
    # (no free KV with committed accounting, or no sequence slot: slot wait > 0) AND its queue is long (predicted slot wait
    # >= rtx_queue_wait_min_s, or rtx_queue_min > 0 and RTX waiting + router-held >= rtx_queue_min) AND TT will do better
    # (overflow_choice: a decode slot, TG >= tt_tg_floor, TTLT below the RTX's). Otherwise the RTX route, and the
    # router's admission hold keeps the request until the RTX can admit it. This replaces every other rule of choose().
    tt_last_resort: bool = False
    rtx_queue_wait_min_s: float = 60.0
    rtx_queue_min: int = 0
    rtx_stall_s: float = 0.0  # sustained low engine generation before allowing TT overflow (0 = off)
    rtx_stall_tok_s: float = 20.0  # aggregate engine generation, not a per-user threshold
    rtx_tg: dict = field(default_factory=lambda: dict(RTX_TG))
    tt_tg: dict = field(default_factory=lambda: dict(TT_TG))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Req:
    n: int  # prompt tokens
    out: int  # expected output tokens
    n_export: int = 0  # tokens TT prefilled for the export (0: none, e.g. at arrival)
    tt_held: int = 0  # prefix TT's tiers hold for this prompt (tt-direct); resubmit uses n_export instead
    pending_s: float = 0.0  # time until the export would be importable (arrival stage: TT prefill + wire)


@dataclass
class Live:
    rtx_running: int = 0
    rtx_waiting: int = 0
    rtx_kv_free: int | None = None  # free KV tokens on the RTX (pool * (1 - usage)); None = unknown, assume room
    rtx_kv_pool: int | None = None  # RTX KV pool, tokens (kv_committed); None = unknown
    rtx_inflight: list = field(default_factory=list)  # [(ctx, remaining_out_tokens)] of requests decoding on the RTX
    tt_decoding: int = 0  # requests the router has decoding on TT
    tt_prefill_busy: int = 0  # other TT prefills queued or running (exports, tt-direct/resubmit prefills)
    tt_prefill_util: float = 0.0  # recent fraction of TT time spent prefilling (0..1)
    tt_prefill_rate: float = 0.0  # recent TT prefills per second (stall guard)
    tt_prefill_durs: list = field(default_factory=list)  # recent TT prefill durations, s (stall guard)
    # False while the router's TT circuit breaker is not closed or its TT /metrics are stale (--tt-breaker): no TT
    # prediction is trusted and every stage keeps the RTX route
    tt_available: bool = True
    # slot_wait_model "queue" only (left at their defaults otherwise): the router's RTX requests with no first token yet,
    # oldest first, as the same (ctx, remaining) tuples as in rtx_inflight; the observed RTX TG tok/s/user (None: none)
    rtx_queue: list = field(default_factory=list)
    rtx_tg_obs: float | None = None
    tt_tg_obs: float | None = None  # overflow_policy "cost": observed TG tok/s/user of TT-decoded streams
    router_held: int = 0  # requests in the router's admission hold (tt_last_resort's queue length)
    rtx_stalled_s: float = 0.0
    rtx_stall_gen_tok_s: float | None = None


LIVE_V2 = {"rtx_queue": [], "rtx_tg_obs": None, "tt_tg_obs": None, "router_held": 0,
           "rtx_stalled_s": 0.0, "rtx_stall_gen_tok_s": None}


def live_record(live: "Live") -> dict:
    """asdict(live) for the PD_ROUTER record, without the slot_wait_model "queue" fields while they are at their
    defaults (records stay byte-identical with the model off)."""
    d = asdict(live)
    for k, v in LIVE_V2.items():
        if d.get(k) == v:
            d.pop(k, None)
    return d


def rtx_free_kv(live: Live, p: AdaptiveParams) -> int | None:
    """Free RTX KV tokens: vLLM's pool * (1 - usage), and with kv_committed also pool - what the router's in-flight
    RTX requests (running and waiting) will hold at their end."""
    free_kv = live.rtx_kv_free
    if p.kv_committed and live.rtx_kv_pool is not None:
        left = live.rtx_kv_pool - sum(ctx + rem for ctx, rem in live.rtx_inflight)
        free_kv = left if free_kv is None else min(free_kv, left)
    return free_kv


def rtx_slot_wait_queue(req: Req, live: Live, p: AdaptiveParams) -> float:
    """slot_wait_model "queue": seconds until the RTX admits req, by simulating its FCFS queue (see AdaptiveParams)."""
    need = req.n + req.out
    queued = list(live.rtx_queue)
    running = list(live.rtx_inflight)
    for q in queued:  # rtx_inflight holds every router request on the RTX; the queued ones are not decoding yet
        if q in running:
            running.remove(q)
    free = live.rtx_kv_free
    if live.rtx_kv_pool is not None:
        left = live.rtx_kv_pool - sum(c + r for c, r in running)
        free = left if free is None else min(free, left)
    b = max(1, live.rtx_running)

    def rate(ctx: int) -> float:
        return live.rtx_tg_obs if live.rtx_tg_obs and live.rtx_tg_obs > 0 else tg(p.rtx_tg, b, ctx)

    # sequences the RTX reports beyond the router's own (other clients, metric lag): running ones hold a slot and end
    # after an average output; waiting ones queue ahead of req without a known KV need
    known = len(running) + len(queued)
    extra_run = max(0, live.rtx_running - known)
    phantom = max(0, live.rtx_running + live.rtx_waiting - known - extra_run)
    fins = [(rem / rate(ctx), ctx + rem) for ctx, rem in running]
    fins += [(p.default_out_tokens / rate(req.n), 0)] * extra_run
    queue = [(c + r, r, c) for c, r in queued] + [(0, p.default_out_tokens, req.n)] * phantom + [None]
    t = 0.0
    while True:
        while queue:
            head = queue[0]
            kv = need if head is None else head[0]
            if len(fins) >= p.rtx_max_seqs or (free is not None and free < kv):
                break
            queue.pop(0)
            if head is None:
                return t
            if free is not None:
                free -= kv
            fins.append((t + head[1] / rate(head[2]), kv))
        if not fins:  # nothing left to free: the head never fits
            return p.slot_wait_cap_s
        fins.sort()
        tf, kv = fins.pop(0)
        t = max(t, tf)
        if free is not None:
            free += kv
        if t >= p.slot_wait_cap_s:
            return p.slot_wait_cap_s


def rtx_slot_wait(req: Req, live: Live, p: AdaptiveParams) -> float:
    """Seconds until the RTX can admit req: a sequence slot and n + out free KV tokens."""
    if p.slot_wait_model == "queue":
        return rtx_slot_wait_queue(req, live, p)
    need_kv = req.n + req.out
    free_kv = rtx_free_kv(live, p)
    seqs = live.rtx_running + live.rtx_waiting
    if seqs < p.rtx_max_seqs and (free_kv is None or free_kv >= need_kv):
        return 0.0
    b = max(1, live.rtx_running)
    fins = sorted((rem / tg(p.rtx_tg, b, ctx), ctx + rem) for ctx, rem in live.rtx_inflight)
    # the requests already waiting take the first slots that free up
    ahead = live.rtx_waiting
    freed_kv = 0
    for i, (t, kv) in enumerate(fins):
        freed_kv += kv
        if i < ahead:
            continue
        slots_ok = seqs - (i + 1) < p.rtx_max_seqs
        kv_ok = free_kv is None or free_kv + freed_kv >= need_kv
        if slots_ok and kv_ok:
            return t
    # nothing in flight is known well enough: one average request length per request ahead
    per = p.default_out_tokens / tg(p.rtx_tg, b, req.n)
    return per * (1 + ahead)


def tt_overflow_tg(req: Req, live: Live, p: AdaptiveParams) -> float:
    """TG tok/s/user a request moved to TT decode would see: the observed TG of TT's streams (Live.tt_tg_obs) when the
    router has one, else the table at TT's batch derated by the TT prefill duty (1 - u)."""
    if live.tt_tg_obs and live.tt_tg_obs > 0:
        return live.tt_tg_obs
    u = min(0.95, max(0.0, live.tt_prefill_util))
    return tg(p.tt_tg, live.tt_decoding + 1, req.n) * (1.0 - u)


def overflow_choice(req: Req, live: Live, p: AdaptiveParams, pred: dict) -> tuple[str, str]:
    """overflow_policy "cost": where a request that does not fit the RTX's free KV now goes. ("tt", why): TT decodes it
    (a decode slot, TG >= tt_tg_floor, and its TTLT beats waiting for the RTX); ("hold", why): wait for RTX KV."""
    if not live.tt_available:
        return "hold", "tt-unavailable"
    if live.tt_decoding >= p.tt_decode_cap:
        return "hold", f"tt-decode-cap {live.tt_decoding}/{p.tt_decode_cap}"
    g = tt_overflow_tg(req, live, p)
    if g < p.tt_tg_floor:
        return "hold", f"tt-tg {g:.1f} < floor {p.tt_tg_floor:.1f}"
    tt_ttlt = pred["tt"]["ttft_s"] + req.out / max(g, 1e-3)
    rtx_ttlt = pred["rtx"]["ttlt_s"]  # slot wait (the queue model when on) + import + decode
    if tt_ttlt < rtx_ttlt:
        return "tt", f"tt-ttlt {tt_ttlt:.1f}s (tg {g:.1f}) < rtx-wait-ttlt {rtx_ttlt:.1f}s"
    return "hold", f"rtx-wait-ttlt {rtx_ttlt:.1f}s <= tt-ttlt {tt_ttlt:.1f}s (tg {g:.1f})"


def last_resort(req: Req, live: Live, p: AdaptiveParams, pred: dict) -> tuple[str, str]:
    """tt_last_resort: ("tt", why) when TT should decode req, else ("rtx", why). See AdaptiveParams.tt_last_resort."""
    wait = pred["rtx"]["slot_wait_s"]
    if wait <= 0.0:
        return "rtx", "rtx-admits-now"
    queue = live.rtx_waiting + live.router_held
    long_wait = wait >= p.rtx_queue_wait_min_s
    long_q = p.rtx_queue_min > 0 and queue >= p.rtx_queue_min
    if not (long_wait or long_q):
        return "rtx", f"rtx-queue-short wait {wait:.0f}s < {p.rtx_queue_wait_min_s:.0f}s, queue {queue}"
    side, why = overflow_choice(req, live, p, pred)
    q = f"rtx wait {wait:.0f}s queue {queue}"
    return ("tt", f"tt-last-resort ({q}): {why}") if side == "tt" else ("rtx", f"rtx-hold ({q}): {why}")


def admission_blocked(req: Req, live: Live, p: AdaptiveParams, pred: dict | None = None) -> str | None:
    """Router admission hold (--adaptive-admission-hold), for a request choose() sent to the RTX: why it should wait in
    the router now, or None. The caller asks only after choose() picked the RTX route, so the hold never second-guesses
    choose()'s TT decision. With tt_last_resort: the RTX cannot admit it now (predicted slot wait > 0: no KV with
    committed accounting, or no slot). Otherwise: it does not fit the RTX's free KV (rtx_free_kv). Unknown KV and no
    slot wait: never held."""
    if p.tt_last_resort:
        pred = pred if pred is not None else predict(req, live, p)
        wait = pred["rtx"]["slot_wait_s"]
        return None if wait <= 0.0 else f"rtx-cannot-admit wait {wait:.0f}s"
    free_kv = rtx_free_kv(live, p)
    if free_kv is None or free_kv >= req.n + req.out:
        return None
    return f"rtx-kv free {free_kv} < {req.n + req.out}"


def tt_compute_s(h: int, n: int, p: AdaptiveParams) -> float:
    """TT prefill compute of tokens [h, n): linear plus the attention term that grows with depth."""
    h = max(0, min(h, n))
    return (n - h) / p.tt_pp_lin_tok_s + p.tt_pp_quad * (float(n) * n - float(h) * h)


def tt_prefill_s(n: int, hit: int, p: AdaptiveParams) -> float:
    """Prefix-aware TT prefill time of an n-token prompt whose first `hit` tokens TT's prefix tiers hold (floored to
    TT_BLOCK by the caller), up to its first token."""
    hit = max(0, min(hit, n - 1))
    if hit <= 0:
        return p.tt_cold_fixed_s + tt_compute_s(0, n, p)
    return p.tt_hit_fixed_s + hit / p.tt_restore_tok_s + tt_compute_s(hit, n, p)


def median_max(durs: list, n_pf: float) -> float:
    """Median of the largest of Poisson(n_pf) draws from the empirical distribution durs: the quantile
    1 - ln2 / n_pf (P(no draw above it) = 1/2); 0 when even one draw is less likely than not."""
    if not durs or n_pf <= math.log(2):
        return 0.0
    v = sorted(durs)
    f = 1.0 - math.log(2) / n_pf
    return v[min(len(v) - 1, max(0, math.ceil(f * len(v)) - 1))]


def tt_hit(req: Req) -> int:
    hit = (req.n_export // TT_BLOCK) * TT_BLOCK if req.n_export else (req.tt_held // TT_BLOCK) * TT_BLOCK
    return min(hit, req.n - 1)


def predict(req: Req, live: Live, p: AdaptiveParams) -> dict:
    wait = rtx_slot_wait(req, live, p)
    b_rtx = min(p.rtx_max_seqs, live.rtx_running + 1)
    rtx_ttft = req.pending_s + wait + p.rtx_import_s + p.rtx_step_s
    rtx_g = tg(p.rtx_tg, b_rtx, req.n)
    if p.slot_wait_model == "queue" and live.rtx_tg_obs and live.rtx_tg_obs > 0:
        rtx_g = live.rtx_tg_obs  # the queue model prices the decode at the RTX's observed TG/user too
    if p.rtx_stall_s > 0 and live.rtx_stall_gen_tok_s is not None:
        # Even a single request cannot exceed the entire engine's observed rate during the stall.
        rtx_g = min(rtx_g, max(1.0, live.rtx_stall_gen_tok_s))
    rtx_ttlt = rtx_ttft + req.out / rtx_g
    hit = tt_hit(req)
    uncached = max(1, req.n - hit)
    if p.prefix_aware:  # calibrated on probe TTFTs, which include the first decode step
        pf = tt_prefill_s(req.n, hit, p)
        tt_ttft = pf
    else:
        pf = p.tt_overhead_s + uncached / p.tt_pp_tok_s
        tt_ttft = pf + p.tt_step_s
    b_tt = live.tt_decoding + 1
    u = min(0.95, max(0.0, live.tt_prefill_util))
    d_free = req.out / tg(p.tt_tg, b_tt, req.n)
    dec = d_free / max(0.05, 1.0 - u)  # the expected stall: d_free * u / (1 - u)
    tt_ttlt = tt_ttft + dec
    tt = {"ttft_s": round(tt_ttft, 3), "ttlt_s": round(tt_ttlt, 3), "uncached": uncached, "batch": b_tt}
    if p.prefix_aware:
        tt["hit"] = hit
    if p.stall_guard:
        n_pf = live.tt_prefill_rate * dec
        own = pf if live.tt_decoding > 0 else 0.0  # this request's own prefill stalls the decoders already on TT
        tt.update(stall_exp_s=round(dec - d_free, 3), n_prefills=round(n_pf, 2),
                  stall_max_s=round(median_max(live.tt_prefill_durs, n_pf), 3), stall_own_s=round(own, 3))
    return {"rtx": {"ttft_s": round(rtx_ttft, 3), "ttlt_s": round(rtx_ttlt, 3), "slot_wait_s": round(wait, 3),
                    "batch": b_rtx},
            "tt": tt}


def choose(stage: str, req: Req, live: Live, p: AdaptiveParams, sticky_tt: bool = False) -> tuple[str, str, dict]:
    """(route, reason, prediction). stage "arrival" returns "export" or "tt-direct"; stage "prefill-done" returns
    "rtx" or "tt-resubmit"."""
    if stage not in ("arrival", "prefill-done"):
        raise ValueError(f"unknown stage {stage!r}")
    pred = predict(req, live, p)
    rtx_route = "export" if stage == "arrival" else "rtx"
    tt_route = "tt-direct" if stage == "arrival" else "tt-resubmit"
    if not live.tt_available:
        return rtx_route, "tt-unavailable", pred
    if p.rtx_stall_s > 0 and live.rtx_stall_gen_tok_s is not None:
        side, why = overflow_choice(req, live, p, pred)
        if side == "tt":
            return tt_route, f"rtx-stall {live.rtx_stalled_s:.1f}s at {live.rtx_stall_gen_tok_s:.1f} tok/s: {why}", pred
    if p.tt_last_resort:
        side, why = last_resort(req, live, p, pred)
        return (tt_route if side == "tt" else rtx_route), why, pred
    busy_at = p.rtx_busy_seqs or p.rtx_max_seqs
    if live.rtx_running + live.rtx_waiting < busy_at and pred["rtx"]["slot_wait_s"] == 0.0:
        return rtx_route, f"rtx-not-busy {live.rtx_running}+{live.rtx_waiting}<{busy_at}", pred
    if p.kv_overflow_tt and p.overflow_policy == "cost":
        free_kv = rtx_free_kv(live, p)
        if free_kv is not None and free_kv < req.n + req.out:
            side, why = overflow_choice(req, live, p, pred)
            if side == "tt":
                return tt_route, f"rtx-kv-overflow free {free_kv} < {req.n + req.out}: {why}", pred
            return rtx_route, f"rtx-kv-hold free {free_kv} < {req.n + req.out}: {why}", pred
    elif p.kv_overflow_tt and live.tt_decoding < p.tt_decode_cap:
        free_kv = rtx_free_kv(live, p)
        if free_kv is not None and free_kv < req.n + req.out:
            return tt_route, f"rtx-kv-overflow free {free_kv} < {req.n + req.out}", pred
    if live.tt_prefill_busy > 0:
        return rtx_route, f"tt-prefill-busy {live.tt_prefill_busy}", pred
    if live.tt_decoding >= p.tt_decode_cap:
        return rtx_route, f"tt-decode-cap {live.tt_decoding}", pred
    if p.stall_guard:
        s_max, s_own = pred["tt"]["stall_max_s"], pred["tt"]["stall_own_s"]
        if max(s_max, s_own) > p.stall_max_s:
            return rtx_route, f"tt-stall-guard max {s_max:.1f}s own {s_own:.1f}s > {p.stall_max_s:.1f}s", pred
        if live.tt_prefill_util > p.stall_util_max:
            return rtx_route, f"tt-stall-guard util {live.tt_prefill_util:.2f} > {p.stall_util_max:.2f}", pred
    prefix_held = p.prefix_aware and tt_hit(req) >= p.prefix_min_frac * req.n
    m = p.margin_stay if (sticky_tt or prefix_held) else p.margin_in
    r, t = pred["rtx"]["ttlt_s"], pred["tt"]["ttlt_s"]
    if t < m * r:
        why = " (tt holds prefix)" if prefix_held and not sticky_tt else ""
        return tt_route, f"tt-ttlt {t:.1f}s < {m:.2f} x rtx {r:.1f}s{why}", pred
    return rtx_route, f"rtx-ttlt {r:.1f}s (tt {t:.1f}s)", pred


class OutEstimator:
    """Expected output tokens: EWMA of finished requests' completion tokens, capped by the request's max_tokens."""

    def __init__(self, default: int = 600, alpha: float = 0.1):
        self.mean = float(default)
        self.alpha = alpha

    def observe(self, completion_tokens: int | None) -> None:
        if completion_tokens is not None and completion_tokens > 0:
            self.mean += self.alpha * (completion_tokens - self.mean)

    def expect(self, max_tokens: int | None) -> int:
        e = int(round(self.mean))
        return min(e, max_tokens) if max_tokens and max_tokens > 0 else e


class UtilMeter:
    """Recent fraction of wall time TT spent prefilling: intervals [start, end] of TT prefills, over a sliding window."""

    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self.spans: list[tuple[float, float]] = []

    def add(self, start: float, end: float) -> None:
        if end > start:
            self.spans.append((start, end))

    def recent(self, now: float) -> tuple[float, list[float]]:
        """(prefills per second started in the window, their durations); spans may end in the future (the sim
        records a prefill when it starts)."""
        lo = now - self.window_s
        sp = [(a, b) for a, b in self.spans if a >= lo]
        return len(sp) / self.window_s, [b - a for a, b in sp]

    def util(self, now: float) -> float:
        lo = now - self.window_s
        self.spans = [(a, b) for a, b in self.spans if b > lo]
        busy, cur = 0.0, lo
        for a, b in sorted(self.spans):
            a, b = max(a, cur), min(b, now)
            if b > a:
                busy += b - a
                cur = b
        return min(1.0, busy / self.window_s)
