#!/usr/bin/env python3
"""pd-router: one OpenAI-compatible endpoint in front of the TT-prefill / RTX-decode split (docs/pd-handoff.md).

Endpoints: POST /v1/chat/completions, POST /v1/completions (streaming SSE passed through byte for byte, usage fields
as the RTX server sends them), GET /v1/models, GET /health, GET /router/stats, GET|POST /router/tt-hold.

Per request:
  1. tokenize with the decode model's HF tokenizer and chat template (tokenize_hf.py; ids checked against the RTX
     server's /tokenize by live_check.py);
  2. session key: the ``--session-header`` header if present, else a hash of the first ``--session-messages``
     messages (chat) or the first 512 token ids (completions);
  3. held = the leading tokens the RTX engine probably still holds (tracker.PrefixTracker: longest common prefix with
     what the router last sent there, LRU within the RTX KV pool, floored to the RTX block);
     uncached = N - held;
  4. uncached < ``--threshold`` (default 8192): send to the RTX as is;
     otherwise the TT handoff: POST the prompt minus its last token (the N-1 rule, docs/pd-handoff.md) to TT's
     /v1/completions with max_tokens=1 and kv_transfer_params.pd_export {target, req_id, prefix_tokens = held floored
     to 2048} (the TT exporter API), wait until the handoff is complete in the decode host broker (when the router
     runs on that box and can reach its abstract socket), then send the client's request to the RTX with
     kv_transfer_params {tt_handoff, n_tokens = N-1, prefix_tokens} (TTHandoffConnector). Any failure on
     that path (TT error, timeout, broker never complete, RTX refusing the params) falls back to the plain RTX request;
     the client request never fails because of the handoff;
  5. one structured log line (``PD_ROUTER {json}``): route, reason, prompt tokens, held, uncached, the TTFT split
     (tt_prefill_s, handoff_wait_s, rtx_first_token_s, ttft_s; the connector's import time is only in the RTX log,
     ``TT_HANDOFF ... imported``) and the cost model's prediction for both paths.

Adaptive decode target (``--adaptive``, off by default; rule in adaptive.py, protocol in docs/pd-handoff.md): TT prefills every
request, then the router decides where it decodes. At arrival (every tokenized request, before the C5 decision above is
executed) adaptive.choose("arrival") may pick "tt-direct": TT prefills AND decodes the client's request (no export);
otherwise the C5 path runs unchanged. After a complete export, adaptive.choose("prefill-done") picks "rtx" (unchanged)
or "tt-resubmit": the client's whole request goes to TT (it hits its own prefix tiers) and the export is dropped in the
broker. TT decodes only while no other TT prefill is queued or running, below --tt-decode-cap, and when its predicted
time to last token beats the RTX's by the margin (sticky sessions use --adaptive-margin-stay). Live signals: RTX and TT
/metrics (running/waiting, KV usage), the router's own in-flight counters, a TT prefill-utilisation meter, and an
output-length estimate from finished requests. A TT error before the first byte reaches the client falls back to the
RTX (with the export's kv_transfer_params for tt-resubmit). A TT-decoded turn is not recorded in the RTX prefix
tracker. Every PD_ROUTER record then carries ``adaptive: {stage, route, reason, pred, live, ...}``.
Opt-in (docs/pd-handoff.md): ``--adaptive-stall-guard`` bounds the TT-prefill stall a TT-decoded request would see;
``--adaptive-prefix-aware`` prices TT re-prefill from a cross-session TT prefix tracker and the probe-calibrated
hit/cold cost, and keeps a request whose prefix TT holds on TT at the margin_stay hysteresis.

TT outages (``--tt-breaker``, off by default; ttbreaker.py): a circuit breaker fed by every TT exchange and an active
GET /health every ``--tt-probe-s``. While it is not closed, no request goes to TT (reason ``tt-breaker-open`` /
``tt-breaker-half-open``, the C5 route in ``tt_breaker_reroute``), --adaptive never picks a TT route, and a stale TT
/metrics poll also keeps TT ineligible. Every record carries ``tt_breaker {state, since_s, opens}``; /health and
/router/stats show it. ``--tt-drain`` (EXPERIMENTAL, needs the breaker): when the breaker closes, RTX requests sent
during the outage that have not sent the client a byte are aborted on the RTX and routed again (record ``drained``).
Planned TT restarts (needs the breaker): ``POST /router/tt-hold {"hold": true, "reason", "ttl_s"}`` from a
``--tt-hold-allow`` address holds the breaker open, so no new request goes to TT while it drains and restarts;
``{"hold": false}`` (or the TTL) ends it and the probes close the breaker as after an outage. GET shows the hold and the
router's TT requests in flight. TT's serving unit calls it from ExecStop / ExecStartPost.

The TT handoff path is production-tested (see docs/verification.md and benchmarks/gates-2026-12-21.json). It is off
unless ``--tt-handoff`` is given.

    python router.py --tokenizer /path/to/hf/snapshot --rtx-url http://DECODE_HOST:8765 --port 8790 \
        [--tt-handoff --tt-url http://TT_HOST:8000 --handoff-target DECODE_HOST:18731 --broker pd-handoff]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import logging
import math
import socket
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import adaptive  # noqa: E402
from adaptive import AdaptiveParams  # noqa: E402  (RouterConfig.adaptive, a bool, shadows the module in its body)
import costmodel  # noqa: E402
import kv_events  # noqa: E402
import policy  # noqa: E402
import prompt_guard  # noqa: E402
from ttgate import TTGate  # noqa: E402
from tracker import PrefixTracker, _pack, lcp_bytes  # noqa: E402
from ttbreaker import BreakerTransport, TTBreaker  # noqa: E402
from token_log import TokenLog  # noqa: E402

log = logging.getLogger("pd.router")
TT_BLOCK = 2048


@dataclass
class RouterConfig:
    rtx_url: str = "http://DECODE_HOST:8765"
    rtx_model: str = "pdrtx"
    tt_url: str = "http://TT_HOST:8000"
    tt_model: str = "qwen3.8-27b-tt"
    visual_tt_url: str | None = None
    visual_rtx_url: str | None = None
    # --vision-tt-direct: chat requests carrying image/video are served end to end on TT (the batched arm with a
    # multimodal budget: ship-cdr8g-vision), never exported and never sent to the RTX (no vision there). TT
    # unavailable (breaker open or held) answers 503 instead of an RTX error.
    vision_tt_direct: bool = False
    # --vision-pd: image/video chat is split between the production arms (prefill on tt_url with the visual N-1
    # export, decode on rtx_url with the visual import). Any failure before the first byte falls back to
    # --vision-tt-direct when that is set; a split that finds no free slot (vision_pd_max_inflight) falls back too.
    vision_pd: bool = False
    vision_pd_max_inflight: int = 2
    # TT admission size of a --vision-pd prefill: media prompts are not tokenized by the router, so this is the SJF
    # size estimate the TT gate orders by (ttgate.py), not a measured token count.
    vision_pd_tt_size: int = 4096
    # --vision-split-max-media: media parts the staged/--vision-pd split route takes in one request (1 = one image or
    # one MP4, the shipped behaviour). Above 1 the parts must all be images (one MP4 still travels alone). The TT arm
    # must accept as many (QWEN36_MM_MAX_IMAGES + --limit-mm-per-prompt) and so must the RTX decode's
    # --limit-mm-per-prompt; TT refuses an export whose media is not all inside the first N-1 tokens.
    vision_split_max_media: int = 1
    # Each further media part of a --vision-pd prefill adds this to the TT gate size (vision_pd_tt_size covers the
    # first): a 640x640 image is 400 vision tokens + 2 wrappers, so 32 images rank as ~20k tokens, not as one image.
    vision_pd_tt_size_per_media: int = 512
    # --vision-max-media-bytes: total inline media (the string payload of every image/video part) a chat request on a
    # vision route (staged, --vision-pd, --vision-tt-direct) may carry; above it: 400 before any TT work. 0 = no cap.
    # Each data URL of the split route is also capped at 32 MiB on its own.
    vision_max_media_bytes: int = 64 << 20
    public_models: tuple = ("qwen3.8-27b-pd",)
    threshold: int = 8192  # traffic-bench 2026-11-01: best on 1 GbE above 2 sessions/min (was 5120)
    tt_handoff: bool = False
    handoff_target: str = "DECODE_HOST:18731"
    broker_name: str | None = None
    handoff_wait_s: float = 60.0
    # "n1": TT prefills ids[:N-1] (the N-1 rule, docs/pd-handoff.md). "boundary": TT prefills up to the last
    # 2048 boundary below N-1 and the RTX prefills the tail itself (its own weights for the freshest context + MTP KV).
    # "ckpt" (default): TT prefills up to the RTX's GDN checkpoint position (policy.rtx_checkpoint), so follow-up turns
    # of handed-off sessions hit the RTX prefix cache; the RTX prefills the last 833-1,664 tokens.
    handoff_mode: str = "ckpt"
    rtx_ckpt_block: int = 832
    # --export-prefix delta: tokens backed off the tracker's GPU LCP before flooring the TT export start to 2048
    # (policy.delta_prefix). None = rtx_ckpt_block (today: 832). The K8/V4 RTX caches 1072-token blocks and its real hit
    # sits 1.3-1.8k below gpu_lcp, so 832 sends 38% of handoffs through a ~1.1 s connector fill export (2026-11-13
    # replay); 2144 (2 x 1072) leaves 0.1%.
    delta_margin: int | None = None
    # vLLM KV events (RTX --kv-events-config): when set, the delta export uses the real RTX
    # attention prefix-cache chain from KV events instead of the capacity/LRU tracker estimate.
    kv_events_endpoint: str | None = None
    kv_events_topic: str = ""
    # boundary mode only: the RTX prefills at least this many trailing tokens (round 2: = the RTX MTP window, so every
    # key the drafter attends to is its own; docs/pd-handoff.md).
    rtx_min_tail: int = 0
    # Handoff levers (all default to today's behaviour; docs/pd-handoff.md). export_prefix: policy.export_prefix mode ("held",
    # "session", "full"). rtx_local_delta: a session's suffix of at most this many tokens is prefilled by the RTX
    # (policy.local_delta; 0 = off). tt_max_inflight / tt_queue: router-side TT admission gate (ttgate.py; 0 = off).
    export_prefix: str = "held"
    rtx_local_delta: int = 0
    rtx_local_prefill_max: int = 0  # router-side worst-case cap for requests without a trusted handoff
    tt_max_inflight: int = 0
    tt_queue: str = "fifo"
    tt_queue_max_wait_s: float = 60.0
    # TT-queue overflow (lane item 5): with the TT gate on, a request whose uncached span is at most
    # rtx_overflow_small tokens goes to RTX local prefill when the TT backlog (gate export tokens / tt_pp_tok_s) is at
    # least rtx_overflow_wait_s and backlog + TT TTFT exceeds the RTX TTFT estimate. 0 = off. Small only: a long RTX
    # prefill stalls every RTX decode (pdr3-tb4a).
    rtx_overflow_small: int = 0
    rtx_overflow_wait_s: float = 2.0
    # Gates/benchmarks only: ignore what the RTX may hold (held = 0) and give the RTX request a fresh cache_salt, so
    # the whole prompt comes from TT and nothing from the RTX prefix cache (a forced, complete handoff).
    force_cold: bool = False
    # rollback mode (--tt-only): every request, /v1/models, /tokenize and /health go to TT end to end (tt-serve);
    # no export, no RTX. One router.env edit + restart takes production back to TT-only behind the same entry.
    tt_only: bool = False
    # A/B testing aliases (per request, matched case-insensitively on the client's `model`): onlyTT serves the whole
    # request on TT (as tt_only would), onlyNV sends it straight to the RTX (local prefill, no TT handoff, no adaptive,
    # no TT queue, never a TT fallback). Every other model name keeps the normal P/D routing. "" disables an alias.
    only_tt_model: str = "onlyTT"
    only_nv_model: str = "onlyNV"
    # Overlap the TT answer with the broker poll: proceed as soon as the broker holds the complete handoff, even
    # before TT's /v1/completions returns. TT streams the export once its prefill ends, but answers only after its
    # max_tokens=1 decode step, which a busy TT schedules after the other requests' prefills (pd-e2e w1, B8/32k:
    # every TT answer at ~41.5 s, the first export complete long before). Needs a broker probe (router on decode host).
    overlap: bool = False
    # Refuse prompt-logprob requests (prompt_guard.py): they OOM-kill the 10 GB RTX engine at 4k prompts.
    guard_prompt_logprobs: bool = True
    # Round 3 (wire v1.1): ask TT for its MTP draft layer's KV over the prompt (pd_export.mtp_kv) and tell it the
    # prompt token after its prefix (next_token = ids[n]), which the drafter's last row pairs with. The RTX connector
    # imports it instead of zeroing the drafter KV (G9). Needs the TT arm s12phv-pd-export-mtp.
    tt_mtp_kv: bool = False
    tt_timeout_s: float = 900.0
    # Where the RTX connector sends a delta fill export (kv_transfer_params fill.url). "" = TT directly (tt_url), which
    # bypasses the TT gate; the router's own URL (e.g. http://127.0.0.1:8790/pd/fill) queues fills through it. The
    # connector's fill_allow must list that URL.
    fill_url: str = ""
    rtx_timeout_s: float = 3600.0
    rtx_block: int = 3328  # RTX prefix-hit granularity, measured (pd-router-live-20261031T202013Z): see tracker.py
    rtx_capacity: int = 340_938
    # Live RTX prefix capacity (traffic-bench re-run 2026-11-01: the constant 340,938 trusted prefixes the RTX had
    # evicted, and 5 handoffs + most warm turns at 2 sessions/min cold-prefilled 50-85k tokens on the RTX). With
    # live_capacity the router polls the RTX /metrics: capacity = trust * (pool * (1 - kv_usage) + in-flight RTX
    # prompt tokens); `trust` (0.3..1) shrinks on every measured shortfall (usage.prompt_tokens_details.cached_tokens
    # below what the tracker predicted; needs --enable-prompt-tokens-details on the RTX) and recovers on hits.
    live_capacity: bool = False
    # RTX host KV tier (OffloadingConnector) size in tokens: it stores every computed block, so it is an inclusive,
    # LRU, host-bound cache and the RTX holds a prefix while either tier does (pd-r3: evicted 32k prefix reloads in
    # 1.3 s vs 17 s cold). capacity = trust * max(GPU term, rtx_host_tokens). 0 = no host tier.
    rtx_host_tokens: int = 0
    capacity_poll_s: float = 2.0
    # Overflow to TT-only serving: a session the RTX cannot hold (a TT-bound request while the RTX KV usage is at or
    # above overflow_usage) is served end to end by TT (TT's prefix tiers keep it), and stays there ("sticky").
    overflow_tt: bool = False
    # Link-aware routing (traffic-bench pdr3-tb3: with the RTX host tier, the TTFT tail is the 1 GbE wire, not RTX
    # capacity: TT prefilled in 1-3 s but handoffs waited 100-300 s at the broker behind other exports, 16 timed out).
    # The router counts the bytes of handoffs in flight (costmodel kv_bytes_per_token, GDN state); a TT-bound request
    # whose predicted TT TTFT + backlog / link rate exceeds the RTX's local prefill estimate goes to the RTX instead
    # ("link-backlog"), or, with overflow_tt, to TT end to end when that is cheaper still (no wire).
    link_aware: bool = False
    # Arm C (pdr3-tb4a/b): with overflow_tt, a congested handoff goes to TT end to end only, never to RTX local prefill
    # (A: 404k tokens moved onto the RTX starved its decode). A sticky TT session returns to normal routing on its next
    # turn once the backlog is at most sticky_release_s and the RTX KV usage is below overflow_usage (B pinned 16
    # sessions to TT for the whole run after the opening burst).
    sticky_release_s: float = 5.0
    # pdr3-tb4c: firing whenever the handoff estimate exceeded an (untaken) RTX-local estimate sent 39 requests to TT,
    # where they decode at ~30 tok/s/user vs ~87 on the RTX. With overflow_tt, a backlog overflow now needs the
    # predicted handoff wait (backlog + TT TTFT) to reach overflow_backlog_s, i.e. near the 300 s broker timeout region.
    overflow_backlog_s: float = 45.0
    overflow_usage: float = 0.85
    # The RTX serves max-model-len 131072; production TT serves 262144 (cutover 2026-11-05). A request whose prompt
    # plus requested output does not fit the RTX is served end to end by TT ("long-context") instead of 400ing on the
    # RTX. 0 disables the check.
    rtx_max_model_len: int = 131072
    # Adaptive decode target (adaptive.py, docs/pd-handoff.md): off by default; with it off nothing below changes.
    adaptive: bool = False
    adaptive_params: AdaptiveParams = field(default_factory=AdaptiveParams)
    adaptive_rem_model: str = "cond"  # remaining output of an RTX request: "cond" (pdsim fix) or "live" (expected - done)
    session_header: str = "x-session-id"
    session_messages: int = 2
    log_path: str | None = None
    cost: costmodel.CostParams = field(default_factory=costmodel.CostParams)
    # TT circuit breaker (ttbreaker.py; incident 2026-11-13). Off by default: with it off nothing changes. On: every
    # TT exchange plus an active GET /health every tt_probe_s feeds the breaker; while it is not closed no request is
    # sent to TT (straight to the RTX, no doomed attempt) and --adaptive never picks a TT route; with --adaptive a TT
    # /metrics poll that failed (or none for tt_metrics_stale_s) also makes TT ineligible for decode.
    tt_breaker: bool = False
    tt_probe_s: float = 1.5
    tt_probe_timeout_s: float = 2.0
    tt_breaker_close_after: int = 3
    tt_breaker_fail_open: int = 2
    tt_metrics_stale_s: float = 10.0
    # Drain back (needs tt_breaker; EXPERIMENTAL, off by default): when the breaker closes, requests the router sent to
    # the RTX while TT was down that have not sent the client a byte (streamed: no SSE byte from the RTX yet; non-
    # streamed: no answer yet) are aborted on the RTX (the router closes the upstream request; vLLM aborts it) and
    # routed again through the normal P/D path. At most tt_drain_max per closing, newest first, and no more than the
    # RTX's num_requests_waiting (vLLM admits FCFS, so the newest submitted are the ones still queued). Once per request.
    tt_drain: bool = False
    tt_drain_max: int = 16
    # POST /router/tt-hold (needs tt_breaker): client addresses allowed to place or release a hold, and its TTL cap.
    tt_hold_allow: tuple[str, ...] = ("127.0.0.1", "::1")
    tt_hold_max_s: float = 3600.0
    # --token-log DIR (off by default; token_log.py): one JSON line per finished request with its prompt token ids
    # (full the first time a session is seen, then the delta after the LCP with its previous prompt) and output ids,
    # in DIR/tokens-YYYYMMDD.jsonl, for offline drafter (suffix-match) studies. Never blocks or fails a request.
    token_log_dir: str | None = None
    token_log_sessions: int = 512
    # --rescue-lost-handoff (incident 2026-11-16; off by default, needs --broker): while a handoff request on the RTX has
    # not sent a byte, the router watches its handoff in the broker every rescue_poll_s (op "status" with touch: also a
    # keepalive, so the broker's TTL reaper never frees the export of a request still queued on the RTX). When the
    # handoff is gone (dropped/evicted/reaped, or the broker restarted) or the connector reported the load failed
    # (connector report_failures), the RTX would re-prefill the prompt locally: vLLM 0.32 kv_load_failure_policy
    # recompute (Scheduler._handle_failed_recving) sets num_computed_tokens = 0 and frees the request's blocks, and its
    # retry looks the prefix cache up again, so only the local GPU prefix hit survives (the connector's t_lo at the
    # failed load, unless evicted since) and N - hit tokens are prefilled locally (~0.9k tok/s for 100-200k prompts in
    # the incident, every RTX decode starved). The router then aborts the RTX request and serves it on TT end to end
    # (route tt-rescue; with --adaptive-tt-last-resort only under that rule, else a re-export through the hold), unless
    # that estimate (N - t_lo when the connector reported it, else N - the export's prefix_tokens) is at most
    # rescue_local_max tokens or TT is down (--tt-breaker). An RTX answering a handoff request with a 5xx is rescued the
    # same way; a 4xx keeps the plain retry (a client error answers the client again; a params refusal prefills locally).
    # Without the connector's report_failures a failed import of a CLAIMED handoff is invisible here (the broker ends
    # it "consumed"); only gone/reaped/evicted handoffs are rescued then.
    rescue: bool = False
    rescue_poll_s: float = 1.0
    rescue_local_max: int = 4096
    # --adaptive-admission-hold (needs --adaptive; off by default): a request whose arrival decision is the RTX export
    # while adaptive.admission_blocked (it does not fit the RTX's free KV, and TT will not take it) waits in the router
    # -- before its TT export -- until it is no longer blocked, at most admission_timeout_s (then it proceeds as
    # today), in admission_order (fifo | sjf: fewest prompt tokens first); beyond admission_max waiters it proceeds at
    # once. Every RTX-bound request then reserves its n + out of RTX KV from arrival (kv_committed counts it). Records:
    # admission {outcome, hold_s, reason, ahead}; ttft_s includes the hold.
    admission_hold: bool = False
    admission_max: int = 32
    admission_timeout_s: float = 120.0
    admission_order: str = "fifo"
    # sjf aging: a held request's sort key is prompt tokens - aging x seconds held, so a 150k request overtakes a fresh
    # 10k one after 70 s (2000 tok/s) instead of starving to the timeout
    admission_sjf_aging_tok_s: float = 2000.0
    # bounded head-of-line blocking: a held request that fits the RTX (it only queues behind earlier, blocked waiters)
    # is admitted after waiting this long even if an earlier waiter is still blocked (a 150k head must not hold every
    # small request for the whole timeout). The head is not starved: its own timeout still sends it on. <0 = never.
    admission_hol_max_s: float = 10.0


# ------------------------------------------------------------------------------------------------------------------
# Handoff completion probe: the decode host broker (transport/broker.py) over its abstract unix socket.
# ------------------------------------------------------------------------------------------------------------------
class BrokerProbe:
    """Polls the broker until a handoff id is complete. Only works on the box that runs the broker.

    absent_timeout_s: if the broker has never seen the id for this many seconds after the call starts,
    return an error instead of waiting out ``timeout``. Used after TT answers 200 so a refused/failed export
    falls back quickly. None keeps the old wait-for-timeout behavior (e.g. --overlap while TT is still queued)."""

    def __init__(self, name: str = "pd-handoff"):
        self.name = name

    def wait(self, hid: str, timeout: float, cancel: "threading.Event | None" = None,
             absent_timeout_s=None) -> dict:
        t_end = time.monotonic() + timeout
        absent_since = None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(max(1.0, timeout))
            s.connect("\0" + self.name)
            first, fds, _, _ = socket.recv_fds(s, 4096, 4)
            for fd in fds:  # the arena memfd: the router does not map it
                socket.close(fd)
            f = s.makefile("rwb")
            while True:
                # "probe": the router never reads the frames, so this poll must not claim the handoff (a claimed one
                # is never evicted by the broker under arena pressure; only the connector's polls claim)
                f.write(json.dumps({"op": "poll", "id": hid, "probe": True}).encode() + b"\n")
                f.flush()
                r = json.loads(f.readline() or b"{}")
                if r.get("ready"):
                    m = r.get("manifest") or {}
                    return {"ready": True, "frames": len(r.get("frames") or {}), "n_tokens": m.get("n_tokens"),
                            "prefix_tokens": m.get("prefix_tokens"),
                            **({"visual_n1": True} if m.get("visual_n1") is True else {})}
                if r.get("dropped"):
                    f.write(json.dumps({"op": "drop", "id": hid}).encode() + b"\n")
                    f.flush()
                    f.readline()
                    return {"ready": False, "error": "handoff dropped/evicted", "dropped": True}
                at = absent_timeout_s() if callable(absent_timeout_s) else absent_timeout_s
                if at is not None and r.get("state") == "absent":
                    now = time.monotonic()
                    if absent_since is None:
                        absent_since = now
                    elif now - absent_since >= at:
                        # TT answered but never started an export for this handoff (refused, bad target,
                        # disconnected before MANIFEST): fail closed now instead of waiting out handoff_wait_s.
                        f.write(json.dumps({"op": "drop", "id": hid}).encode() + b"\n")
                        f.flush()
                        f.readline()
                        return {"ready": False, "error": f"export not started within {at:.0f}s "
                                "(TT answered without a handoff)", "dropped": True}
                if time.monotonic() >= t_end or (cancel is not None and cancel.is_set()):
                    # the RTX will not import it: free its arena space now and refuse the rest of the stream
                    f.write(json.dumps({"op": "drop", "id": hid}).encode() + b"\n")
                    f.flush()
                    f.readline()
                    if cancel is not None and cancel.is_set():
                        return {"ready": False, "error": "cancelled", "dropped": True}
                    return {"ready": False, "error": f"not complete after {timeout:.0f}s", "dropped": True}
                time.sleep(0.02)
        except OSError as e:
            return {"ready": False, "error": f"broker @{self.name}: {e}"}
        finally:
            s.close()

    def drop(self, hid: str, unclaimed_only: bool = False) -> dict:
        """Free a complete handoff nobody will import (adaptive tt-resubmit): the broker's "drop" op releases its arena
        space now and refuses late frames. Without it the reaper frees it --ttl-s (300 s) after the last poll.
        unclaimed_only: leave it if a connector rank already claimed it (the connector releases it after import)."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(5.0)
            s.connect("\0" + self.name)
            _, fds, _, _ = socket.recv_fds(s, 4096, 4)
            for fd in fds:
                socket.close(fd)
            f = s.makefile("rwb")
            f.write(json.dumps({"op": "drop", "id": hid, "unclaimed_only": unclaimed_only}).encode() + b"\n")
            f.flush()
            r = json.loads(f.readline() or b"{}")
            return {"dropped": bool(r.get("ok")), "had": r.get("had")}
        except (OSError, ValueError) as e:
            return {"dropped": False, "error": f"broker @{self.name}: {e}"[:200]}
        finally:
            s.close()

    def drop_unclaimed(self, hid: str) -> dict:
        """End-of-request cleanup: whatever of hid is still in the broker and unclaimed is an orphan (the RTX served the
        request from its own prefix cache and never polled, refused the params, or the request ended before import)."""
        return self.drop(hid, unclaimed_only=True)

    def status(self, hid: str, touch: bool = True) -> dict:
        """--rescue-lost-handoff: the broker's op "status" (never the frame table); touch = keepalive. {"error": ...} on
        a socket failure or a broker without the op."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(5.0)
            s.connect("\0" + self.name)
            _, fds, _, _ = socket.recv_fds(s, 4096, 4)
            for fd in fds:
                socket.close(fd)
            f = s.makefile("rwb")
            f.write(json.dumps({"op": "status", "id": hid, "touch": touch}).encode() + b"\n")
            f.flush()
            return json.loads(f.readline() or b"{}")
        except (OSError, ValueError) as e:
            return {"error": f"broker @{self.name}: {e}"[:200]}
        finally:
            s.close()


def parse_vllm_load(text: str) -> tuple[int | None, int | None]:
    """(vllm:num_requests_running, vllm:num_requests_waiting) of a vLLM server, summed over engines; None if absent."""
    vals: dict[str, float] = {}
    for ln in text.splitlines():
        for k in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            if ln.startswith(k + "{") or ln.startswith(k + " "):
                try:
                    vals[k] = vals.get(k, 0.0) + float(ln.rsplit(" ", 1)[1])
                except (ValueError, IndexError):
                    pass
    g = vals.get
    return (None if g("vllm:num_requests_running") is None else int(g("vllm:num_requests_running")),
            None if g("vllm:num_requests_waiting") is None else int(g("vllm:num_requests_waiting")))


def parse_vllm_generation(text: str) -> float | None:
    """Sum the vLLM generated-token counters, or return None for an incomplete sample."""
    values = []
    for line in text.splitlines():
        if line.startswith(("vllm:generation_tokens_total{", "vllm:generation_tokens_total ")):
            try:
                value = float(line.rsplit(None, 1)[1])
            except (ValueError, IndexError):
                return None
            if not math.isfinite(value) or value < 0:
                return None
            values.append(value)
    return sum(values) if values else None


def parse_rtx_metrics(text: str) -> tuple[int | None, float | None]:
    """(KV pool tokens from vllm:cache_config_info kv_cache_size_tokens, vllm:kv_cache_usage_perc) of a vLLM server."""
    pool = usage = None
    for ln in text.splitlines():
        if ln.startswith("vllm:cache_config_info{"):
            m = re.search(r'kv_cache_size_tokens="(\d+)"', ln)
            if m:
                pool = int(m.group(1))
        elif ln.startswith("vllm:kv_cache_usage_perc{"):
            usage = float(ln.rsplit(" ", 1)[1])
    return pool, usage


class NoProbe:
    """No broker reachable: trust TT's 200 and let the connector's load_timeout be the backstop."""

    def wait(self, hid: str, timeout: float, cancel=None, absent_timeout_s: float | None = None) -> dict:
        return {"ready": True, "unchecked": True}

    def drop(self, hid: str, unclaimed_only: bool = False) -> dict:
        return {"dropped": False, "error": "no broker probe: the broker's --ttl-s reaper frees it"}

    def drop_unclaimed(self, hid: str) -> dict:
        return self.drop(hid, unclaimed_only=True)


class _VisionFallback(Exception):
    """--vision-pd: a split failure before the first byte; the error response is the caller's choice.
    after_import: the RTX had confirmed the import when it failed (the request is still served on TT)."""

    def __init__(self, message: str, status: int = 502, after_import: bool = False):
        super().__init__(message)
        self.status = status
        self.after_import = after_import


# ------------------------------------------------------------------------------------------------------------------
class Router:
    def __init__(self, cfg: RouterConfig, tokenizer, transport: httpx.AsyncBaseTransport | None = None, probe=None):
        self.cfg = cfg
        self.tok = tokenizer
        self.tracker = PrefixTracker(cfg.rtx_capacity, cfg.rtx_block)
        self.tt_gate = TTGate(cfg.tt_max_inflight, cfg.tt_queue, cfg.tt_queue_max_wait_s)
        self.visual_lock = asyncio.Lock()
        self.vision_pd_sem = asyncio.Semaphore(cfg.vision_pd_max_inflight)
        self.probe = probe or (BrokerProbe(cfg.broker_name) if cfg.broker_name else NoProbe())
        self.breaker: TTBreaker | None = None
        self.drainable: dict[int, dict] = {}  # id(rec) -> drain entry of an RTX request sent while TT was down
        self._drain_req: dict[int, Request] = {}  # id(rec) -> the client's request, for a drain's re-dispatch
        self.drain_stats = {"kicks": 0, "signalled": 0, "drained": 0, "raced_first_byte": 0}
        self._tt_metrics_ok_t: float | None = None
        self._tt_metrics_err_t: float | None = None
        if cfg.tt_breaker and not cfg.tt_only:
            self.breaker = TTBreaker(cfg.tt_breaker_close_after, cfg.tt_breaker_fail_open,
                                     on_change=self._on_breaker_change)
            transport = BreakerTransport(transport or httpx.AsyncHTTPTransport(), cfg.tt_url, self.breaker)
        self.http = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(cfg.rtx_timeout_s, connect=10.0))
        self.counts: dict[str, int] = {}
        self._bg: set = set()
        self.trust = 1.0
        self.rtx_pool: int | None = None
        self.rtx_usage: float | None = None
        self.inflight_rtx: dict[int, int] = {}
        self.wire_pending: dict[int, float] = {}  # id(rec) -> bytes of a handoff still on the wire  # id(rec) -> prompt tokens of requests running on the RTX
        self.tt_sessions: dict[str, float] = {}  # sticky TT-only sessions (overflow_tt)
        self._poller = None
        self._prober = None
        self._logf = open(cfg.log_path, "a") if cfg.log_path else None
        self.token_log = (TokenLog(cfg.token_log_dir, tokenizer, max_sessions=cfg.token_log_sessions)
                          if cfg.token_log_dir else None)
        self._tl: dict[int, dict] = {}  # id(rec) -> {"ids", "chunks", "stream"} of a request the token log will record
        # ---- adaptive decode target (only touched with cfg.adaptive) ----
        ap = cfg.adaptive_params
        self.out_est = adaptive.OutEstimator(ap.default_out_tokens)
        self.obs_out: list[int] = []  # finished requests' completion tokens, last 256 (remaining-output model "cond")
        self.tok_per_event = 1.0  # EWMA of completion tokens per token-bearing SSE event on the RTX (MTP: ~2-3)
        self.tt_util = adaptive.UtilMeter()
        self.rtx_running: int | None = None  # RTX /metrics
        self.rtx_waiting: int | None = None
        self.rtx_metrics_t: float | None = None
        self.rtx_generation_sample: tuple[float, float] | None = None
        self.rtx_slow_since: float | None = None
        self.rtx_generation_rate: float | None = None
        self.tt_running: int | None = None  # TT /metrics (cross-check only, logged)
        self.tt_waiting: int | None = None
        # id(rec) -> [prompt tokens, expected out, t_send, t_first, tokens streamed, stream] of requests on the RTX
        self.rtx_dec: dict[int, list] = {}
        self.tt_dec: set[int] = set()  # requests decoding (or about to) on TT: tt-direct, tt-resubmit, tt-serve
        self.tt_pre: set[int] = set()  # ... of those, the ones TT is still prefilling (no first token yet)
        self.tt_exports: set[int] = set()  # TT export requests queued in the gate or running on TT
        self.tt_last: OrderedDict[str, bytes] = OrderedDict()  # session -> packed ids of the last prompt sent to TT
        # --adaptive-prefix-aware: every prompt TT prefilled, any session (cross-session family heads count)
        self.tt_tracker = PrefixTracker(ap.tt_prefix_capacity, 1, max_entries=1024)
        self.kv_index = kv_events.PrefixCacheIndex() if cfg.kv_events_endpoint else None
        self.kv_sub = (kv_events.KVEventSubscriber(cfg.kv_events_endpoint, self.kv_index, cfg.kv_events_topic)
                       if cfg.kv_events_endpoint else None)
        self.last_side: OrderedDict[str, str] = OrderedDict()  # session -> "tt" | "rtx": where its last turn decoded
        self.adaptive_fallbacks = 0
        # --rescue-lost-handoff
        self.rescuing: dict[int, dict] = {}  # id(rec) -> watch entry of a handoff request on the RTX, no byte yet
        self.handoff_request_failures = 0
        self.rescue_stats = {"watched": 0, "lost": 0, "rescued": 0, "left_local": 0, "raced_first_byte": 0}
        # --adaptive-admission-hold
        self.adm_waiters: list[dict] = []
        self._adm_ev = asyncio.Event()
        # id(rec) -> (prompt, out, t) of an RTX-bound request not on a backend yet (in the hold or its TT export);
        # released when it reaches a backend (_to_rtx / _serve_tt*), ends, is re-dispatched, or by the stale reaper
        self.rtx_reserved: dict[int, tuple[int, int, float]] = {}
        self.adm_stats = {"held": 0, "admitted": 0, "timeout": 0, "queue_full": 0, "client_gone": 0, "rerouted": 0,
                          "reserved_reaped": 0, "bypassed": 0}
        self.tt_streams: dict[int, list] = {}  # overflow_policy cost: id(rec) -> [t_first, token events] on TT

    # ---- live RTX capacity ---------------------------------------------------------------------------------
    def apply_capacity(self) -> None:
        if self.rtx_pool is None or self.rtx_usage is None:
            return
        free = self.rtx_pool * (1.0 - self.rtx_usage)
        self.tracker.capacity = int(self.trust * max(free + sum(self.inflight_rtx.values()), self.cfg.rtx_host_tokens))

    async def poll_capacity_once(self) -> None:
        try:
            r = await self.http.get(self.cfg.rtx_url.rstrip("/") + "/metrics", timeout=5)
            r.raise_for_status()
            pool, usage = parse_rtx_metrics(r.text)
        except (httpx.HTTPError, ValueError):
            self._observe_rtx_generation(time.monotonic(), None)
            return
        if pool:
            self.rtx_pool = pool
        if usage is not None:
            self.rtx_usage = usage
        if self.cfg.adaptive or self.cfg.tt_drain:
            self.rtx_running, self.rtx_waiting = parse_vllm_load(r.text)
            self.rtx_metrics_t = time.monotonic()
            if self.cfg.adaptive_params.rtx_stall_s > 0:
                self._observe_rtx_generation(self.rtx_metrics_t, parse_vllm_generation(r.text))
        if self.cfg.live_capacity or not self.cfg.adaptive:
            self.apply_capacity()
        if self.cfg.admission_hold:
            self._adm_kick()

    def _observe_rtx_generation(self, now: float, total: float | None) -> None:
        prev = self.rtx_generation_sample
        self.rtx_generation_sample = (now, total) if total is not None and self.rtx_running else None
        self.rtx_generation_rate = None
        if prev is not None and total is not None and self.rtx_generation_sample is not None:
            elapsed = now - prev[0]
            if 0 < elapsed <= 2 * self.cfg.capacity_poll_s and total >= prev[1]:
                self.rtx_generation_rate = (total - prev[1]) / elapsed
        if self.rtx_generation_rate is None or self.rtx_generation_rate >= self.cfg.adaptive_params.rtx_stall_tok_s:
            self.rtx_slow_since = None
        elif self.rtx_slow_since is None:
            self.rtx_slow_since = prev[0]

    async def poll_tt_once(self) -> None:
        """TT /metrics running/waiting: a logged cross-check; the router's own counters drive the decisions."""
        try:
            r = await self.http.get(self.cfg.tt_url.rstrip("/") + "/metrics", timeout=5)
            if self.breaker is not None and r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            self.tt_running, self.tt_waiting = parse_vllm_load(r.text)
            self._tt_metrics_ok_t = time.monotonic()
        except Exception:  # noqa: BLE001 - a cross-check only
            if self.breaker is not None:  # --tt-breaker: do not keep showing (and trusting) the last values
                self._tt_metrics_err_t = time.monotonic()
                self.tt_running = self.tt_waiting = None
            return

    def tt_ok(self) -> bool:
        """May a request go to TT now? Always True without --tt-breaker."""
        return self.breaker is None or self.breaker.allow

    def tt_metrics_stale(self, now: float | None = None) -> bool:
        """--tt-breaker only: the last TT /metrics poll failed, or none succeeded for tt_metrics_stale_s."""
        if self.breaker is None:
            return False
        now = time.monotonic() if now is None else now
        ok, err = self._tt_metrics_ok_t, self._tt_metrics_err_t
        if err is not None and (ok is None or err >= ok):
            return True
        return ok is not None and now - ok > self.cfg.tt_metrics_stale_s

    async def probe_tt_once(self) -> None:
        """Active TT health probe; BreakerTransport classifies the outcome (connect error, status) for the breaker."""
        try:
            r = await self.http.get(self.cfg.tt_url.rstrip("/") + "/health", timeout=self.cfg.tt_probe_timeout_s)
            await r.aclose()
        except httpx.HTTPError:
            pass

    async def _probe_tt(self):
        while True:
            await self.probe_tt_once()
            await asyncio.sleep(self.cfg.tt_probe_s)

    def _on_breaker_change(self, old: str, new: str, reason: str) -> None:
        if new == "closed" and self.cfg.tt_drain:
            self.drain_kick()

    def drain_kick(self) -> int:
        """Breaker closed: signal the drainable RTX requests (no byte to the client yet) to move back to the P/D path,
        newest first, at most tt_drain_max and at most the RTX's waiting count (unknown: none). Returns how many."""
        self.drain_stats["kicks"] += 1
        cands = sorted((e for e in self.drainable.values() if not e["first_byte"] and not e["go"].is_set()),
                       key=lambda e: e["t_send"], reverse=True)
        k = min(len(cands), self.cfg.tt_drain_max, self.rtx_waiting if self.rtx_waiting is not None else 0)
        for e in cands[:k]:
            e["go"].set()
        self.drain_stats["signalled"] += k
        log.info("PD_ROUTER tt-drain: breaker closed, %d of %d RTX requests without a first byte signalled "
                 "(rtx waiting %s, max %d)", k, len(cands), self.rtx_waiting, self.cfg.tt_drain_max)
        return k

    async def _poll_capacity(self):
        while True:
            await self.poll_capacity_once()
            if self.cfg.adaptive:
                await self.poll_tt_once()
            await asyncio.sleep(self.cfg.capacity_poll_s)

    def start(self):
        if self.kv_sub is not None:
            try:
                self.kv_sub.start()
                log.info("PD_ROUTER_KV_EVENTS engaged: %s (the delta prefix comes from vLLM KV events once the first batch "
                         "arrives; until then from the tracker estimate)", self.cfg.kv_events_endpoint)
            except Exception as e:  # noqa: BLE001 - fall back to the tracker estimate, never fail routing
                log.warning("PD_ROUTER kv-events disabled: %s", e)
                self.kv_sub = None
                self.kv_index = None
        if (self.cfg.live_capacity or self.cfg.adaptive or self.cfg.tt_drain) and self._poller is None:
            self._poller = asyncio.get_running_loop().create_task(self._poll_capacity())
        if self.breaker is not None and self._prober is None:
            self._prober = asyncio.get_running_loop().create_task(self._probe_tt())

    def learn(self, rec: dict) -> None:
        """Self-correction from the RTX's cached-token count of an RTX-routed (non-handoff) request."""
        held = rec.get("held") or 0
        u = rec.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        if rec.get("route") != "rtx" or cached is None or rec.get("handoff_id"):
            return
        rec["rtx_cached"] = cached
        if held > 0 and cached < held - self.cfg.rtx_block:
            rec["rtx_shortfall"] = held - cached
            self.trust = max(0.3, self.trust * 0.85)
            sess = rec.get("session")
            if sess is not None and rec.get("held_source") == "session":
                rec["tracker_dropped_older"] = self.tracker.drop_older(sess)
        elif held > 0:
            self.trust = min(1.0, self.trust + 0.02)
        rec["trust"] = round(self.trust, 3)
        self.apply_capacity()

    async def close(self):
        if self.kv_sub is not None:
            self.kv_sub.stop()
        if self._poller is not None:
            self._poller.cancel()
        if self._prober is not None:
            self._prober.cancel()
        await self.http.aclose()
        if self._logf:
            self._logf.close()
        if self.token_log is not None:
            await asyncio.to_thread(self.token_log.close)

    # ---- decisions -------------------------------------------------------------------------------------------
    def session_key(self, kind: str, body: dict, headers, ids: list[int] | None) -> str | None:
        h = headers.get(self.cfg.session_header)
        if h:
            return "h:" + h
        if kind == "chat":
            head = json.dumps(body.get("messages", [])[: self.cfg.session_messages], sort_keys=True)
            return "m:" + hashlib.sha1(head.encode()).hexdigest()[:16]
        if ids:
            return "t:" + hashlib.sha1(json.dumps(ids[:512]).encode()).hexdigest()[:16]
        return None

    def decide(self, n: int, held: int, client_kv: bool) -> tuple[str, str]:
        return policy.decide(n, held, self.cfg.threshold, self.cfg.tt_handoff, client_kv)

    # ---- adaptive decode target ------------------------------------------------------------------------------
    @staticmethod
    def _want_out(body: dict) -> int | None:
        w = body.get("max_completion_tokens") or body.get("max_tokens")
        return w if isinstance(w, int) and w > 0 else None

    def live(self, key: int) -> tuple[adaptive.Live, dict]:
        """The Live snapshot for adaptive.choose, excluding the request `key` being decided, plus the raw metrics.

        RTX running/waiting: the larger of its /metrics (polled every capacity_poll_s) and the router's own in-flight
        RTX requests (the metrics lag up to one poll). Remaining output of an RTX request: expected - streamed tokens
        (stream; one per token-bearing SSE event), or expected - elapsed since send x TG (non-stream)."""
        p = self.cfg.adaptive_params
        now = time.monotonic()
        mine = [v for k, v in self.rtx_dec.items() if k != key]
        b = max(1, len(mine))
        infl = []
        queue_model = p.slot_wait_model == "queue"
        queued, rates = [], []
        for ctx, out, t_send, t_first, streamed, stream in mine:
            done = streamed * self.tok_per_event if stream else (now - t_send) * adaptive.tg(p.rtx_tg, b, ctx)
            infl.append((ctx, self._remaining(out, int(done))))
            if queue_model:
                if t_first is None:
                    queued.append((t_send, infl[-1]))
                elif stream and streamed >= 8 and now - t_first >= 2.0:
                    rates.append(streamed * self.tok_per_event / (now - t_first))
        if self.cfg.admission_hold:  # RTX-bound requests not on the RTX yet (in the router's hold or their TT export)
            stale = now - self._reserve_ttl_s()
            for k, (n_r, out_r, t_r) in list(self.rtx_reserved.items()):
                if t_r < stale and k not in self.tt_exports:  # safety net: an exit path that missed _unreserve must not eat RTX KV forever
                    self.rtx_reserved.pop(k, None)
                    self.adm_stats["reserved_reaped"] += 1
                    log.warning("PD_ROUTER admission: reaped a reservation of %d tokens held %.0f s", n_r, now - t_r)
                elif k != key and k not in self.rtx_dec and k not in self.tt_dec:
                    infl.append((n_r, out_r))
        running = max(self.rtx_running or 0, min(len(mine), p.rtx_max_seqs))
        waiting = max(self.rtx_waiting or 0, len(mine) - running)
        kv_free = (int(self.rtx_pool * (1.0 - self.rtx_usage))
                   if self.rtx_pool is not None and self.rtx_usage is not None else None)
        util = round(self.tt_util.util(now), 4)
        rate, durs = self.tt_util.recent(now) if p.stall_guard else (0.0, [])
        lv = adaptive.Live(rtx_running=running, rtx_waiting=waiting, rtx_kv_free=kv_free, rtx_kv_pool=self.rtx_pool,
                           rtx_inflight=infl,
                           tt_decoding=len(self.tt_dec - {key}),
                           tt_prefill_busy=len(self.tt_exports - {key}) + len(self.tt_pre - {key}),
                           tt_prefill_util=util, tt_prefill_rate=round(rate, 4),
                           tt_prefill_durs=[round(x, 3) for x in durs])
        if (p.rtx_stall_s > 0 and self.rtx_slow_since is not None and self.rtx_generation_rate is not None
                and self.rtx_metrics_t is not None and now - self.rtx_metrics_t <= 2 * self.cfg.capacity_poll_s):
            stalled = self.rtx_metrics_t - self.rtx_slow_since
            if stalled >= p.rtx_stall_s:
                lv.rtx_stalled_s = round(stalled, 3)
                lv.rtx_stall_gen_tok_s = round(self.rtx_generation_rate, 3)
        if self.breaker is not None:
            lv.tt_available = self.tt_ok() and not self.tt_metrics_stale(now)
        if self.cfg.admission_hold:
            lv.router_held = len([w for w in self.adm_waiters if w["key"] != key])
        if queue_model:
            lv.rtx_queue = [e for _, e in sorted(queued, key=lambda x: x[0])]
            lv.rtx_tg_obs = round(sorted(rates)[len(rates) // 2], 2) if rates else None
        if p.overflow_policy == "cost":
            tr = [ev * self.tok_per_event / (now - tf) for k, (tf, ev) in self.tt_streams.items()
                  if k != key and tf is not None and ev >= 8 and now - tf >= 2.0]
            lv.tt_tg_obs = round(sorted(tr)[len(tr) // 2], 2) if tr else None
        obs = {"rtx_metrics": {"running": self.rtx_running, "waiting": self.rtx_waiting, "pool": self.rtx_pool,
                               "usage": self.rtx_usage,
                               "age_s": None if self.rtx_metrics_t is None else round(now - self.rtx_metrics_t, 2)},
               "tt_metrics": {"running": self.tt_running, "waiting": self.tt_waiting,
                              **({"stale": self.tt_metrics_stale(now)} if self.breaker is not None else {})},
               "router_rtx_inflight": len(mine), "tt_gate": {"inflight": self.tt_gate.inflight,
                                                             "queued": self.tt_gate.queued}}
        return lv, obs

    def _tt_held(self, sess: str | None, ids: list[int]) -> int:
        if self.cfg.adaptive_params.prefix_aware:
            return self.tt_tracker.held(sess, ids)["lcp"]
        t = self.tt_last.get(sess) if sess is not None else None
        return lcp_bytes(_pack(ids), t) if t is not None else 0

    def adaptive_stats(self) -> dict:
        lv, obs = self.live(-1)
        return {"routes": {k: v for k, v in self.counts.items() if k in ("tt-direct", "tt-resubmit", "tt-serve", "tt",
                                                                          "rtx", "tt-rescue")},
                "tt_decoding": len(self.tt_dec), "tt_prefilling": len(self.tt_pre), "tt_exports": len(self.tt_exports),
                "rtx_inflight": len(self.rtx_dec), "tt_prefill_util": lv.tt_prefill_util,
                "out_estimate": round(self.out_est.mean, 1), "tok_per_event": round(self.tok_per_event, 3), "fallbacks": self.adaptive_fallbacks,
                "live": adaptive.live_record(lv), "observed": obs, "params": {k: v for k, v in self.cfg.adaptive_params.to_dict().items()
                                                                 if k not in ("rtx_tg", "tt_tg")}}

    def _tt_hold(self, sess: str | None, ids: list[int]) -> None:
        if sess is None:
            return
        if self.cfg.adaptive_params.prefix_aware:
            self.tt_tracker.update(sess, ids)
        self.tt_last.pop(sess, None)
        self.tt_last[sess] = _pack(ids)
        while len(self.tt_last) > 256:
            self.tt_last.popitem(last=False)

    def _choose(self, stage: str, req: adaptive.Req, rec: dict, sess: str | None) -> str:
        lv, obs = self.live(id(rec))
        sticky = sess is not None and self.last_side.get(sess) == "tt"
        route, reason, pred = adaptive.choose(stage, req, lv, self.cfg.adaptive_params, sticky_tt=sticky)
        prev = rec.get("adaptive")
        rec["adaptive"] = {"stage": stage, "route": route, "reason": reason, "pred": pred,
                           "live": adaptive.live_record(lv),
                           "observed": obs, "req": asdict(req), "sticky_tt": sticky}
        if prev:
            rec["adaptive"]["arrival"] = {k: prev.get(k) for k in ("route", "reason", "pred")}
        return route

    def adaptive_arrival(self, route: str, reason: str, rec: dict, sess, ids, held: int, pred: dict,
                         body: dict) -> tuple[str, str]:
        """Before the C5 decision (route, reason) is executed: "tt-direct" or the C5 route unchanged."""
        if not self.tt_ok():
            rec["adaptive"] = {"stage": None, "route": route, "reason": f"not-eligible: tt-breaker-{self.breaker.state}"}
            return route, reason
        if not self.cfg.tt_handoff or route not in ("tt", "rtx") or reason == "client-kv_transfer_params":
            rec["adaptive"] = {"stage": None, "route": route, "reason": "not-eligible: " + reason
                               if self.cfg.tt_handoff else "not-eligible: tt-handoff-off"}
            return route, reason
        tt_held = self._tt_held(sess, ids)
        if route == "tt" and self.cfg.adaptive_params.prefix_aware:  # the export's TT prefill hits TT's tiers too
            pending = costmodel.predict(len(ids), held, self.cfg.cost, tt_held=tt_held)["tt_ttft_s"]
        else:
            pending = pred["tt_ttft_s"] if route == "tt" else pred["rtx_ttft_s"]
        req = adaptive.Req(n=len(ids), out=self.out_est.expect(self._want_out(body)), tt_held=tt_held,
                           pending_s=pending)
        if self._choose("arrival", req, rec, sess) == "tt-direct":
            return "tt-direct", "adaptive: " + rec["adaptive"]["reason"]
        return route, reason

    def adaptive_prefill_done(self, rec: dict, sess, ids, body: dict) -> str:
        req = adaptive.Req(n=len(ids), out=self.out_est.expect(self._want_out(body)), n_export=rec.get("n_tokens") or 0)
        return self._choose("prefill-done", req, rec, sess)

    def _on_first_token(self, rec: dict, t_send: float | None, t_first: float) -> None:
        key = id(rec)
        if key in self.tt_pre:
            self.tt_pre.discard(key)
            if t_send is not None:
                self.tt_util.add(t_send, t_first)
        e = self.rtx_dec.get(key)
        if e is not None:
            e[3] = t_first

    def _drop_orphan(self, rec: dict) -> None:
        """Request over: an export still in the broker and claimed by no connector rank is an orphan (RTX prefix-cache
        hit so the connector never polled, RTX refused the params or was unreachable, the client went away before the
        import, TT-served after the export). Free it now instead of pinning arena space for the 300 s reaper TTL
        (2026-11-08: 853 reaped complete handoffs, the arena stalled behind them)."""
        hid = rec.get("handoff_id")
        fn = getattr(self.probe, "drop_unclaimed", None)
        if (not hid or fn is None or rec.get("export_drop") or (rec.get("handoff") or {}).get("dropped")
                or str(rec.get("fallback", "")).startswith("nothing-to-export")):
            return
        rec["export_drop"] = "end-unclaimed"

        def run():
            st = fn(hid)
            if st.get("had") or st.get("error"):
                log.info("PD_ROUTER orphan-drop %s %s", hid, json.dumps(st))

        try:
            t = asyncio.get_running_loop().create_task(asyncio.to_thread(run))
        except RuntimeError:  # no loop (sync caller): best effort inline
            run()
            return
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def _drop_export(self, rec: dict) -> None:
        """The export of a tt-resubmit is not imported: free it in the broker (background; logged separately)."""
        hid = rec.get("handoff_id")
        drop = getattr(self.probe, "drop", None)
        if not hid or drop is None:
            return
        rec["export_drop"] = "requested"

        async def run():
            st = await asyncio.to_thread(drop, hid)
            log.info("PD_ROUTER export-drop %s %s", hid, json.dumps(st))

        t = asyncio.get_running_loop().create_task(run())
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def tokenize(self, kind: str, body: dict) -> list[int] | None:
        if kind == "chat":
            return self.tok.chat_ids(body)
        p = body.get("prompt")
        if isinstance(p, str):
            return self.tok.text_ids(p)
        if isinstance(p, list) and p and all(isinstance(x, int) for x in p):
            return list(p)
        return None  # batched prompts: passed through untracked

    # ---- TT handoff ------------------------------------------------------------------------------------------
    def gpu_capacity(self) -> int:
        """Tokens the RTX GPU KV pool can hold (the delta export trusts only the GPU tier: the connector's attention
        hit is GPU-local, the host tier is not consulted for an imported request)."""
        return int(self.trust * (self.rtx_pool or self.cfg.rtx_capacity))

    def gpu_prefix_lcp(self, sess: str | None, ids: list[int]) -> tuple[int, str]:
        """(tokens of the RTX GPU prefix cache, source). KV events are authoritative once seen;
        before the first event (or without --kv-events-endpoint) use the tracker estimate."""
        if self.kv_index is not None and self.kv_index.seen:
            return self.kv_index.held(ids), "kv-events"
        return self.tracker.held(sess, ids, capacity=self.gpu_capacity())["lcp"], "tracker"

    async def tt_handoff(self, ids: list[int], held: int, rec: dict, source: str | None = "session",
                         gpu_lcp: int = 0, gpu_lcp_source: str = "tracker") -> dict | None:
        """Ask TT to prefill ids[:-1] and export to the broker. Returns the RTX kv_transfer_params or None.
        gpu_lcp (--export-prefix delta): the LCP of the prompt with what the RTX GPU pool probably holds."""
        hid = "pdr-" + uuid.uuid4().hex[:20]
        prefix = policy.export_prefix(held, self.cfg.export_prefix, source)
        if self.cfg.export_prefix != "held":
            rec["export_prefix"] = self.cfg.export_prefix
        n = policy.handoff_n(len(ids), self.cfg.handoff_mode, self.cfg.rtx_min_tail, self.cfg.rtx_ckpt_block)
        delta = self.cfg.export_prefix == "delta"
        if delta:
            margin = self.cfg.rtx_ckpt_block if self.cfg.delta_margin is None else self.cfg.delta_margin
            prefix = policy.delta_prefix(gpu_lcp, n, margin)
            rec["delta"] = {"gpu_lcp": gpu_lcp, "gpu_lcp_source": gpu_lcp_source, "prefix": prefix, "margin": margin}
        rec.update(handoff_id=hid, prefix_tokens=prefix, n_tokens=n, handoff_mode=self.cfg.handoff_mode,
                   rtx_min_tail=self.cfg.rtx_min_tail)
        if n <= prefix:
            rec["fallback"] = f"nothing-to-export: n {n} <= prefix {prefix} ({self.cfg.handoff_mode})"
            return None
        rec["handoff_attempted"] = True
        body = {"model": self.cfg.tt_model, "prompt": ids[:n], "max_tokens": 1, "temperature": 1.0,
                "kv_transfer_params": {"pd_export": {"target": self.cfg.handoff_target, "req_id": hid,
                                                     "prefix_tokens": prefix}}}
        if self.cfg.tt_mtp_kv:
            body["kv_transfer_params"]["pd_export"].update(mtp_kv=True, next_token=int(ids[n]))
            rec["tt_mtp_kv"] = True
        c = self.cfg.cost
        self.wire_pending[id(rec)] = (n - prefix) * c.kv_bytes_per_token + c.gdn_state_bytes
        try:
            kv = await self._tt_handoff_inner(body, hid, n, prefix, rec)
        finally:
            self.wire_pending.pop(id(rec), None)
        if kv is not None and delta and prefix > 0:
            # The RTX connector takes its full-attention hit (no GDN checkpoint needed: TT ships the state at n) and,
            # if that hit is short of prefix (evicted since this decision), asks TT itself for [hit, prefix) with
            # this request's token ids (a "fill" export to the same broker) instead of re-prefilling locally.
            kv.update(attn_hit=True, fill={"url": self.cfg.fill_url or self.cfg.tt_url, "model": self.cfg.tt_model,
                                           "target": self.cfg.handoff_target})
        return kv

    async def fill_passthrough(self, body: dict) -> httpx.Response | None:
        """POST /pd/fill/v1/completions: a connector's delta fill export, forwarded to TT through the same TT gate as
        the router's own exports (it is a TT prefill too). Only export bodies are accepted (None otherwise)."""
        try:
            p = body["kv_transfer_params"]["pd_export"]
            prompt, lo, hid = body["prompt"], int(p["prefix_tokens"]), str(p["req_id"])
            # Only what a connector fill looks like: the router's own broker as target, a 2048-aligned start inside the
            # prompt, a fill id; one token out. Anything else could steer TT's KV elsewhere or hold the TT gate.
            if (not isinstance(prompt, list) or not prompt or not all(isinstance(t, int) for t in prompt)
                    or not 0 <= lo < len(prompt) or lo % 2048 or str(p.get("target")) != self.cfg.handoff_target
                    or not re.fullmatch(r"[\w.:-]{1,200}-f\d+(-[0-9a-f]{1,16})?", hid)):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        body = {"model": self.cfg.tt_model, "prompt": prompt, "max_tokens": 1, "temperature": 1.0,
                "kv_transfer_params": {"pd_export": {"target": self.cfg.handoff_target, "req_id": hid,
                                                     "prefix_tokens": lo}}}
        rec = {"kind": "fill", "handoff_id": str(p["req_id"])}
        t0 = time.monotonic()
        r = await self._tt_post(body, rec)
        log.info("PD_ROUTER fill %s [%d, %d) -> TT %d in %.3f s (queued %.3f s)", rec["handoff_id"],
                 int(p["prefix_tokens"]), len(body["prompt"]), r.status_code, time.monotonic() - t0,
                 rec.get("tt_queue_s", 0.0))
        return r

    async def _tt_post(self, body: dict, rec: dict) -> httpx.Response:
        """POST the export request to TT, through the TT admission gate (ttgate.py) when it is on."""
        size = len(body["prompt"]) - body["kv_transfer_params"]["pd_export"]["prefix_tokens"]
        if not self.cfg.adaptive:
            async with self.tt_gate.slot(size) as waited:
                if self.tt_gate.limit > 0:
                    rec["tt_queue_s"] = round(waited, 4)
                return await self.http.post(self.cfg.tt_url.rstrip("/") + "/v1/completions", json=body,
                                            timeout=self.cfg.tt_timeout_s)
        self.tt_exports.add(id(rec))  # queued or running on TT: TT is not free to decode
        try:
            async with self.tt_gate.slot(size) as waited:
                if self.tt_gate.limit > 0:
                    rec["tt_queue_s"] = round(waited, 4)
                ta = time.monotonic()
                try:
                    return await self.http.post(self.cfg.tt_url.rstrip("/") + "/v1/completions", json=body,
                                                timeout=self.cfg.tt_timeout_s)
                finally:
                    self.tt_util.add(ta, time.monotonic())
        finally:
            self.tt_exports.discard(id(rec))
            r = self.rtx_reserved.get(id(rec))
            if r is not None:  # the reaper's clock starts when the export leaves TT (gate wait + prefill excluded)
                self.rtx_reserved[id(rec)] = (r[0], r[1], time.monotonic())

    async def _tt_handoff_inner(self, body, hid, n, prefix, rec):
        t0 = time.monotonic()
        if self.cfg.overlap and not isinstance(self.probe, NoProbe):
            return await self._tt_handoff_overlap(body, hid, n, prefix, rec, t0)
        try:
            r = await self._tt_post(body, rec)
        except httpx.HTTPError as e:
            rec["fallback"] = f"tt-request: {type(e).__name__}: {e}"
            self._drop_export(rec)  # TT may have exported part (or all) of it; nobody will import it
            return None
        rec["tt_prefill_s"] = round(time.monotonic() - t0, 4)
        if r.status_code != 200:
            rec["fallback"] = f"tt-status-{r.status_code}: {r.text[:200]}"
            self._drop_export(rec)
            return None
        t1 = time.monotonic()
        st = await asyncio.to_thread(self.probe.wait, hid, self.cfg.handoff_wait_s, None, 5.0)
        rec["handoff_wait_s"] = round(time.monotonic() - t1, 4)
        rec["handoff"] = st
        if not st.get("ready"):
            rec["fallback"] = f"handoff-incomplete: {st.get('error')}"
            return None
        return {"tt_handoff": hid, "n_tokens": n, "prefix_tokens": prefix}

    async def _tt_handoff_overlap(self, body: dict, hid: str, n: int, prefix: int, rec: dict, t0: float):
        """--overlap: race TT's answer against the broker's 'complete'. A complete handoff is used even if TT has not
        answered yet (its answer is then only logged); a TT error before completion falls back."""
        cancel = threading.Event()
        tt_answered = threading.Event()

        async def tt_call():
            try:
                r = await self._tt_post(body, rec)
                rec["tt_prefill_s"] = round(time.monotonic() - t0, 4)
                rec["tt_status"] = r.status_code
                return r
            except httpx.HTTPError as e:
                rec["tt_prefill_s"] = round(time.monotonic() - t0, 4)
                rec["tt_status"] = f"{type(e).__name__}: {e}"[:200]
                return e

        tt_task = asyncio.create_task(tt_call())
        self._bg.add(tt_task)  # TT may answer after we moved on; keep the task referenced until then
        tt_task.add_done_callback(self._bg.discard)
        pr_task = asyncio.create_task(asyncio.to_thread(
            self.probe.wait, hid, self.cfg.tt_timeout_s + self.cfg.handoff_wait_s, cancel,
            lambda: 5.0 if tt_answered.is_set() else None))
        done, _ = await asyncio.wait({tt_task, pr_task}, return_when=asyncio.FIRST_COMPLETED)
        if tt_task in done and pr_task not in done:
            r = tt_task.result()
            if isinstance(r, Exception) or r.status_code != 200:
                cancel.set()
                rec["fallback"] = (f"tt-request: {r}" if isinstance(r, Exception)
                                   else f"tt-status-{r.status_code}: {r.text[:200]}")[:300]
                return None
            tt_answered.set()  # TT answered 200: the broker must have seen a manifest within 5 s
            # TT answered first: give the wire its usual tail
            try:
                await asyncio.wait_for(asyncio.shield(pr_task), self.cfg.handoff_wait_s)
            except asyncio.TimeoutError:
                cancel.set()
        st = await pr_task
        rec["handoff_ready_s"] = round(time.monotonic() - t0, 4)
        rec["tt_answered_first"] = tt_task.done()
        if tt_task.done() and "tt_prefill_s" in rec:
            rec["handoff_wait_s"] = round(rec["handoff_ready_s"] - rec["tt_prefill_s"], 4)
        rec["handoff"] = st
        if not st.get("ready"):
            rec["fallback"] = f"handoff-incomplete: {st.get('error')}"
            return None
        return {"tt_handoff": hid, "n_tokens": n, "prefix_tokens": prefix}

    @staticmethod
    def _vision_content(body: dict) -> list:
        types = {"image_url", "video_url"}
        return [part for message in body.get("messages", []) if isinstance(message, dict)
                and isinstance(message.get("content"), list) for part in message["content"]
                if isinstance(part, dict) and part.get("type") in types]

    @staticmethod
    def _vision_media(body: dict) -> list:
        """The media parts of the --vision-pd and --vision-tt-direct decisions: also Responses-style input_image and
        image_embeds parts and typeless image_url/video_url parts, which must never reach the RTX as text."""
        types = {"image_url", "video_url", "input_image", "image_embeds"}
        return [part for message in body.get("messages", []) if isinstance(message, dict)
                and isinstance(message.get("content"), list) for part in message["content"]
                if isinstance(part, dict) and (part.get("type") in types or (
                    part.get("type") is None and ("image_url" in part or "video_url" in part)))]

    @staticmethod
    def _media_bytes(parts: list) -> int:
        """Characters of every string inside the media parts (the data URLs, in practice)."""
        def size(v):
            if isinstance(v, str):
                return len(v)
            if isinstance(v, dict):
                return sum(size(x) for x in v.values())
            if isinstance(v, list):
                return sum(size(x) for x in v)
            return 0
        return sum(size(p) for p in parts)

    async def _vision_tt_direct(self, body: dict, rec: dict, t0: float) -> Response:
        """--vision-tt-direct: image/video chat on TT end to end (no export, no RTX, no kv_transfer_params)."""
        rec.update(route="tt-serve", reason="vision-tt-direct", media=len(self._vision_media(body)))
        if self.breaker is not None and not self.breaker.allow:
            rec.update(status=503, tt_breaker=self.breaker.snapshot())
            self._finish(rec, t0, None, None)
            return JSONResponse({"error": {"message": "image/video input is served by TT only, and TT is unavailable "
                                           "right now; retry shortly", "type": "server_error"}}, 503,
                                headers={"Retry-After": "30"})
        out = {k: v for k, v in body.items() if k != "kv_transfer_params"}
        return await self._serve_tt("chat", out, rec, t0, hdr="tt-vision")

    async def _vision_pd(self, body: dict, rec: dict, t0: float) -> Response:
        """--vision-pd: the N-1 visual split between the production TT (prefill) and RTX (decode). Nothing reaches the
        client before the RTX import is confirmed, so every failure up to then falls back or answers as staged."""
        cfg = self.cfg
        if self.breaker is not None and not self.breaker.allow:
            return await self._vision_tt_direct(body, rec, t0)  # 503: media never goes to the RTX (no vision tower)
        if cfg.adaptive and len(self.rtx_dec) >= cfg.adaptive_params.rtx_max_seqs:  # checked before the TT prefill
            return await self._vision_pd_fallback(body, rec, t0, _VisionFallback("RTX seats full", 503))
        if self.vision_pd_sem.locked():
            return await self._vision_pd_fallback(body, rec, t0, _VisionFallback("all vision-pd slots are busy", 503))
        try:
            return await self._vision_request(body, rec, t0, tt_url=cfg.tt_url, rtx_url=cfg.rtx_url,
                                              gate=self.vision_pd_sem, pd=True)
        except _VisionFallback as f:
            return await self._vision_pd_fallback(body, rec, t0, f)

    def _vision_rtx_release(self, rec: dict) -> None:
        """A --vision-pd split that registered its RTX decode and did not reach _finish/_relay: drop that RTX leg (the
        record is served on TT, or answered, and registers or ends its own state). Woken requests re-check the seat,
        as _finish wakes them. Idempotent: nothing is released when the split never registered."""
        if self.inflight_rtx.pop(id(rec), None) is not None:
            self.apply_capacity()
            if self.cfg.admission_hold:
                self._adm_kick()
        self.rtx_dec.pop(id(rec), None)

    async def _vision_pd_fallback(self, body: dict, rec: dict, t0: float, why: _VisionFallback) -> Response:
        rec["vision_pd_fallback"] = str(why)
        if why.after_import:
            rec["vision_pd"] = False
        if self.cfg.vision_tt_direct:
            return await self._vision_tt_direct(body, rec, t0)
        rec.update(route="refused", reason=str(why), status=why.status)
        self._finish(rec, t0, None, None)
        return JSONResponse({"error": {"message": str(why)}}, why.status,
                            headers={"Retry-After": "30"} if why.status == 503 else None)

    async def _tt_visual_post(self, prefill: dict, rec: dict, n_media: int = 1) -> httpx.Response:
        """--vision-pd: the visual N-1 prefill through the TT admission gate, like the export posts of _tt_post. The
        gate size grows with the media count (vision_pd_tt_size_per_media for each part after the first)."""
        cfg = self.cfg
        size = cfg.vision_pd_tt_size + max(0, n_media - 1) * cfg.vision_pd_tt_size_per_media
        if cfg.adaptive:
            self.tt_exports.add(id(rec))  # queued or running on TT: TT is not free to decode
        try:
            async with self.tt_gate.slot(size) as waited:
                if self.tt_gate.limit > 0:
                    rec["tt_queue_s"] = round(waited, 4)
                if not cfg.adaptive:
                    return await self.http.post(cfg.tt_url.rstrip("/") + "/v1/chat/completions", json=prefill,
                                                timeout=cfg.tt_timeout_s)
                ta = time.monotonic()
                try:
                    return await self.http.post(cfg.tt_url.rstrip("/") + "/v1/chat/completions", json=prefill,
                                                timeout=cfg.tt_timeout_s)
                finally:
                    self.tt_util.add(ta, time.monotonic())
        finally:
            if cfg.adaptive:
                self.tt_exports.discard(id(rec))
                r = self.rtx_reserved.get(id(rec))
                if r is not None:  # the reaper's clock starts when the export leaves TT (gate wait + prefill excluded)
                    self.rtx_reserved[id(rec)] = (r[0], r[1], time.monotonic())

    async def _vision_request(self, body: dict, rec: dict, t0: float, *, tt_url: str | None, rtx_url: str | None,
                              gate, pd: bool = False) -> Response:
        """Cold N-1 visual handoff with the original media preserved on both legs (staged, or --vision-pd)."""
        def failed(message, status=502):
            if pd:
                raise _VisionFallback(message, status)
            rec.update(route="refused", reason=message, status=status)
            self._finish(rec, t0, None, None)
            return JSONResponse({"error": {"message": message}}, status)

        cfg = self.cfg
        if not (tt_url and rtx_url) or isinstance(self.probe, NoProbe):
            return failed("Split vision is unavailable on this route", 503)
        if body.get("kv_transfer_params") is not None:
            return failed("Split vision manages its own handoff parameters", 400)
        for message in body.get("messages", []):
            parts = message.get("content") if isinstance(message, dict) else None
            if isinstance(parts, list) and any(isinstance(part, dict) and part.get("type") not in {
                    "text", "input_text", "output_text", "refusal", "thinking", "image_url", "video_url"}
                    for part in parts):
                return failed("Split vision supports text and inline image or MP4 data", 400)
        media = self._vision_content(body)
        cap = cfg.vision_split_max_media
        if cap <= 1 and len(media) != 1:
            return failed("The staged split route supports one image or MP4 per request", 400)
        if not 1 <= len(media) <= cap:
            return failed(f"The staged split route supports up to {cap} images or one MP4 per request", 400)
        if len(media) > 1 and any(part["type"] != "image_url" for part in media):
            return failed("The staged split route takes an MP4 alone, never with other media", 400)
        for part in media:
            kind = part["type"]
            data = part.get(kind)
            url = data.get("url") if isinstance(data, dict) else None
            pattern = (r"data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+=*"
                       if kind == "image_url" else r"data:video/mp4;base64,[A-Za-z0-9+/]+=*")
            if not isinstance(url, str) or len(url) > 32 * 1024 * 1024 or not re.fullmatch(pattern, url):
                return failed("Split vision accepts inline image or MP4 data", 400)

        hid = "pdr-visual-" + uuid.uuid4().hex[:20]
        rec.update(handoff_id=hid, handoff_attempted=True, prefix_tokens=0)
        prompt_fields = ("messages", "tools", "tool_choice", "chat_template", "chat_template_kwargs",
                         "reasoning_effort", "add_generation_prompt", "continue_final_message",
                         "mm_processor_kwargs", "media_io_kwargs")
        prefill = {key: body[key] for key in prompt_fields if key in body}
        prefill.update(model=cfg.tt_model, max_tokens=1, temperature=1.0, stream=False,
                       kv_transfer_params={"pd_export": {"target": cfg.handoff_target, "req_id": hid,
                                                         "prefix_tokens": 0, "visual_n1": True}})
        response = None
        consumed = False
        leg = handed_off = False  # leg: the RTX decode is registered; handed_off: _finish/_relay own it from here
        try:
            async with gate:
                if pd:
                    r = await self._tt_visual_post(prefill, rec, len(media))
                else:
                    r = await self.http.post(tt_url.rstrip("/") + "/v1/chat/completions",
                                             json=prefill, timeout=cfg.tt_timeout_s)
                if r.status_code != 200:
                    return failed(f"TT visual prefill returned HTTP {r.status_code}")
                exported = await asyncio.to_thread(self.probe.wait, hid, cfg.handoff_wait_s, None, 5.0)
                n = exported.get("n_tokens")
                if (not exported.get("ready") or type(n) is not int or n < 1
                        or exported.get("prefix_tokens") != 0 or not exported.get("visual_n1")):
                    return failed("TT visual export did not produce a complete N-1 handoff")
                rec.update(n_tokens=n, handoff=exported)
                out = dict(body, model=cfg.rtx_model, cache_salt=hid,
                           kv_transfer_params={"tt_handoff": hid, "n_tokens": n, "prefix_tokens": 0,
                                               "visual_n1": True})
                if pd:  # the RTX leg is on the books from here, as _to_rtx registers it, until _finish or a release
                    leg = True
                    self.inflight_rtx[id(rec)] = n + 1
                    if cfg.adaptive:
                        self.rtx_dec[id(rec)] = [n + 1, self.out_est.expect(self._want_out(body)), time.monotonic(),
                                                 None, 0, bool(body.get("stream"))]
                response, sent = await self._send("/v1/chat/completions", out, rec, base=rtx_url)
                if response is None or response.status_code != 200:
                    return failed("RTX refused the visual handoff")
                deadline = time.monotonic() + cfg.handoff_wait_s
                while time.monotonic() < deadline:
                    state = await asyncio.to_thread(self.probe.status, hid)
                    if state.get("state") == "consumed" and not state.get("failed"):
                        consumed = True
                        break
                    if state.get("failed") or state.get("state") in ("gone", "absent"):
                        break
                    await asyncio.sleep(0.02)
                if not consumed:
                    return failed("RTX did not confirm a successful visual import")
            rec.update(route="tt", reason="visual-n1", status=200, prompt_tokens=n + 1)
            if pd:
                rec["vision_pd"] = True
            headers = {"x-pd-route": "tt", "x-pd-handoff-id": hid}
            if body.get("stream"):
                stream, response = response, None
                handed_off = True
                return StreamingResponse(self._relay(stream, rec, t0, sent), status_code=200,
                                         media_type="text/event-stream", headers=headers)
            data = await response.aread()
            self._finish(rec, t0, sent, time.monotonic())
            handed_off = True
            return Response(data, status_code=200, media_type="application/json", headers=headers)
        except _VisionFallback:
            raise
        except Exception as e:  # noqa: BLE001 - after the import is confirmed, --vision-pd falls back; else as before
            if pd and consumed:
                raise _VisionFallback(f"after-import: {type(e).__name__}", 502, after_import=True) from e
            if isinstance(e, httpx.HTTPError):
                return failed("Visual prefill or decode endpoint was unreachable")
            raise
        finally:
            if response is not None:
                await response.aclose()
            if not consumed:
                self._drop_export(rec)
            if leg and not handed_off:  # any exit short of _finish/_relay (fallback, error, cancellation)
                self._vision_rtx_release(rec)

    # ---- request ---------------------------------------------------------------------------------------------
    async def handle(self, kind: str, request: Request) -> Response:
        t0 = time.monotonic()
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": {"message": "body is not JSON", "type": "invalid_request_error"}}, 400)
        rec: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind,
                     "client_model": body.get("model"), "stream": bool(body.get("stream"))}
        if self.cfg.guard_prompt_logprobs:
            why = prompt_guard.asks_prompt_logprobs("/v1/chat/completions" if kind == "chat" else "/v1/completions",
                                                    body)
            if why:
                rec.update(route="refused", reason=f"prompt-logprobs: {why}", status=400)
                self._finish(rec, t0, None, None)
                return JSONResponse(prompt_guard.error_body(why), 400)
        cap = self.cfg.vision_max_media_bytes
        if (kind == "chat" and cap > 0 and (self.cfg.visual_tt_url or self.cfg.visual_rtx_url or self.cfg.vision_pd
                                             or self.cfg.vision_tt_direct)):
            got = self._media_bytes(self._vision_media(body))
            if got > cap:
                why = f"inline media of {got} bytes exceeds the {cap}-byte cap of this route"
                rec.update(route="refused", reason=why, status=400, media=len(self._vision_media(body)))
                self._finish(rec, t0, None, None)
                return JSONResponse({"error": {"message": why, "type": "invalid_request_error"}}, 400)
        if kind == "chat" and (self.cfg.visual_tt_url or self.cfg.visual_rtx_url) and self._vision_content(body):
            return await self._vision_request(body, rec, t0, tt_url=self.cfg.visual_tt_url,
                                              rtx_url=self.cfg.visual_rtx_url, gate=self.visual_lock)
        vision = kind == "chat" and (self.cfg.vision_pd or self.cfg.vision_tt_direct) and bool(
            self._vision_media(body))
        # onlyTT and tt_only never send media to the RTX: they take the tt-direct path, or their own TT handling
        if vision and self.cfg.vision_pd and not self.cfg.tt_only and self.forced_route(body.get("model")) != "tt":
            return await self._vision_pd(body, rec, t0)
        if vision and self.cfg.vision_tt_direct:
            return await self._vision_tt_direct(body, rec, t0)
        ids = None
        try:
            ids = await asyncio.to_thread(self.tokenize, kind, body)
        except Exception as e:  # noqa: BLE001 - routing is best effort; the RTX tokenizes for itself
            rec["tokenize_error"] = f"{type(e).__name__}: {e}"[:200]
        rec["tokenize_s"] = round(time.monotonic() - t0, 4)
        sess = self.session_key(kind, body, request.headers, ids)
        rec["session"] = sess
        if self.token_log is not None:
            if len(self._tl) > 4096:  # entries of requests that died without _finish (an unhandled exception)
                self._tl.clear()
            self._tl[id(rec)] = {"ids": ids, "chunks": [], "stream": bool(body.get("stream"))}
        forced = self.forced_route(body.get("model"))
        if forced == "tt":
            rec.update(forced="tt", prompt_tokens=None if ids is None else len(ids), route="tt-serve",
                       reason=f"forced: {self.cfg.only_tt_model}")
            return await self._serve_tt(kind, body, rec, t0, hdr="tt")
        if forced == "nv":
            rec.update(forced="nv", prompt_tokens=None if ids is None else len(ids), route="rtx",
                       reason=f"forced: {self.cfg.only_nv_model}")
            return await self._to_rtx(kind, body, rec, t0, sess, ids, None)
        if self.cfg.tt_only:
            rec.update(prompt_tokens=None if ids is None else len(ids), route="tt-serve", reason="tt-only")
            return await self._serve_tt(kind, body, rec, t0)
        return await self._dispatch(kind, body, rec, t0, sess, ids, request)

    async def _dispatch(self, kind: str, body: dict, rec: dict, t0: float, sess, ids, request: Request | None = None
                        ) -> Response:
        """The P/D routing decision and its execution (also re-entered by a --tt-drain move back from the RTX).
        request: the client's Starlette request (kept so code on this path can watch for a client disconnect)."""
        if self.breaker is not None:
            rec["tt_breaker"] = self.breaker.snapshot()
        if (self.cfg.tt_drain or self.cfg.rescue) and request is not None:  # a re-dispatch keeps watching the client
            self._drain_req[id(rec)] = request
        kv_params = None
        if ids is None:
            route, reason, held = "rtx", "untokenized", 0
            rec.update(prompt_tokens=None, held=None, uncached=None)
        else:
            h = self.tracker.held(sess, ids)
            if self.cfg.force_cold:
                h = dict(h, held=0, source="force-cold")
            held = h["held"]
            route, reason = self.decide(len(ids), held, "kv_transfer_params" in body)
            if route == "tt" and policy.local_delta(len(ids), held, h["source"], self.cfg.rtx_local_delta):
                route, reason = "rtx", f"local-delta: {len(ids) - held} <= {self.cfg.rtx_local_delta}"
            pred = costmodel.predict(len(ids), held, self.cfg.cost)
            if route == "tt" and self.cfg.rtx_overflow_small > 0 and self.tt_gate.limit > 0 \
                    and len(ids) - held <= self.cfg.rtx_overflow_small:
                wait = self.tt_gate.backlog_tokens / self.cfg.cost.tt_pp_tok_s
                rec["tt_backlog_s"] = round(wait, 2)
                if wait >= self.cfg.rtx_overflow_wait_s and wait + pred["tt_ttft_s"] > pred["rtx_ttft_s"]:
                    route, reason = "rtx", f"tt-queue: backlog {wait:.1f}s, {len(ids) - held} uncached"
            if self.cfg.link_aware and route == "tt":
                backlog_s = sum(self.wire_pending.values()) / (self.cfg.cost.link_mbs * 1e6)
                est = {"tt": pred["tt_ttft_s"] + backlog_s, "rtx": pred["rtx_ttft_s"]}
                if self.cfg.overflow_tt:
                    est["tt-serve"] = (len(ids) - policy.tt_prefix(held)) / self.cfg.cost.tt_pp_tok_s
                rec["link_backlog_s"], rec["route_est_s"] = round(backlog_s, 2), {k: round(v, 2) for k, v in est.items()}
                # Only the backlog may overturn the threshold (chosen on measured traffic, not on this model): act
                # when it makes the handoff slower than an RTX local prefill that it would otherwise beat. With
                # overflow_tt the request then goes to TT end to end, never to RTX local prefill (pdr3-tb4a: that
                # starves the RTX decode); without it, to the RTX (the measured-worse arm A, kept for comparison).
                best = "tt-serve" if self.cfg.overflow_tt else "rtx"
                fire = (est["tt"] >= self.cfg.overflow_backlog_s if self.cfg.overflow_tt
                        else est["tt"] > est["rtx"] >= pred["tt_ttft_s"])
                if fire:
                    route, reason = best, f"link-backlog {backlog_s:.0f}s"
            backlog_now = sum(self.wire_pending.values()) / (self.cfg.cost.link_mbs * 1e6)
            if (self.cfg.overflow_tt and sess is not None and sess in self.tt_sessions
                    and backlog_now <= self.cfg.sticky_release_s
                    and (self.rtx_usage is None or self.rtx_usage < self.cfg.overflow_usage)):
                self.tt_sessions.pop(sess, None)
                rec["sticky_released"] = round(backlog_now, 2)
            want = body.get("max_completion_tokens") or body.get("max_tokens") or 0
            want = want if isinstance(want, int) and want > 0 else 0
            if self.cfg.rtx_max_model_len and len(ids) + want > self.cfg.rtx_max_model_len:
                route, reason = "tt-serve", f"long-context: {len(ids)}+{want} > rtx {self.cfg.rtx_max_model_len}"
            elif self.cfg.overflow_tt and sess is not None and sess in self.tt_sessions:
                route, reason = "tt-serve", "sticky-tt"
            elif (self.cfg.overflow_tt and route == "tt" and self.rtx_usage is not None
                  and self.rtx_usage >= self.cfg.overflow_usage):
                route, reason = "tt-serve", f"overflow: rtx kv usage {self.rtx_usage:.2f}"
            if route in ("tt", "tt-serve") and not self.tt_ok() and not reason.startswith("long-context"):
                # --tt-breaker: TT is down; no doomed TT attempt (a long-context request has nowhere else to go)
                rec["tt_breaker_reroute"] = {"route": route, "reason": reason}
                route, reason = "rtx", f"tt-breaker-{self.breaker.state}"
            if route == "tt-serve" and sess is not None:
                self.tt_sessions[sess] = time.monotonic()
                self.tracker.forget(sess)
            rec["rtx_kv_usage"] = self.rtx_usage
            rec["tracker_capacity"] = self.tracker.capacity
            rec.update(prompt_tokens=len(ids), held=held, held_lcp=h["lcp"], held_source=h["source"],
                       uncached=len(ids) - held, threshold=self.cfg.threshold,
                       predicted=pred)
            if self.cfg.adaptive:
                route0, reason0 = route, reason
                route, reason = self.adaptive_arrival(route, reason, rec, sess, ids, held, pred, body)
                if self.cfg.admission_hold and route == "tt":
                    def decide():  # the arrival decision again, on the state now (TT may have gone down meanwhile)
                        if not self.tt_ok():
                            rec["tt_breaker_reroute"] = {"route": route0, "reason": reason0, "during": "admission"}
                            return "rtx", f"tt-breaker-{self.breaker.state}"
                        return self.adaptive_arrival(route0, reason0, rec, sess, ids, held, pred, body)

                    r = await self._admission(rec, t0, request, decide)
                    if isinstance(r, Response):
                        return r
                    if r is not None:
                        route, reason = r
                    if route == "tt":  # RTX-bound from now: its KV counts until it is on a backend or ends
                        self.rtx_reserved[id(rec)] = (len(ids), self.out_est.expect(self._want_out(body)),
                                                      time.monotonic())
            try:
                return await self._dispatch_route(kind, body, rec, t0, sess, ids, route, reason, held, h)
            except BaseException:
                self._unreserve(rec)
                raise
        rec.update(route=route, reason=reason)
        return await self._to_rtx(kind, body, rec, t0, sess, ids, kv_params)

    async def _dispatch_route(self, kind, body, rec, t0, sess, ids, route, reason, held, h) -> Response:
        """_dispatch's execution of the decision (route, reason) for a tokenized request."""
        kv_params = None
        if route == "tt":
            gpu_lcp, gpu_src = 0, "tracker"
            if self.cfg.export_prefix == "delta" and not self.cfg.force_cold:
                gpu_lcp, gpu_src = self.gpu_prefix_lcp(sess, ids)
            kv_params = await self.tt_handoff(ids, held, rec, h["source"], gpu_lcp=gpu_lcp,
                                             gpu_lcp_source=gpu_src)
            if kv_params is None:
                route, reason = "rtx", "tt-fallback"
            elif self.cfg.adaptive:
                self._tt_hold(sess, ids[: rec["n_tokens"]])
                if self.adaptive_prefill_done(rec, sess, ids, body) == "tt-resubmit":
                    route, reason = "tt-resubmit", "adaptive: " + rec["adaptive"]["reason"]
        rec.update(route=route, reason=reason)
        if route == "tt-serve":
            return await self._serve_tt(kind, body, rec, t0)
        if route in ("tt-direct", "tt-resubmit"):
            return await self._serve_tt_adaptive(kind, body, rec, t0, sess, ids, kv_params)
        return await self._to_rtx(kind, body, rec, t0, sess, ids, kv_params)

    # ---- --adaptive-admission-hold ---------------------------------------------------------------------------------
    def _adm_kick(self) -> None:
        """Wake every held request to re-check (a request ended, new RTX metrics, a waiter left)."""
        ev, self._adm_ev = self._adm_ev, asyncio.Event()
        ev.set()

    def _unreserve(self, rec: dict) -> None:
        """Release rec's RTX KV reservation (it reached a backend, ended or was re-dispatched)."""
        if self.rtx_reserved.pop(id(rec), None) is not None:
            self._adm_kick()

    def _reserve_ttl_s(self) -> float:
        """Stale-reservation reaper: no RTX-bound request stays off a backend longer than its TT export may take."""
        return self.cfg.tt_timeout_s + self.cfg.handoff_wait_s + 60.0

    def _adm_blocked(self, rec: dict) -> str | None:
        a = rec.get("adaptive") or {}
        if "req" not in a:  # not decided by choose() (TT breaker opened, not eligible): nothing to hold for
            return None
        lv, _ = self.live(id(rec))
        req = adaptive.Req(**a["req"])
        return adaptive.admission_blocked(req, lv, self.cfg.adaptive_params)

    def _adm_key(self, w: dict, now: float):
        if self.cfg.admission_order == "sjf":
            return (w["n"] - self.cfg.admission_sjf_aging_tok_s * (now - w["t"]), w["t"])
        return (w["t"],)

    def _adm_first(self) -> dict | None:
        if not self.adm_waiters:
            return None
        now = time.monotonic()
        return min(self.adm_waiters, key=lambda w: self._adm_key(w, now))

    async def _admission(self, rec: dict, t0: float, request: Request | None, decide
                         ) -> "tuple[str, str] | Response | None":
        """Admission hold of a request choose() sent to the RTX. None: not held (nobody waiting and it is not blocked).
        Else it waits, in admission_order, until it is first and decide() (choose() again, on the state now) either
        routes it elsewhere (TT, breaker reroute) or keeps the RTX route with the RTX able to take it; or the timeout
        (proceeds as without the hold). Returns that decision, or a Response when the client went away (499)."""
        why = self._adm_blocked(rec)
        if why is None and not self.adm_waiters:
            return None
        if len(self.adm_waiters) >= self.cfg.admission_max:
            self.adm_stats["queue_full"] += 1
            rec["admission"] = {"outcome": "queue-full", "hold_s": 0.0, "reason": why, "ahead": len(self.adm_waiters)}
            return None
        t_in = time.monotonic()
        w = {"t": t_in, "key": id(rec),
             "n": int(((rec.get("adaptive") or {}).get("req") or {}).get("n") or rec.get("prompt_tokens") or 0)}
        ahead = len(self.adm_waiters)
        self.adm_waiters.append(w)
        self.adm_stats["held"] += 1
        log.info("PD_ROUTER admission-hold %s: %s (%d ahead)", rec.get("session"), why or "behind earlier waiters",
                 ahead)
        outcome, decision = None, None
        try:
            hol = self.cfg.admission_hol_max_s
            while outcome is None:
                ev = self._adm_ev
                held_s = time.monotonic() - t_in
                first = self._adm_first() is w
                if not first and 0 <= hol <= held_s and self._adm_blocked(rec) is None:
                    first = True  # fits, and has waited behind a blocked head long enough: bounded bypass
                    w["bypass"] = True
                if first:
                    route, reason = decide()
                    if route != "tt" or "req" not in (rec.get("adaptive") or {}):
                        outcome, decision = "rerouted", (route, reason)
                        break
                    if self._adm_blocked(rec) is None:
                        outcome, decision = "admitted", (route, reason)
                        break
                left = self.cfg.admission_timeout_s - (time.monotonic() - t_in)
                if left <= 0:
                    outcome, decision = "timeout", decide()
                    break
                if request is not None:
                    try:
                        gone = await request.is_disconnected()
                    except Exception:  # noqa: BLE001 - a transport without disconnect support: never gone
                        gone = False
                    if gone:
                        outcome = "client-gone"
                        break
                wake = min(1.0, left) if hol < 0 or held_s >= hol else min(1.0, left, hol - held_s)
                try:
                    await asyncio.wait_for(ev.wait(), max(wake, 0.0))
                except asyncio.TimeoutError:
                    pass
        finally:
            self.adm_waiters.remove(w)
            self._adm_kick()  # the next waiter may go too
        self.adm_stats[outcome.replace("-", "_")] += 1
        rec["admission"] = {"outcome": outcome, "hold_s": round(time.monotonic() - t_in, 4), "reason": why,
                            "ahead": ahead, "order": self.cfg.admission_order}
        if w.get("bypass") and outcome == "admitted":
            self.adm_stats["bypassed"] += 1
            rec["admission"]["bypass"] = True
        if outcome == "client-gone":
            rec.update(route="abandoned", reason="client-gone in admission hold", status=499)
            self._finish(rec, t0, None, None)
            return JSONResponse({"error": {"message": "client went away", "type": "client_closed"}}, 499)
        return decision

    # ---- --rescue-lost-handoff ---------------------------------------------------------------------------------------
    def _rescue_entry(self, rec: dict, kv_params: dict | None, ids) -> dict | None:
        if (not self.cfg.rescue or kv_params is None or ids is None or rec.get("rescued")
                or not callable(getattr(self.probe, "status", None))):
            return None
        e = {"t_send": time.monotonic(), "go": asyncio.Event(), "first_byte": False, "kind": "rescue", "done": False,
             "hid": kv_params["tt_handoff"], "why": None}
        self.rescuing[id(rec)] = e
        self.rescue_stats["watched"] += 1
        t = asyncio.get_running_loop().create_task(self._rescue_watch(rec, e, len(ids)))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return e

    def _rescue_lost(self, rec: dict, e: dict, n: int, lost: dict) -> None:
        """The handoff of an RTX request with no byte yet is lost: rescue it to TT, or leave a short recompute local."""
        f = lost.get("failed") or {}
        hit = f.get("t_lo") if isinstance(f.get("t_lo"), int) else int(rec.get("prefix_tokens") or 0)
        local = max(0, n - hit)
        lost.update(local_recompute=local, at_s=round(time.monotonic() - e["t_send"], 3))
        self.rescue_stats["lost"] += 1
        limit = self.cfg.rtx_local_prefill_max
        local_max = min(self.cfg.rescue_local_max, limit) if limit else self.cfg.rescue_local_max
        if local <= local_max or not self.tt_ok():
            lost["action"] = "rtx-local" if local <= local_max else "rtx-local: tt-breaker"
            self.rescue_stats["left_local"] += 1
        else:
            lost["action"] = "tt-rescue"
            e["why"] = lost
            e["go"].set()
        rec["handoff_lost"] = lost
        log.warning("PD_ROUTER handoff-lost %s %s", e["hid"], json.dumps(lost))

    async def _rescue_watch(self, rec: dict, e: dict, n: int) -> None:
        """Poll the handoff's broker status (keepalive) until the request's first byte, its end, the handoff's import,
        or its loss."""
        seen = False
        while not (e["first_byte"] or e["done"] or e["go"].is_set()):
            st = await asyncio.to_thread(self.probe.status, e["hid"], True)
            if e["first_byte"] or e["done"]:
                return
            state = st.get("state")
            if st.get("failed") is not None:
                return self._rescue_lost(rec, e, n, {"state": state, "failed": st["failed"]})
            if state == "gone" or (state == "absent" and seen):
                return self._rescue_lost(rec, e, n, {"state": state if state == "gone" else "absent (broker restart?)"})
            if state == "consumed":
                return
            if state in ("writing", "ready", "claimed"):
                seen = True
            await asyncio.sleep(self.cfg.rescue_poll_s)

    def _retire_leg(self, rec: dict) -> None:
        """A request's RTX leg is abandoned for a re-dispatch under a new record (drain, rescue re-export): drop every
        piece of per-request state keyed by id(rec), since this record never reaches _finish."""
        self.inflight_rtx.pop(id(rec), None)
        self.apply_capacity()
        self.rtx_dec.pop(id(rec), None)
        self._unreserve(rec)
        w = self.rescuing.pop(id(rec), None)
        if w is not None:
            w["done"] = True

    def _redispatch_record(self, rec: dict) -> dict:
        rec2 = {k: rec[k] for k in ("ts", "kind", "client_model", "stream", "tokenize_s",
                                           "tokenize_error", "session", "handoff_attempted")
                if k in rec}
        tl = self._tl.pop(id(rec), None)
        if tl is not None:
            self._tl[id(rec2)] = dict(tl, chunks=[])
        return rec2

    async def _rescue_serve(self, kind: str, body: dict, rec: dict, t0: float, sess, ids, e: dict,
                            first_leg: dict) -> Response:
        """The RTX request was aborted before any byte. Default: serve the client's request on TT end to end
        (tt-rescue). With tt_last_resort: TT decodes it only under the last-resort rule (adaptive.last_resort);
        otherwise it is routed again through the P/D path (a fresh TT export, which hits TT's prefix tiers, and the
        admission hold until the RTX can take it), once: the new record carries rescued {first leg} and is never
        rescued again."""
        self._retire_leg(rec)
        e["done"] = True
        self.rescue_stats["rescued"] += 1
        now = time.monotonic()
        first = dict(first_leg, rtx_wait_s=round(now - e["t_send"], 3), at_s=round(now - t0, 3),
                     handoff_id=rec.get("handoff_id"))
        p = self.cfg.adaptive_params
        limit = self.cfg.rtx_local_prefill_max
        protected = limit and ((e.get("why") or {}).get("local_recompute", len(ids)) > limit)
        if p.tt_last_resort and not protected:
            lv, _ = self.live(id(rec))
            req = adaptive.Req(n=len(ids), out=self.out_est.expect(self._want_out(body)), tt_held=len(ids))
            route, why, _ = adaptive.choose("arrival", req, lv, p)
            first["decision"] = why
            if route != "tt-direct":
                self.rescue_stats["reexported"] = self.rescue_stats.get("reexported", 0) + 1
                self._drop_orphan(rec)  # the lost export: free whatever is left of it in the broker
                rec2 = self._redispatch_record(rec)
                rec2["rescued"] = dict(first, then="re-export")
                log.warning("PD_ROUTER rescue re-export %s after %.1f s on the RTX without a byte: %s",
                            rec.get("session"), now - e["t_send"], why)
                return await self._dispatch(kind, body, rec2, t0, sess, ids, self._drain_req.pop(id(rec), None))
        rec["rescued"] = dict(first, then="tt")
        for k in ("status", "usage", "stream_error", "rtx_error"):
            rec.pop(k, None)
        rec["route"], rec["reason"] = "tt-rescue", f"handoff lost: {first_leg.get('why')}"[:300]
        log.warning("PD_ROUTER tt-rescue %s after %.1f s on the RTX without a byte", rec.get("session"),
                    now - e["t_send"])
        rec.setdefault("adaptive", {"stage": None, "route": "tt-rescue", "reason": "rescue"})
        return await self._serve_tt_adaptive(kind, body, rec, t0, sess, ids, None)

    def forced_route(self, model) -> str | None:
        """"tt" / "nv" when the client's model names the onlyTT / onlyNV testing alias (case-insensitive), else None."""
        if not isinstance(model, str):
            return None
        m = model.strip().lower()
        if m and m == self.cfg.only_tt_model.lower():
            return "tt"
        if m and m == self.cfg.only_nv_model.lower():
            return "nv"
        return None

    def _local_prefill_blocked(self, ids) -> bool:
        limit = self.cfg.rtx_local_prefill_max
        return limit > 0 and (ids is None or len(ids) > limit)

    async def _protect_local_prefill(self, kind, body, rec, t0, ids) -> Response:
        rec["rtx_local_prefill_guard"] = {"limit": self.cfg.rtx_local_prefill_max,
                                          "prompt_tokens": None if ids is None else len(ids),
                                          "previous_route": rec.get("route"), "previous_reason": rec.get("reason")}
        tt_has_slot = not self.cfg.adaptive or len(self.tt_dec) < self.cfg.adaptive_params.tt_decode_cap
        if rec.get("forced") != "nv" and self.tt_ok() and tt_has_slot:
            rec.update(route="tt-serve", reason="rtx-local-prefill-guard")
            return await self._serve_tt(kind, {k: v for k, v in body.items() if k != "kv_transfer_params"}, rec, t0)
        rec.update(route="refused", reason="rtx-local-prefill-guard", status=503)
        self._finish(rec, t0, None, None)
        return JSONResponse({"error": {"message": "RTX local prefill exceeds the serving limit and TT routing is unavailable",
                                       "type": "server_error"}}, status_code=503)

    async def _to_rtx(self, kind: str, body: dict, rec: dict, t0: float, sess, ids, kv_params) -> Response:
        """Send the request to the RTX (with kv_params: import the TT export) and relay its answer."""
        if kv_params is None and self._local_prefill_blocked(ids):
            return await self._protect_local_prefill(kind, body, rec, t0, ids)
        out = dict(body)
        out["model"] = self.cfg.rtx_model
        if (out.get("stream") and (self.cfg.live_capacity or self.cfg.adaptive)
                and not (out.get("stream_options") or {}).get("include_usage")):
            out["stream_options"] = dict(out.get("stream_options") or {}, include_usage=True)  # for learn()
        if kv_params is not None:
            out["kv_transfer_params"] = kv_params
            if self.cfg.force_cold and "cache_salt" not in out:
                out["cache_salt"] = kv_params["tt_handoff"]
        path = "/v1/chat/completions" if kind == "chat" else "/v1/completions"
        if ids is not None:
            self.inflight_rtx[id(rec)] = len(ids)
        if self.cfg.adaptive:
            self.rtx_dec[id(rec)] = [len(ids or ()), self.out_est.expect(self._want_out(body)), time.monotonic(),
                                     None, 0, bool(out.get("stream"))]
        self._unreserve(rec)  # on the RTX now: rtx_dec carries its KV
        rescue = self._rescue_entry(rec, kv_params, ids)
        if rescue is not None:  # vLLM answers a non-streamed request's headers only at its end: race the send too
            lost, task = await self._race_drain(rescue, self._send(path, out, rec))
            if lost:
                return await self._rescue_serve(kind, body, rec, t0, sess, ids, rescue,
                                                {"why": (rescue["why"] or {}).get("state"), "leg": "send"})
            resp, t_send = task.result()
            if rescue["go"].is_set() and not (self.cfg.rtx_local_prefill_max and out.get("stream")):
                # A non-streamed answer won the race. Protected SSE headers alone carry no generated tokens.
                rescue["first_byte"] = True
                if isinstance(rec.get("handoff_lost"), dict):
                    rec["handoff_lost"]["action"] = "raced: the rtx answered first"
        else:
            resp, t_send = await self._send(path, out, rec)
        if (rescue is not None and resp is not None and resp.status_code >= 500 and not rescue["first_byte"]
                and len(ids) - int(rec.get("prefix_tokens") or 0) > self.cfg.rescue_local_max and self.tt_ok()):
            await resp.aclose()  # a plain retry would prefill the whole prompt locally
            rec["fallback"] = f"rtx-refused-handoff-{resp.status_code}"
            return await self._rescue_serve(kind, body, rec, t0, sess, ids, rescue,
                                            {"why": f"rtx-refused-handoff-{resp.status_code}", "leg": "status"})
        if resp is not None and resp.status_code != 200 and kv_params is not None:
            await resp.aclose()
            if rescue is not None:
                rescue["done"] = True
            rec["fallback"] = f"rtx-refused-handoff-{resp.status_code}"
            rec["route"], rec["reason"] = "rtx", "tt-fallback"
            out.pop("kv_transfer_params", None)
            if self._local_prefill_blocked(ids):
                self._retire_leg(rec)
                self._drop_orphan(rec)
                return await self._protect_local_prefill(kind, body, rec, t0, ids)
            resp, t_send = await self._send(path, out, rec)
        if resp is None:
            self._finish(rec, t0, None, None)
            return JSONResponse({"error": {"message": rec.get("rtx_error", "decode backend unreachable"),
                                           "type": "server_error"}}, 502)
        # Residency is recorded only once the RTX has produced a token for this prompt (an import or a local prefill
        # that worked); a failed or token-less request drops the session (traffic-bench 2026-11-01: a failed handoff
        # left the session "resident", so its next turns cold-prefilled 50-85k tokens on the RTX).
        hdrs = {"x-pd-route": rec["route"]}
        entry = self._drain_entry(rec, t_send) if resp.status_code == 200 and kv_params is None else None
        if (entry is None and rescue is not None and not rescue["done"] and not rescue["first_byte"]
                and resp.status_code == 200):
            entry = rescue
        if not out.get("stream") or resp.status_code != 200:
            if entry is not None:  # --tt-drain / --rescue-lost-handoff: nothing reached the client yet
                drained, task = await self._race_drain(entry, resp.aread())
                self.drainable.pop(id(rec), None)
                if drained:
                    await resp.aclose()
                    return await self._redispatch(entry, kind, body, rec, t0, sess, ids, t_send)
                entry["first_byte"] = True
                data = task.result()
            else:
                data = await resp.aread()
            await resp.aclose()
            self._tl_body(rec, data)
            t_first = time.monotonic()
            ok = False
            try:
                js = json.loads(data)
                rec["usage"] = js.get("usage")
                ok = resp.status_code == 200 and not js.get("error") and any(
                    _has_token({"choices": [c]}) or (c.get("message") or {}).get("content") or
                    (c.get("message") or {}).get("reasoning_content") or (c.get("message") or {}).get("tool_calls")
                    for c in js.get("choices") or [])
            except (ValueError, AttributeError):
                pass
            rec["status"] = resp.status_code
            self._residency(sess, ids, ok, rec)
            self._finish(rec, t0, t_send, t_first)
            ctype = resp.headers.get("content-type", "application/json")
            return Response(data, status_code=resp.status_code, media_type=ctype, headers=hdrs)
        rec["status"] = 200
        relay = (self._relay_drainable(resp, rec, t0, t_send, sess, ids, entry, kind, body) if entry is not None
                 else self._relay(resp, rec, t0, t_send, sess, ids))
        return StreamingResponse(relay, status_code=200,
                                 media_type=resp.headers.get("content-type", "text/event-stream"), headers=hdrs)

    # ---- --tt-drain: move RTX requests sent during a TT outage back to the P/D path -------------------------------
    def _drain_entry(self, rec: dict, t_send: float) -> dict | None:
        """Register an RTX request as drainable: --tt-drain, sent while the breaker was not closed, not an import,
        not forced onlyNV, tokenized, not drained before."""
        if (not self.cfg.tt_drain or self.breaker is None or self.breaker.allow or rec.get("forced")
                or rec.get("drained") or rec.get("prompt_tokens") is None):
            return None
        rec["drainable"] = True
        e = {"t_send": t_send, "go": asyncio.Event(), "first_byte": False}
        self.drainable[id(rec)] = e
        return e

    async def _race_drain(self, entry: dict, aw) -> tuple[bool, "asyncio.Future | None"]:
        """Run aw (the RTX's first SSE chunk, or its whole non-streamed answer) against the drain signal. (True, None):
        the signal won and aw was cancelled before it produced anything; (False, task): aw finished first (its result
        or exception is in task). A byte that arrives while the cancel is in flight wins: never drop RTX output."""
        task = asyncio.ensure_future(aw)
        go = asyncio.ensure_future(entry["go"].wait())
        try:
            await asyncio.wait({task, go}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:  # cancelled (client gone): leave nothing running
            task.cancel()
            go.cancel()
            raise
        go.cancel()
        if not task.done():
            task.cancel()
            await asyncio.wait({task})
            if task.cancelled():
                return True, None
            (self.rescue_stats if entry.get("kind") == "rescue" else self.drain_stats)["raced_first_byte"] += 1
        return False, task

    async def _redispatch(self, entry, kind, body, rec, t0, sess, ids, t_send) -> Response:
        if entry.get("kind") == "rescue":
            return await self._rescue_serve(kind, body, rec, t0, sess, ids, entry,
                                            {"why": (entry["why"] or {}).get("state"), "leg": "queued"})
        return await self._drain_redispatch(kind, body, rec, t0, sess, ids, t_send)

    async def _drain_redispatch(self, kind, body, rec, t0, sess, ids, t_send) -> Response:
        """The RTX request was aborted (upstream closed) before any byte: forget it and route again. The client sees
        one record and one answer; the record carries drained {first leg}."""
        self._retire_leg(rec)
        self.drain_stats["drained"] += 1
        now = time.monotonic()
        rec2 = {k: rec[k] for k in ("ts", "kind", "client_model", "stream", "tokenize_s",
                                           "tokenize_error", "session", "handoff_attempted")
                if k in rec}
        rec2["drained"] = {"route": rec.get("route"), "reason": rec.get("reason"), "fallback": rec.get("fallback"),
                           "rtx_wait_s": round(now - t_send, 3), "at_s": round(now - t0, 3),
                           "tt_breaker": rec.get("tt_breaker")}
        log.info("PD_ROUTER tt-drain moved %s after %.1f s without a first byte on the RTX", rec.get("session"),
                 now - t_send)
        tl = self._tl.pop(id(rec), None)
        if tl is not None:
            self._tl[id(rec2)] = dict(tl, chunks=[])
        return await self._dispatch(kind, body, rec2, t0, sess, ids, self._drain_req.pop(id(rec), None))

    async def _protected_rtx_prefix(self, ait, rec, entry, ids) -> tuple[bool, list[bytes]]:
        """Hold role-only SSE events so a reported failed import can move to TT before any token."""
        chunks, buf, size = [], b"", 0
        while size < 65536:
            drained, task = await self._race_drain(entry, ait.__anext__())
            if drained:
                return True, chunks
            try:
                chunk = task.result()
            except StopAsyncIteration:
                break
            chunks.append(chunk)
            size += len(chunk)
            buf, events = _sse_events(buf, chunk)
            if any(_has_token(event) for event in events):
                break
            if any(event.get("error") for event in events):
                # With vLLM's fail policy the engine may emit the error before the next broker poll.
                if not entry["go"].is_set() and "handoff_lost" not in rec:
                    state = await asyncio.to_thread(self.probe.status, entry["hid"], False)
                    if state.get("failed") is not None and "handoff_lost" not in rec:
                        self._rescue_lost(rec, entry, len(ids), {"state": state.get("state"), "failed": state["failed"]})
                return entry["go"].is_set(), chunks
        return False, chunks

    async def _relay_drainable(self, resp, rec, t0, t_send, sess, ids, entry, kind, body):
        """_relay, preceded by a wait for the RTX's first byte that a breaker close (drain_kick) may cut short: the
        RTX request is then aborted and the client's stream (headers sent, no body byte yet) carries the answer of the
        re-routed request instead."""
        ait = resp.aiter_raw().__aiter__()
        try:
            if self.cfg.rtx_local_prefill_max and entry.get("kind") == "rescue":
                drained, chunks = await self._protected_rtx_prefix(ait, rec, entry, ids)
            else:
                drained, task = await self._race_drain(entry, ait.__anext__())
                chunks = []
                if not drained:
                    try:
                        chunks.append(task.result())
                    except StopAsyncIteration:
                        pass
        except BaseException:
            self.drainable.pop(id(rec), None)
            await resp.aclose()
            self._residency(sess, ids, False, rec)
            self._finish(rec, t0, t_send, None)
            raise
        self.drainable.pop(id(rec), None)
        if drained:
            await resp.aclose()
            r2 = await self._redispatch(entry, kind, body, rec, t0, sess, ids, t_send)
            if isinstance(r2, StreamingResponse):
                it = r2.body_iterator
                try:
                    async for chunk in it:
                        yield chunk
                finally:
                    if hasattr(it, "aclose"):
                        await it.aclose()
            else:  # an error answer (the headers already said 200 + SSE): pass it as an SSE error event
                yield b"data: " + bytes(r2.body).strip() + b"\n\n"
            return
        entry["first_byte"] = True

        async def rest():
            for chunk in chunks:
                yield chunk
            async for c in ait:
                yield c

        relay = self._relay(resp, rec, t0, t_send, sess, ids, ait=rest())
        try:
            async for chunk in relay:
                yield chunk
        finally:
            await relay.aclose()

    async def _serve_tt(self, kind: str, body: dict, rec: dict, t0: float, hdr: str = "tt-serve") -> Response:
        """overflow_tt / tt_only / onlyTT: the whole request (prefill and decode) on TT."""
        self._unreserve(rec)
        out = dict(body)
        out["model"] = self.cfg.tt_model
        path = "/v1/chat/completions" if kind == "chat" else "/v1/completions"
        if self.cfg.adaptive:
            self.tt_dec.add(id(rec))
            self.tt_pre.add(id(rec))
        resp, t_send = await self._send(path, out, rec, base=self.cfg.tt_url)
        if resp is None:
            self._finish(rec, t0, None, None)
            return JSONResponse({"error": {"message": rec.get("rtx_error", "TT unreachable"), "type": "server_error"}},
                                502)
        hdrs = {"x-pd-route": hdr}
        if not out.get("stream") or resp.status_code != 200:
            data = await resp.aread()
            await resp.aclose()
            self._tl_body(rec, data)
            try:
                rec["usage"] = json.loads(data).get("usage")
            except ValueError:
                pass
            rec["status"] = resp.status_code
            if self.cfg.adaptive:
                self._tt_nonstream_done(rec, t_send)
            self._finish(rec, t0, t_send, time.monotonic())
            return Response(data, status_code=resp.status_code,
                            media_type=resp.headers.get("content-type", "application/json"), headers=hdrs)
        rec["status"] = 200
        return StreamingResponse(self._relay(resp, rec, t0, t_send), status_code=200,
                                 media_type=resp.headers.get("content-type", "text/event-stream"), headers=hdrs)

    def _tt_nonstream_done(self, rec: dict, t_send: float) -> None:
        """A non-streamed TT answer: its prefill end is unknown; count send .. min(answer, predicted prefill end)."""
        p = self.cfg.adaptive_params
        now = time.monotonic()
        self._on_first_token(rec, t_send, min(now, t_send + p.tt_overhead_s + (rec.get("prompt_tokens") or 0)
                                              / p.tt_pp_tok_s))

    async def _serve_tt_adaptive(self, kind: str, body: dict, rec: dict, t0: float, sess, ids,
                                 kv_params: dict | None) -> Response:
        """tt-direct / tt-resubmit: the client's request (prefill and decode) on TT, without kv_transfer_params.

        Any TT failure before the first byte reaches the client (connect error, non-200, an SSE error event or a stream
        that breaks before its first token) falls back to the RTX: plain for tt-direct, importing the export
        (kv_params, still in the broker) for tt-resubmit. On success a tt-resubmit's export is dropped in the broker."""
        route = rec["route"]
        key = id(rec)
        self._unreserve(rec)
        out = dict(body)
        out["model"] = self.cfg.tt_model
        stream = bool(out.get("stream"))
        if stream and not (out.get("stream_options") or {}).get("include_usage"):
            out["stream_options"] = dict(out.get("stream_options") or {}, include_usage=True)  # for the out estimator
        path = "/v1/chat/completions" if kind == "chat" else "/v1/completions"
        self.tt_dec.add(key)
        self.tt_pre.add(key)
        resp, t_send = await self._send(path, out, rec, base=self.cfg.tt_url)
        fail, data, pre, t_first, ait = None, b"", None, None, None
        if resp is None:
            fail = "tt-request: " + rec.pop("rtx_error", "?")
        elif resp.status_code != 200:
            data = await resp.aread()
            await resp.aclose()
            fail = f"tt-status-{resp.status_code}: {data[:200].decode(errors='replace')}"
        elif not stream:
            data = await resp.aread()
            await resp.aclose()
            try:
                js = json.loads(data)
                ok = not js.get("error") and any(
                    _has_token({"choices": [c]}) or (c.get("message") or {}).get("content") or
                    (c.get("message") or {}).get("reasoning_content") or (c.get("message") or {}).get("tool_calls")
                    for c in js.get("choices") or [])
                if ok:
                    rec["usage"] = js.get("usage")
                else:
                    fail = f"tt-answer: {str(js.get('error') or 'no token')[:200]}"
            except (ValueError, AttributeError) as e:
                fail = f"tt-answer: {type(e).__name__}"
        else:  # hold the stream until TT's first token (or an error / its end) before the client sees a byte
            chunks, buf = [], b""
            ait = resp.aiter_raw().__aiter__()
            try:
                while t_first is None and fail is None:
                    try:
                        chunk = await ait.__anext__()
                    except StopAsyncIteration:
                        break
                    chunks.append(chunk)
                    buf, evs = _sse_events(buf, chunk)
                    for ev in evs:
                        if ev.get("error"):
                            fail = f"tt-stream-error: {str(ev['error'])[:200]}"
                            break
                        if ev.get("usage"):
                            rec["usage"] = ev["usage"]
                        if _has_token(ev):
                            t_first = time.monotonic()
                            break
            except httpx.HTTPError as e:
                fail = f"tt-stream: {type(e).__name__}: {e}"[:300]
            if fail is not None:
                await resp.aclose()
            pre = (chunks, buf)
        if fail is not None:
            self.tt_dec.discard(key)
            self.tt_pre.discard(key)
            self.adaptive_fallbacks += 1
            rec.pop("usage", None)
            rec["fallback"] = fail[:300]
            rec["adaptive"]["fallback"] = rec["fallback"]
            rec["route"], rec["reason"] = "rtx", f"{route}-fallback"
            return await self._to_rtx(kind, body, rec, t0, sess, ids, kv_params)
        if route == "tt-resubmit":
            self._drop_export(rec)
        self._tt_hold(sess, ids)
        hdrs = {"x-pd-route": route}
        rec["status"] = 200
        if not stream:
            self._tl_body(rec, data)
            self._tt_nonstream_done(rec, t_send)
            self._finish(rec, t0, t_send, time.monotonic())
            return Response(data, status_code=200, media_type=resp.headers.get("content-type", "application/json"),
                            headers=hdrs)
        if t_first is not None:
            self._on_first_token(rec, t_send, t_first)
        # sess/ids not passed: a TT-decoded turn is not resident on the RTX (the tracker keeps its older entry)
        return StreamingResponse(self._relay(resp, rec, t0, t_send, pre=pre, t_first=t_first, ait=ait),
                                 status_code=200, media_type=resp.headers.get("content-type", "text/event-stream"),
                                 headers=hdrs)

    async def _send(self, path: str, out: dict, rec: dict, base: str | None = None):
        t = time.monotonic()
        try:
            req = self.http.build_request("POST", (base or self.cfg.rtx_url).rstrip("/") + path, json=out)
            return await self.http.send(req, stream=True), t
        except httpx.HTTPError as e:
            rec["rtx_error"] = f"{type(e).__name__}: {e}"[:200]
            return None, t

    def _residency(self, sess, ids, ok: bool, rec: dict) -> None:
        self.learn(rec)
        if ids is None or sess is None:
            return
        if ok:
            self.tracker.update(sess, ids)
        else:
            self.tracker.forget(sess)
            rec["tracker"] = "forgot"

    async def _relay(self, resp: httpx.Response, rec: dict, t0: float, t_send: float, sess=None, ids=None,
                     pre: tuple | None = None, t_first: float | None = None, ait=None):
        """Pass the SSE stream through byte for byte. pre = (chunks already read and parsed, their unparsed tail),
        ait = the stream's iterator they were read from (adaptive TT routes hold the stream until the first token)."""
        buf = b""
        adapt = self.cfg.adaptive
        e_rtx = self.rtx_dec.get(id(rec)) if adapt else None
        e_tt = None
        if adapt and self.cfg.adaptive_params.overflow_policy == "cost" and id(rec) in self.tt_dec:
            e_tt = self.tt_streams.setdefault(id(rec), [t_first, 0])
        tl = self._tl.get(id(rec))
        tlc = tl["chunks"] if tl is not None else None
        if tlc is not None:
            tlc.clear()  # a stream replaces whatever an earlier (fallen-back) leg left
        try:
            if pre is not None:
                for chunk in pre[0]:
                    if tlc is not None:
                        tlc.append(chunk)
                    yield chunk
                buf = pre[1]
            async for chunk in (ait if ait is not None else resp.aiter_raw()):
                if tlc is not None:
                    tlc.append(chunk)
                yield chunk
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    try:
                        ev = json.loads(payload)
                    except ValueError:
                        continue
                    if ev.get("error"):
                        rec["stream_error"] = str(ev["error"])[:200]
                    if ev.get("usage"):
                        rec["usage"] = ev["usage"]
                    if t_first is None and _has_token(ev):
                        t_first = time.monotonic()
                        if adapt:
                            self._on_first_token(rec, t_send, t_first)
                    if e_rtx is not None and _has_token(ev):
                        e_rtx[4] += 1
                    if e_tt is not None and _has_token(ev):
                        e_tt[0] = e_tt[0] or t_first
                        e_tt[1] += 1
        except httpx.HTTPError as e:
            rec["stream_error"] = f"{type(e).__name__}: {e}"[:200]
        finally:
            await resp.aclose()
            self._residency(sess, ids, t_first is not None and "stream_error" not in rec, rec)
            self._finish(rec, t0, t_send, t_first)

    TT_ROUTES = ("tt-direct", "tt-resubmit", "tt-serve", "tt-rescue")

    def _remaining(self, expected: int, done: int) -> int:
        """Remaining output tokens of an RTX request that has produced `done`. "live": expected - done, so a request
        that outlived the expectation looks finished and the router sees phantom free slots (pdsim, 2026-11-06).
        "cond" (default): the mean of recently finished outputs longer than `done`, minus `done`."""
        if self.cfg.adaptive_rem_model == "live":
            return max(0, int(expected - done))
        longer = [o for o in self.obs_out if o > done]
        if len(longer) >= 3:
            return int(sum(longer) / len(longer)) - done
        return max(int(expected - done), int(0.5 * self.out_est.mean))

    def _adaptive_finish(self, rec: dict) -> None:
        key = id(rec)
        self.tt_dec.discard(key)
        self.tt_pre.discard(key)
        e = self.rtx_dec.pop(key, None)
        self.tt_streams.pop(key, None)
        route = rec.get("route")
        ok = rec.get("status") == 200 and "stream_error" not in rec
        ct = (rec.get("usage") or {}).get("completion_tokens")
        if ok:
            self.out_est.observe(ct)
            if isinstance(ct, int) and ct > 0:
                self.obs_out.append(ct)
                del self.obs_out[:-256]
                if e is not None and e[5] and e[4] > 0:
                    self.tok_per_event += 0.1 * (ct / e[4] - self.tok_per_event)
        sess = rec.get("session")
        if sess is not None and ok and route not in (None, "refused"):
            self.last_side.pop(sess, None)
            self.last_side[sess] = "tt" if route in self.TT_ROUTES else "rtx"
            while len(self.last_side) > 4096:
                self.last_side.popitem(last=False)
        if "adaptive" not in rec:
            rec["adaptive"] = {"stage": None, "route": route, "reason": "not-decided"}
        rec["adaptive"]["out_estimate"] = round(self.out_est.mean, 1)

    def _finish(self, rec: dict, t0: float, t_send: float | None, t_first: float | None) -> None:
        now = time.monotonic()
        if self.inflight_rtx.pop(id(rec), None) is not None:
            self.apply_capacity()
        if self.cfg.adaptive:
            self._adaptive_finish(rec)
        if t_first is not None:
            rec["ttft_s"] = round(t_first - t0, 4)
            if t_send is not None:
                rec["rtx_first_token_s"] = round(t_first - t_send, 4)
        rec["total_s"] = round(now - t0, 4)
        rec["import_s"] = None  # in the RTX log only (TT_HANDOFF ... imported N tokens in X s)
        if self.breaker is not None:
            rec.setdefault("tt_breaker", self.breaker.snapshot())
        self._drain_req.pop(id(rec), None)
        w = self.rescuing.pop(id(rec), None)
        if w is not None:
            w["done"] = True
        self.rtx_reserved.pop(id(rec), None)
        if self.cfg.admission_hold:
            self._adm_kick()
        self.counts[rec.get("route", "?")] = self.counts.get(rec.get("route", "?"), 0) + 1
        if rec.get("handoff_attempted") and ((rec.get("status") or 0) >= 500 or rec.get("stream_error")):
            self.handoff_request_failures += 1
        self._drop_orphan(rec)
        line = json.dumps(rec, sort_keys=True)
        log.info("PD_ROUTER %s", line)
        if self._logf:
            self._logf.write(line + "\n")
            self._logf.flush()
        if self.token_log is not None:
            self._tl_submit(rec)

    def _tl_body(self, rec: dict, data: bytes) -> None:
        """--token-log: a non-streamed answer's body (replaces an earlier fallen-back leg's)."""
        tl = self._tl.get(id(rec))
        if tl is not None:
            tl["chunks"] = [data]
            tl["stream"] = False

    def _tl_submit(self, rec: dict) -> None:
        """--token-log: hand the finished request to the writer thread. Never raises."""
        try:
            tl = self._tl.pop(id(rec), None)
            if tl is None:
                return
            self.token_log.submit({"ts": rec.get("ts"), "t": time.time(), "session": rec.get("session"),
                                   "route": rec.get("route"), "kind": rec.get("kind"), "status": rec.get("status"),
                                   "usage": rec.get("usage"), "ids": tl["ids"], "chunks": tl["chunks"],
                                   "stream": tl["stream"]})
        except Exception as e:  # noqa: BLE001 - logging is best effort
            self.token_log._err(e)


def _sse_events(buf: bytes, chunk: bytes) -> tuple[bytes, list[dict]]:
    """(unparsed tail, the JSON events of the complete `data:` lines) of buf + chunk."""
    buf += chunk
    evs = []
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            evs.append(json.loads(payload))
        except ValueError:
            continue
    return buf, evs


def _has_token(ev: dict) -> bool:
    for ch in ev.get("choices") or []:
        if ch.get("text"):
            return True
        d = ch.get("delta") or {}
        if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
            return True
    return False


# ------------------------------------------------------------------------------------------------------------------
def build_app(router: Router) -> Starlette:
    async def chat(request: Request):
        return await router.handle("chat", request)

    async def completions(request: Request):
        return await router.handle("completion", request)

    def be_url() -> str:  # the backend that answers /v1/models, /tokenize, /health: TT in tt_only (rollback) mode
        return (router.cfg.tt_url if router.cfg.tt_only else router.cfg.rtx_url).rstrip("/")

    async def models(request: Request):
        mml = None
        try:
            r = await router.http.get(be_url() + "/v1/models", timeout=10)
            mml = (r.json().get("data") or [{}])[0].get("max_model_len")
        except (httpx.HTTPError, ValueError, IndexError, AttributeError):
            pass
        names = list(dict.fromkeys([*router.cfg.public_models, router.cfg.rtx_model,
                                    *(n for n in (router.cfg.only_tt_model, router.cfg.only_nv_model) if n)]))
        return JSONResponse({"object": "list", "data": [
            {"id": n, "object": "model", "owned_by": "pd-router", "max_model_len": mml} for n in names]})

    async def tokenize(request: Request):
        """Passthrough to the RTX server's /tokenize (bench clients size their prompts with it)."""
        body = await request.body()
        base = be_url()
        try:  # clients name the public model (the Bifrost shim: qwen3.8-27b-tt); the RTX only knows its own aliases
            j = json.loads(body)
            if isinstance(j, dict) and "model" in j:
                forced = router.forced_route(j["model"])  # onlyTT -> TT, onlyNV -> the RTX, else as the mode says
                to_tt = forced == "tt" or (forced is None and router.cfg.tt_only)
                base = (router.cfg.tt_url if to_tt else router.cfg.rtx_url).rstrip("/")
                body = json.dumps(dict(j, model=router.cfg.tt_model if to_tt else router.cfg.rtx_model)).encode()
        except ValueError:
            pass
        try:
            r = await router.http.post(base + "/tokenize", content=body,
                                       headers={"content-type": "application/json"}, timeout=180)
        except httpx.HTTPError as e:
            return JSONResponse({"error": str(e)[:200]}, 502)
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    async def fill(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "bad json"}, status_code=400)
        # The connector gives up after its fill_timeout_s and recomputes locally; a fill it abandoned must leave the TT
        # gate queue (or abort its TT prefill) instead of spending TT time when TT is the bottleneck.
        task = asyncio.ensure_future(router.fill_passthrough(body))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.5)
                if not task.done() and await request.is_disconnected():
                    task.cancel()
                    log.info("PD_ROUTER fill abandoned by its caller: cancelled")
                    return JSONResponse({"error": "caller gone"}, status_code=499)
            r = task.result()
        except httpx.HTTPError as e:
            return JSONResponse({"error": f"TT: {type(e).__name__}: {e}"[:300]}, status_code=502)
        finally:
            if not task.done():
                task.cancel()
        if r is None:
            return JSONResponse({"error": "not a pd_export body"}, status_code=400)
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    async def health(request: Request):
        try:
            r = await router.http.get(be_url() + "/health", timeout=5)
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        js = {"tt" if router.cfg.tt_only else "rtx": ok}
        if router.breaker is not None:  # informational: the router serves while TT is down
            js["tt_breaker"] = router.breaker.snapshot()
        return JSONResponse(js, status_code=200 if ok else 503)

    def tt_hold_state() -> dict:
        b = router.breaker
        return {"held": b.held, "tt_breaker": b.stats() | b.snapshot(),
                "tt_inflight": {"decoding": len(router.tt_dec), "exports": len(router.tt_exports),
                                "gate_inflight": router.tt_gate.inflight, "gate_queued": router.tt_gate.queued,
                                "total": len(router.tt_dec | router.tt_exports)}}  # tt_exports counts gate-queued ones

    async def tt_hold(request: Request):
        """GET: the hold and the TT requests this router has in flight. POST {"hold": bool, "reason": str, "ttl_s":
        float}: place (TTL capped at tt_hold_max_s) or release a hold; only from a tt_hold_allow address."""
        if router.breaker is None:
            return JSONResponse({"error": "tt-hold needs --tt-breaker"}, status_code=409)
        if request.method == "POST":
            peer = request.client.host if request.client else None
            if peer not in router.cfg.tt_hold_allow:
                return JSONResponse({"error": f"tt-hold not allowed from {peer}"}, status_code=403)
            try:
                body = await request.json()
                hold = body["hold"]
                if not isinstance(hold, bool):
                    raise TypeError("hold must be a bool")
                reason = str(body.get("reason") or peer)[:200]
                ttl = min(float(body.get("ttl_s", 1800.0)), router.cfg.tt_hold_max_s)
                if not ttl > 0:
                    raise ValueError("ttl_s must be positive")
            except Exception as e:  # noqa: BLE001 - any malformed body is the caller's error
                return JSONResponse({"error": f"bad tt-hold body: {type(e).__name__}: {e}"[:300]}, status_code=400)
            if hold:
                router.breaker.hold(f"{reason} ({peer})", ttl)
            else:
                router.breaker.release()
        return JSONResponse(tt_hold_state())

    async def stats(request: Request):
        c = router.cfg
        return JSONResponse({"routes": router.counts, "tracker": router.tracker.stats(),
                             "threshold": c.threshold, "tt_handoff": c.tt_handoff, "trust": router.trust,
                             "rtx_pool": router.rtx_pool, "rtx_usage": router.rtx_usage,
                             "tt_sessions": len(router.tt_sessions),
                             "handoff_request_failures": router.handoff_request_failures,
                             "tt_gate": {"limit": router.tt_gate.limit, "policy": router.tt_gate.policy,
                                         "inflight": router.tt_gate.inflight, "queued": router.tt_gate.queued},
                             **({"adaptive": router.adaptive_stats()} if c.adaptive else {}),
                             **({"tt_breaker": router.breaker.stats()} if router.breaker is not None else {}),
                             **({"tt_drain": {**router.drain_stats, "pending": len(router.drainable)}}
                                if c.tt_drain else {}),
                             **({"rescue": {**router.rescue_stats, "watching": len(router.rescuing)}}
                                if c.rescue else {}),
                             **({"admission": {**router.adm_stats, "waiting": len(router.adm_waiters),
                                               "reserved": len(router.rtx_reserved)}}
                                if c.admission_hold else {}),
                             **({"token_log": router.token_log.stats()} if router.token_log is not None else {}),
                             **({"kv_events": {**router.kv_sub.stats, "index": router.kv_index.snapshot()}}
                                if router.kv_sub is not None and router.kv_index is not None else {})})

    @contextlib.asynccontextmanager
    async def lifespan(app):
        router.start()
        yield
        await router.close()

    return Starlette(lifespan=lifespan, routes=[
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/v1/completions", completions, methods=["POST"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/tokenize", tokenize, methods=["POST"]),
        Route("/pd/fill/v1/completions", fill, methods=["POST"]),
        Route("/health", health, methods=["GET"]),
        Route("/router/stats", stats, methods=["GET"]),
        Route("/router/tt-hold", tt_hold, methods=["GET", "POST"]),
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = RouterConfig()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--keep-alive-s", type=float, default=75.0,
                   help="HTTP keep-alive of the router's server (uvicorn default 5 s; above the gateway's idle reuse)")
    ap.add_argument("--tokenizer", required=True, help="HF snapshot dir of the decode model (tokenizer + template)")
    ap.add_argument("--rtx-url", default=d.rtx_url)
    ap.add_argument("--visual-tt-url", help="Staging TT endpoint with visual N-1 export enabled")
    ap.add_argument("--visual-rtx-url", help="Staging RTX endpoint with visual import enabled")
    ap.add_argument("--vision-tt-direct", action="store_true",
                    help="Serve image/video chat requests end to end on TT (an arm with a multimodal budget); 503 "
                         "while the TT breaker is open or held")
    ap.add_argument("--vision-pd", action="store_true",
                    help="Split image/video chat between the production TT (visual N-1 prefill) and RTX (visual "
                         "import decode); needs --broker. Failures before the first byte fall back to "
                         "--vision-tt-direct when set")
    ap.add_argument("--vision-pd-max-inflight", type=int, default=d.vision_pd_max_inflight,
                    help="Concurrent --vision-pd splits; a request that finds none free falls back, never waits")
    ap.add_argument("--vision-pd-tt-size", type=int, default=d.vision_pd_tt_size,
                    help="TT admission size (tokens) of a --vision-pd prefill, the SJF estimate of the TT gate")
    ap.add_argument("--vision-split-max-media", type=int, default=d.vision_split_max_media,
                    help="Media parts the split vision route (staged or --vision-pd) takes per request; above 1 they "
                         "must all be images (an MP4 travels alone). The TT arm and the RTX decode must accept as "
                         "many images per prompt")
    ap.add_argument("--vision-pd-tt-size-per-media", type=int, default=d.vision_pd_tt_size_per_media,
                    help="TT admission size added per media part after the first (a 640x640 image is ~402 tokens)")
    ap.add_argument("--vision-max-media-bytes", type=int, default=d.vision_max_media_bytes,
                    help="Total inline media bytes a chat request on a vision route may carry; above it 400 before "
                         "any TT work (0 = no cap)")
    ap.add_argument("--rtx-model", default=d.rtx_model)
    ap.add_argument("--tt-url", default=d.tt_url)
    ap.add_argument("--fill-url", default=d.fill_url,
                    help="URL the RTX connector posts delta fill exports to; the router's own /pd/fill queues them "
                         "through the TT gate ('' = TT directly)")
    ap.add_argument("--tt-model", default=d.tt_model)
    ap.add_argument("--public-model", action="append", default=None)
    ap.add_argument("--threshold", type=int, default=d.threshold)
    ap.add_argument("--tt-handoff", action="store_true", help="enable the TT prefill → decode handoff path")
    ap.add_argument("--handoff-target", default=d.handoff_target, help="host:port of the decode host broker/receiver")
    ap.add_argument("--broker", default=None, help="abstract socket name of the local broker (router on decode host)")
    ap.add_argument("--handoff-wait-s", type=float, default=d.handoff_wait_s)
    ap.add_argument("--handoff-mode", choices=("ckpt", "n1", "boundary"), default=d.handoff_mode,
                    help="ckpt: TT prefills up to the RTX's GDN checkpoint (follow-up turns hit the RTX prefix cache); "
                         "n1: TT prefills N-1 tokens; boundary: TT stops at the last 2048 boundary below N-1")
    ap.add_argument("--rtx-ckpt-block", type=int, default=d.rtx_ckpt_block,
                    help="the RTX hybrid block size (vLLM align mode) that sets the checkpoint position")
    ap.add_argument("--delta-margin", type=int, default=d.delta_margin,
                    help="--export-prefix delta: tokens backed off the RTX GPU LCP before the 2048 floor of the TT "
                         "export start (default: --rtx-ckpt-block, 832). 2144 = 2 RTX K8/V4 blocks: no connector fill "
                         "export in the 2026-11-13 replay (832: 38%% of handoffs)")
    ap.add_argument("--export-prefix", choices=policy.EXPORT_PREFIX_MODES, default=d.export_prefix,
                    help="TT export prefix_tokens: held (today), session (held only for the session's own "
                         "prefix), full (always 0: the connector never refuses), delta (what the RTX GPU pool holds "
                         "of any session, attention-only hit + connector fill on a miss; needs the connector's "
                         "divergent_hits and fill_allow)")
    ap.add_argument("--rtx-local-prefill-max", type=int, default=d.rtx_local_prefill_max,
                    help="maximum prompt tokens for router requests without a trusted RTX handoff (0 = off). "
                         "Larger or untokenized requests go to TT if available, otherwise return 503.")
    ap.add_argument("--rtx-local-delta", type=int, default=d.rtx_local_delta,
                    help="the RTX prefills a session's new suffix of at most this many tokens itself (0 = off)")
    ap.add_argument("--tt-max-inflight", type=int, default=d.tt_max_inflight,
                    help="router-side TT admission gate, max TT prefills in flight (0 = off)")
    ap.add_argument("--tt-queue", choices=("fifo", "sjf"), default=d.tt_queue,
                    help="with --tt-max-inflight: order of the held TT prefills (sjf = fewest export tokens first)")
    ap.add_argument("--rtx-overflow-small", type=int, default=d.rtx_overflow_small,
                    help="TT-queue overflow: uncached spans of at most this many tokens go to RTX local prefill while "
                         "the TT backlog is >= --rtx-overflow-wait-s and makes TT slower than the RTX estimate (0 = off)")
    ap.add_argument("--rtx-overflow-wait-s", type=float, default=d.rtx_overflow_wait_s,
                    help="with --rtx-overflow-small: minimum TT backlog in seconds before a small request overflows")
    ap.add_argument("--tt-queue-max-wait-s", type=float, default=d.tt_queue_max_wait_s,
                    help="sjf aging: a TT prefill held this long goes next")
    ap.add_argument("--rtx-min-tail", type=int, default=d.rtx_min_tail,
                    help="boundary mode: the RTX prefills at least this many trailing tokens (the MTP window)")
    ap.add_argument("--tt-only", action="store_true",
                    help="rollback mode: serve everything TT end to end (tt-serve), no export, no RTX")
    ap.add_argument("--only-tt-model", default=d.only_tt_model,
                    help="testing alias (case-insensitive): a request naming it is served TT end to end ('' = off)")
    ap.add_argument("--only-nv-model", default=d.only_nv_model,
                    help="testing alias (case-insensitive): a request naming it goes to the RTX only, no TT ('' = off)")
    ap.add_argument("--force-cold", action="store_true",
                    help="gates only: held=0 and a fresh RTX cache_salt per handed-off request (complete handoffs)")
    ap.add_argument("--overlap", action="store_true",
                    help="use a complete handoff as soon as the broker has it, without waiting for TT's answer")
    ap.add_argument("--tt-mtp-kv", action="store_true",
                    help="round 3: ask TT for the MTP draft layer's KV (wire v1.1 MTP_KV) with next_token = ids[n]")
    ap.add_argument("--allow-prompt-logprobs", action="store_true",
                    help="pass prompt_logprobs / echo+logprobs through (default: refuse with 400, prompt_guard.py)")
    ap.add_argument("--rtx-block", type=int, default=d.rtx_block)
    ap.add_argument("--rtx-capacity", type=int, default=d.rtx_capacity)
    ap.add_argument("--no-live-capacity", action="store_true",
                    help="use the constant --rtx-capacity instead of the RTX /metrics + cached-token feedback")
    ap.add_argument("--rtx-host-tokens", type=int, default=d.rtx_host_tokens,
                    help="RTX host KV tier size in tokens (HOSTTIER_GIB=32: 1186 chunks x 832 = 986752)")
    ap.add_argument("--overflow-tt", action="store_true",
                    help="serve sessions the RTX cannot hold end to end on TT (sticky); see --overflow-usage")
    ap.add_argument("--overflow-usage", type=float, default=d.overflow_usage)
    ap.add_argument("--rtx-max-model-len", type=int, default=d.rtx_max_model_len,
                    help="prompt + max_tokens above this goes to TT end to end (0 = off)")
    ap.add_argument("--overflow-backlog-s", type=float, default=d.overflow_backlog_s,
                    help="with --overflow-tt --link-aware: serve on TT once the predicted handoff wait reaches this (s)")
    ap.add_argument("--sticky-release-s", type=float, default=d.sticky_release_s,
                    help="a TT-only session returns to normal routing once the handoff backlog is <= this (s)")
    ap.add_argument("--link-aware", action="store_true",
                    help="route a TT-bound request to the RTX (or, with --overflow-tt, TT end to end) when the 1 GbE "
                         "handoff backlog makes the handoff slower than the alternative")
    ap.add_argument("--link-mbs", type=float, default=costmodel.CostParams().link_mbs,
                    help="handoff wire rate in MB/s (1e6 B) for the cost model and the link backlog: 117 = 1 GbE "
                         "measured; 40 GbE: measure it on the link")
    dp = adaptive.AdaptiveParams()
    ap.add_argument("--adaptive", action="store_true",
                    help="decide where each request decodes (TT prefills; RTX by default, TT itself when the RTX "
                         "is saturated and TT has no prefill queued): routes tt-direct / tt-resubmit (adaptive.py)")
    ap.add_argument("--tt-decode-cap", type=int, default=dp.tt_decode_cap,
                    help="with --adaptive: at most this many requests decoding on TT at once")
    ap.add_argument("--adaptive-margin-in", type=float, default=dp.margin_in,
                    help="with --adaptive: TT takes a request when its predicted TTLT < this x the RTX's")
    ap.add_argument("--adaptive-margin-stay", type=float, default=dp.margin_stay,
                    help="with --adaptive: ... or < this x the RTX's for a session whose previous turn decoded on TT")
    ap.add_argument("--adaptive-out-default", type=int, default=dp.default_out_tokens,
                    help="with --adaptive: expected output tokens before any request has finished")
    ap.add_argument("--adaptive-rem-model", choices=("cond", "live"), default="cond",
                    help="remaining-output estimate of RTX requests (cond: mean of longer finished outputs - done)")
    ap.add_argument("--adaptive-rtx-max-seqs", type=int, default=dp.rtx_max_seqs,
                    help="with --adaptive: the RTX engine's --max-num-seqs")
    ap.add_argument("--adaptive-rtx-busy-seqs", type=int, default=dp.rtx_busy_seqs,
                    help="with --adaptive: RTX running+waiting at which TT decode is considered (0 = --adaptive-rtx-max-seqs)")
    ap.add_argument("--adaptive-rtx-tg", default="",
                    help="with --adaptive: B:tg4k/tg32k[,...] merged into the RTX TG/user table (adaptive.RTX_TG), "
                         "e.g. 12:80/56,16:62/45 once --max-num-seqs > 8")
    ap.add_argument("--adaptive-stall-guard", action="store_true",
                    help="with --adaptive: TT decodes only if the median largest TT prefill expected to land "
                         "during the decode (and the request's own prefill, when TT already decodes) is <= "
                         "--adaptive-stall-max-s")
    ap.add_argument("--adaptive-stall-max-s", type=float, default=dp.stall_max_s)
    ap.add_argument("--adaptive-kv-committed", action="store_true",
                    help="with --adaptive: RTX free KV is also bounded by pool - (ctx + remaining) of every request the "
                         "router has on the RTX, running or waiting (incident 2026-11-16)")
    ap.add_argument("--adaptive-kv-overflow-tt", action="store_true",
                    help="with --adaptive: a request that does not fit the RTX's free KV now decodes on TT (under "
                         "--tt-decode-cap) even with a TT prefill queued (incident 2026-11-16)")
    ap.add_argument("--adaptive-slot-wait-model", choices=("table", "queue"), default=dp.slot_wait_model,
                    help="with --adaptive: RTX admission wait estimate. table (default): as before; queue: simulate the "
                         "RTX's FCFS queue (the router's requests without a first token are queued ahead, each needing "
                         "its ctx + out of KV) at the observed RTX TG/user (incident 2026-11-16)")
    ap.add_argument("--adaptive-overflow-policy", choices=("tt", "cost"), default=dp.overflow_policy,
                    help="with --adaptive-kv-overflow-tt: tt (default) = a request that does not fit the RTX KV decodes "
                         "on TT whenever TT has a slot; cost = only if TT's TG/user (observed, else table x (1 - TT "
                         "prefill duty)) >= --adaptive-tt-tg-floor and its TTLT beats waiting for the RTX")
    ap.add_argument("--adaptive-tt-tg-floor", type=float, default=dp.tt_tg_floor,
                    help="with --adaptive-overflow-policy cost or --adaptive-tt-last-resort: minimum TT TG tok/s/user for "
                         "a TT decode (default 30, owner 2026-11-16; 0 = off)")
    ap.add_argument("--adaptive-tt-last-resort", action="store_true",
                    help="with --adaptive: TT decodes (tt-direct, tt-resubmit, overflow, rescue) only when the RTX "
                         "cannot admit the request now AND its queue is long (--adaptive-rtx-queue-wait-min-s / "
                         "--adaptive-rtx-queue-min) AND TT's TG >= the floor and TTLT beat the RTX's; else the RTX "
                         "route (use with --adaptive-admission-hold)")
    ap.add_argument("--adaptive-rtx-queue-wait-min-s", type=float, default=dp.rtx_queue_wait_min_s,
                    help="with --adaptive-tt-last-resort: predicted RTX slot wait that makes its queue long")
    ap.add_argument("--adaptive-rtx-queue-min", type=int, default=dp.rtx_queue_min,
                    help="with --adaptive-tt-last-resort: RTX waiting + router-held requests that make the queue long "
                         "(0 = off)")
    ap.add_argument("--adaptive-rtx-stall-s", type=float, default=dp.rtx_stall_s,
                    help="consecutive seconds of low RTX generation before considering TT overflow, even if RTX fits "
                         "the request (0 = off)")
    ap.add_argument("--adaptive-rtx-stall-tok-s", type=float, default=dp.rtx_stall_tok_s,
                    help="aggregate RTX generated tokens/s below which a busy engine is considered slow")
    ap.add_argument("--adaptive-admission-hold", action="store_true",
                    help="with --adaptive: hold an RTX-bound request in the router (before its TT export) while it "
                         "does not fit the RTX's free KV and TT will not take it (incident 2026-11-16)")
    ap.add_argument("--admission-max", type=int, default=d.admission_max,
                    help="with --adaptive-admission-hold: at most this many held requests (more proceed at once)")
    ap.add_argument("--admission-timeout-s", type=float, default=d.admission_timeout_s,
                    help="with --adaptive-admission-hold: a request held this long proceeds as without the hold")
    ap.add_argument("--admission-order", choices=("fifo", "sjf"), default=d.admission_order,
                    help="with --adaptive-admission-hold: which held request is admitted first (strict order; "
                         "a newcomer queues behind earlier waiters)")
    ap.add_argument("--admission-sjf-aging-tok-s", type=float, default=d.admission_sjf_aging_tok_s,
                    help="with --admission-order sjf: a held request's prompt tokens count this much less per second "
                         "held (no starvation)")
    ap.add_argument("--admission-hol-max-s", type=float, default=d.admission_hol_max_s,
                    help="with --adaptive-admission-hold: a held request that fits the RTX waits at most this long "
                         "behind earlier blocked waiters, then is admitted (<0 = strict order)")
    ap.add_argument("--check-args", action="store_true",
                    help="parse and validate the arguments, print the resulting config as JSON and exit (no tokenizer "
                         "load, no listen socket); used by the deploy preflight")
    ap.add_argument("--rescue-lost-handoff", action="store_true",
                    help="needs --broker: watch each handoff request's export until the RTX sends a byte (keepalive "
                         "against the broker TTL); if it is lost or the connector reports the load failed, abort the "
                         "RTX request and serve it on TT (tt-rescue) instead of an RTX local re-prefill")
    ap.add_argument("--rescue-poll-s", type=float, default=d.rescue_poll_s)
    ap.add_argument("--rescue-local-max", type=int, default=d.rescue_local_max,
                    help="with --rescue-lost-handoff: a lost load whose local recompute (prompt - GPU hit) is at most "
                         "this many tokens stays on the RTX")
    ap.add_argument("--adaptive-prefix-aware", action="store_true",
                    help="with --adaptive: TT cost from a cross-session TT prefix tracker and the "
                         "probe-calibrated hit/cold prefill cost; TT holding the prefix -> margin_stay")
    ap.add_argument("--tt-breaker", action="store_true",
                    help="TT circuit breaker (ttbreaker.py): active GET /health every --tt-probe-s plus every TT "
                         "answer; while TT is down every request goes straight to the RTX and --adaptive never picks TT")
    ap.add_argument("--tt-probe-s", type=float, default=d.tt_probe_s)
    ap.add_argument("--tt-probe-timeout-s", type=float, default=d.tt_probe_timeout_s)
    ap.add_argument("--tt-breaker-close-after", type=int, default=d.tt_breaker_close_after,
                    help="consecutive TT successes (probes or answers) that close an open breaker")
    ap.add_argument("--tt-breaker-fail-open", type=int, default=d.tt_breaker_fail_open,
                    help="consecutive soft TT failures (5xx other than 502/503/504, dropped connections) that open it; "
                         "connect errors and 502/503/504 open it at once")
    ap.add_argument("--tt-metrics-stale-s", type=float, default=d.tt_metrics_stale_s)
    ap.add_argument("--tt-drain", action="store_true",
                    help="EXPERIMENTAL, needs --tt-breaker: when TT recovers, abort RTX requests sent during the outage "
                         "that have not sent the client a byte and route them again through the P/D path")
    ap.add_argument("--tt-drain-max", type=int, default=d.tt_drain_max)
    ap.add_argument("--tt-hold-allow", action="append", default=None, metavar="ADDR",
                    help="client address allowed to POST /router/tt-hold (repeatable; default loopback only). TT's "
                         "serving unit holds the breaker open before a planned restart")
    ap.add_argument("--tt-hold-max-s", type=float, default=d.tt_hold_max_s)
    ap.add_argument("--session-header", default=d.session_header)
    ap.add_argument("--kv-events-endpoint", default=d.kv_events_endpoint,
                    help="vLLM KV events ZMQ endpoint (for example ipc://${PD_ROOT}/results/kv-events.sock); "
                         "uses the real RTX prefix-cache chain for delta export")
    ap.add_argument("--kv-events-topic", default=d.kv_events_topic, help="vLLM KV events ZMQ topic (default empty)")
    ap.add_argument("--log", default=None, help="append one JSON line per request here")
    ap.add_argument("--token-log", default=None, metavar="DIR",
                    help="off by default: append prompt (full first time per session, then the delta after the LCP "
                         "with its previous prompt) and output token ids of every finished request to "
                         "DIR/tokens-YYYYMMDD.jsonl (UTC; token_log.py). Local disk only; never blocks a request")
    ap.add_argument("--token-log-sessions", type=int, default=d.token_log_sessions,
                    help="LRU size of the per-session previous prompts the token log keeps for its deltas")
    a = ap.parse_args(argv)
    if (a.visual_tt_url or a.visual_rtx_url) and not (a.visual_tt_url and a.visual_rtx_url and a.broker):
        ap.error("Split vision requires --visual-tt-url, --visual-rtx-url, and --broker")
    if a.vision_tt_direct and (a.visual_tt_url or a.visual_rtx_url):
        ap.error("--vision-tt-direct and the staged split vision route (--visual-*-url) are exclusive")
    if a.vision_pd and not a.broker:
        ap.error("--vision-pd needs --broker (the N-1 export is handed over through it)")
    if a.vision_pd and (a.visual_tt_url or a.visual_rtx_url):
        ap.error("--vision-pd and the staged split vision route (--visual-*-url) are exclusive")
    if a.vision_pd_max_inflight < 1:
        ap.error("--vision-pd-max-inflight must be at least 1")
    if a.vision_pd_tt_size < 1:
        ap.error("--vision-pd-tt-size must be at least 1")
    if a.vision_split_max_media < 1:
        ap.error("--vision-split-max-media must be at least 1")
    if a.vision_pd_tt_size_per_media < 0:
        ap.error("--vision-pd-tt-size-per-media must be >= 0")
    if a.vision_max_media_bytes < 0:
        ap.error("--vision-max-media-bytes must be >= 0 (0 = no cap)")
    if a.tt_drain and not a.tt_breaker:
        ap.error("--tt-drain needs --tt-breaker")
    if a.adaptive_admission_hold and not a.adaptive:
        ap.error("--adaptive-admission-hold needs --adaptive")
    if a.rescue_lost_handoff and not (a.broker and a.tt_breaker and a.adaptive):
        ap.error("--rescue-lost-handoff needs --broker, --tt-breaker and --adaptive (TT down -> stay on the RTX; "
                 "a failed rescue falls back to the RTX)")
    if a.adaptive_tt_last_resort and not a.adaptive:
        ap.error("--adaptive-tt-last-resort needs --adaptive")
    if a.rtx_local_prefill_max < 0:
        ap.error("--rtx-local-prefill-max must be nonnegative")
    if not math.isfinite(a.adaptive_rtx_stall_s) or a.adaptive_rtx_stall_s < 0:
        ap.error("--adaptive-rtx-stall-s must be finite and nonnegative")
    if a.adaptive_rtx_stall_s > 0 and not a.adaptive:
        ap.error("--adaptive-rtx-stall-s needs --adaptive")
    if not math.isfinite(a.adaptive_rtx_stall_tok_s) or a.adaptive_rtx_stall_tok_s <= 0:
        ap.error("--adaptive-rtx-stall-tok-s must be finite and positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from tokenize_hf import HFTokenizer

    cfg = RouterConfig(rtx_url=a.rtx_url, rtx_model=a.rtx_model, tt_url=a.tt_url, tt_model=a.tt_model,
                       fill_url=a.fill_url, visual_tt_url=a.visual_tt_url, visual_rtx_url=a.visual_rtx_url,
                       vision_tt_direct=a.vision_tt_direct, vision_pd=a.vision_pd,
                       vision_pd_max_inflight=a.vision_pd_max_inflight, vision_pd_tt_size=a.vision_pd_tt_size,
                       vision_split_max_media=a.vision_split_max_media,
                       vision_pd_tt_size_per_media=a.vision_pd_tt_size_per_media,
                       vision_max_media_bytes=a.vision_max_media_bytes,
                       public_models=tuple(a.public_model or d.public_models), threshold=a.threshold,
                       tt_handoff=a.tt_handoff, handoff_target=a.handoff_target, broker_name=a.broker,
                       handoff_wait_s=a.handoff_wait_s, handoff_mode=a.handoff_mode, rtx_min_tail=a.rtx_min_tail, rtx_ckpt_block=a.rtx_ckpt_block,
                       delta_margin=a.delta_margin,
                       kv_events_endpoint=a.kv_events_endpoint, kv_events_topic=a.kv_events_topic,
                       export_prefix=a.export_prefix, rtx_local_delta=a.rtx_local_delta,
                       rtx_local_prefill_max=a.rtx_local_prefill_max,
                       rtx_overflow_small=a.rtx_overflow_small, rtx_overflow_wait_s=a.rtx_overflow_wait_s,
                       tt_max_inflight=a.tt_max_inflight, tt_queue=a.tt_queue,
                       tt_queue_max_wait_s=a.tt_queue_max_wait_s, force_cold=a.force_cold, tt_only=a.tt_only, overlap=a.overlap,
                       only_tt_model=a.only_tt_model, only_nv_model=a.only_nv_model,
                       guard_prompt_logprobs=not a.allow_prompt_logprobs, tt_mtp_kv=a.tt_mtp_kv,
                       rtx_block=a.rtx_block, rtx_capacity=a.rtx_capacity, live_capacity=not a.no_live_capacity,
                       overflow_tt=a.overflow_tt, overflow_usage=a.overflow_usage,
                       rtx_max_model_len=a.rtx_max_model_len, rtx_host_tokens=a.rtx_host_tokens,
                       link_aware=a.link_aware, sticky_release_s=a.sticky_release_s,
                       overflow_backlog_s=a.overflow_backlog_s,
                       tt_breaker=a.tt_breaker, tt_probe_s=a.tt_probe_s, tt_probe_timeout_s=a.tt_probe_timeout_s,
                       tt_breaker_close_after=a.tt_breaker_close_after,
                       tt_breaker_fail_open=a.tt_breaker_fail_open, tt_metrics_stale_s=a.tt_metrics_stale_s,
                       tt_drain=a.tt_drain, tt_drain_max=a.tt_drain_max,
                       tt_hold_allow=tuple(a.tt_hold_allow) if a.tt_hold_allow else d.tt_hold_allow,
                       tt_hold_max_s=a.tt_hold_max_s,
                       session_header=a.session_header.lower(), log_path=a.log,
                       token_log_dir=a.token_log, token_log_sessions=a.token_log_sessions,
                       rescue=a.rescue_lost_handoff, rescue_poll_s=a.rescue_poll_s,
                       rescue_local_max=a.rescue_local_max, admission_hold=a.adaptive_admission_hold,
                       admission_max=a.admission_max, admission_timeout_s=a.admission_timeout_s,
                       admission_order=a.admission_order, admission_sjf_aging_tok_s=a.admission_sjf_aging_tok_s,
                       admission_hol_max_s=a.admission_hol_max_s,
                       cost=costmodel.CostParams(link_mbs=a.link_mbs), adaptive=a.adaptive, adaptive_rem_model=a.adaptive_rem_model,
                       adaptive_params=adaptive.AdaptiveParams(
                           tt_decode_cap=a.tt_decode_cap, margin_in=a.adaptive_margin_in,
                           margin_stay=a.adaptive_margin_stay, default_out_tokens=a.adaptive_out_default,
                           rtx_max_seqs=a.adaptive_rtx_max_seqs, rtx_busy_seqs=a.adaptive_rtx_busy_seqs,
                           rtx_tg=adaptive.merge_tg(adaptive.RTX_TG, a.adaptive_rtx_tg), stall_guard=a.adaptive_stall_guard,
                           stall_max_s=a.adaptive_stall_max_s, prefix_aware=a.adaptive_prefix_aware,
                           kv_committed=a.adaptive_kv_committed, kv_overflow_tt=a.adaptive_kv_overflow_tt,
                           slot_wait_model=a.adaptive_slot_wait_model, overflow_policy=a.adaptive_overflow_policy,
                           tt_tg_floor=a.adaptive_tt_tg_floor, tt_last_resort=a.adaptive_tt_last_resort,
                           rtx_queue_wait_min_s=a.adaptive_rtx_queue_wait_min_s,
                           rtx_queue_min=a.adaptive_rtx_queue_min,
                           rtx_stall_s=a.adaptive_rtx_stall_s, rtx_stall_tok_s=a.adaptive_rtx_stall_tok_s))
    shown = {k: v for k, v in asdict(cfg).items() if k not in ("cost", "adaptive", "adaptive_params")}
    if cfg.adaptive:  # with --adaptive off the banner stays byte-identical
        shown["adaptive"] = {k: v for k, v in cfg.adaptive_params.to_dict().items() if k not in ("rtx_tg", "tt_tg")}
    if not cfg.rtx_local_prefill_max:
        shown.pop("rtx_local_prefill_max")
    breaker_keys = ("tt_breaker", "tt_probe_s", "tt_probe_timeout_s", "tt_breaker_close_after", "tt_breaker_fail_open",
                    "tt_metrics_stale_s", "tt_drain", "tt_drain_max")
    if not cfg.tt_breaker:  # with --tt-breaker off the banner stays byte-identical
        for k in breaker_keys:
            shown.pop(k, None)
    new_keys = {"rescue": ("rescue", "rescue_poll_s", "rescue_local_max"),
                "admission_hold": ("admission_hold", "admission_max", "admission_timeout_s", "admission_order",
                                   "admission_sjf_aging_tok_s", "admission_hol_max_s")}
    for flag, keys in new_keys.items():  # off: the banner stays byte-identical
        if not getattr(cfg, flag):
            for k in keys:
                shown.pop(k, None)
    if cfg.adaptive:
        ad = shown["adaptive"]
        for k, v in (("slot_wait_model", "table"), ("slot_wait_cap_s", 3600.0), ("overflow_policy", "tt"),
                     ("tt_tg_floor", 30.0), ("tt_last_resort", False), ("rtx_queue_wait_min_s", 60.0),
                     ("rtx_queue_min", 0), ("rtx_stall_s", 0.0), ("rtx_stall_tok_s", 20.0)):
            if ad.get(k) == v:
                ad.pop(k, None)
    if not cfg.token_log_dir:  # with --token-log off the banner stays byte-identical
        shown.pop("token_log_dir", None)
        shown.pop("token_log_sessions", None)
    shown["link_mbs"] = cfg.cost.link_mbs
    if a.check_args:
        print(json.dumps({"check_args": "ok", "config": shown}, indent=1, sort_keys=True))
        return
    router = Router(cfg, HFTokenizer(a.tokenizer))
    log.info("PD_ROUTER engaged: %s; TT handoff %s", json.dumps(shown),
             "ON" if cfg.tt_handoff else "off (every request goes to the RTX)")
    if cfg.rtx_local_prefill_max:
        log.info("PD_ROUTER_RTX_LOCAL_PREFILL_MAX engaged: %d tokens", cfg.rtx_local_prefill_max)
    if cfg.adaptive_params.rtx_stall_s:
        log.info("PD_ROUTER_RTX_STALL engaged: %.1f s below %.1f aggregate tok/s",
                 cfg.adaptive_params.rtx_stall_s, cfg.adaptive_params.rtx_stall_tok_s)
    if cfg.tt_breaker:
        log.info("PD_ROUTER tt-breaker ON: GET %s/health every %.1f s (timeout %.1f s), close after %d ok, soft "
                 "fail-open %d; tt-drain %s", cfg.tt_url.rstrip("/"), cfg.tt_probe_s, cfg.tt_probe_timeout_s,
                 cfg.tt_breaker_close_after, cfg.tt_breaker_fail_open,
                 f"ON (EXPERIMENTAL, max {cfg.tt_drain_max} per recovery)" if cfg.tt_drain else "off")
    import uvicorn

    # keep-alive above the gateway's idle-connection reuse: uvicorn's 5 s default closed connections Bifrost still
    # reused, and the next request on one failed as a 502 "write: broken pipe" that never reached the router (11-07).
    fd = inherited_listen_fd()
    if fd is not None:  # systemd socket activation (pd-router.socket): the port stays open across restarts
        log.info("PD_ROUTER listening on inherited socket fd %d (socket activation; --host/--port ignored)", fd)
        import socket

        sock = socket.socket(fileno=fd)  # family/type auto-detected (uvicorn's own fd= path assumes AF_UNIX)
        cfg_u = uvicorn.Config(build_app(router), log_level="warning", timeout_keep_alive=a.keep_alive_s)
        uvicorn.Server(cfg_u).run(sockets=[sock])
    else:
        uvicorn.run(build_app(router), host=a.host, port=a.port, log_level="warning",
                    timeout_keep_alive=a.keep_alive_s)


def inherited_listen_fd(env=None, pid=None) -> int | None:
    """The listening socket systemd passed (sd_listen_fds protocol: LISTEN_PID == our pid, LISTEN_FDS >= 1, first fd
    3), or None. With pd-router.socket owning :8790 a router restart never closes the port: connections that arrive
    while the new process starts wait in the kernel backlog instead of being refused (the gateway answered those with
    a 502 in 1-10 ms, two per restart, 2026-11-08)."""
    env = os.environ if env is None else env
    pid = os.getpid() if pid is None else pid
    try:
        if int(env.get("LISTEN_PID", "0")) != pid or int(env.get("LISTEN_FDS", "0")) < 1:
            return None
    except ValueError:
        return None
    return 3


if __name__ == "__main__":
    main()
