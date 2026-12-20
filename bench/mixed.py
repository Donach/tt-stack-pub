#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mixed-load window against any OpenAI-compatible endpoint: agentic sessions (agentic-pd-v1 trace) + an interactive
chat client, one process, one shared client-side in-flight cap (asyncio.Semaphore).

- Agentic class: each session replays the trace. A prompt is the trace's token-id list (family head + session code +
  a growing slice of a pool document) decoded to text with the Qwen3.8-27B tokenizer. Many gateways reject token-id
  prompts, so the client always sends text and the server re-tokenizes it; the server's prompt_tokens is recorded per
  request (server_prompt_tokens). Default mode `chat`: /v1/chat/completions with system = family head, user = the
  rest. Mode `completions`: /v1/completions with the whole prompt as text.
- Interactive class: /v1/chat/completions, fresh prompt (unique nonce first, then a pool slice of 200-2000 tokens),
  max_tokens 300, Poisson arrivals. If the model thinks, reasoning deltas count as output tokens.
- A shared semaphore caps in-flight requests from BOTH classes (default 8). TTFT is measured from the moment the
  request is sent (after the semaphore); the client-side queue wait is recorded separately (queue_s) and
  ttft_incl_queue_s is reported too.
- Optional: --pd-state polls a P/D router status URL (read-only), for example http://ROUTER:8790/router/stats, for
  route counters during the window.

The summary JSON (schema mixed-load-window-v1) holds no endpoint URL and no host name. Run bench/sanitize.py on it
before you share it anyway: it also strips addresses from error strings and notes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traffic_lib as T  # noqa: E402

CLIENT_VERSION = "tt-stack-pub bench/mixed.py v1"

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
OWNER_TTFT, OWNER_TG = 5.0, 70.0


def make_interactive(seed, window_s, mean_gap_s, n_docs, doc_len, pmin, pmax, out_tokens):
    rng = random.Random(seed)
    t, arr, i = 0.0, [], 0
    while True:
        t += rng.expovariate(1.0 / mean_gap_s)
        if t >= window_s:
            break
        d = rng.randrange(n_docs - 1)
        n = rng.randint(pmin, pmax)
        off = rng.randrange(0, doc_len[d] - n - 1)
        arr.append({"iid": i, "t": round(t, 3), "doc": d, "offset": off, "body_tokens": n,
                    "nonce": f"{rng.randrange(16**12):012x}", "max_tokens": out_tokens})
        i += 1
    return arr


async def main_async(a):
    import aiohttp
    from tokenizers import Tokenizer

    tok_path = os.path.join(a.tokenizer, "tokenizer.json") if os.path.isdir(a.tokenizer) else a.tokenizer
    tok = Tokenizer.from_file(tok_path)
    with open(a.trace) as f:
        tr = json.load(f)
    meta, pool = T.load_pool(a.pool)
    lens = [len(d) for d in pool]
    if tr.get("doc_tokens") and list(tr["doc_tokens"]) != lens:
        raise SystemExit(f"pool document lengths {lens} do not match the trace's doc_tokens {tr['doc_tokens']}")
    if max(s["doc"] for s in tr["sessions"]) >= len(pool) - 1 or tr["head_doc"] != len(pool) - 1:
        raise SystemExit("trace and pool do not fit: wrong pool for this trace")
    api_key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
    auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    heads = T.family_heads(pool, tr["head_doc"])
    head_text = {k: tok.decode(v, skip_special_tokens=False) for k, v in heads.items()}
    window = tr["window_s"]
    inter = make_interactive(a.inter_seed, window, a.inter_gap_s, len(pool), [len(d) for d in pool],
                             a.inter_min, a.inter_max, a.inter_out)
    sem = asyncio.Semaphore(a.max_inflight)
    rows, pd_ts, ev = [], [], []
    inflight = {"n": 0, "max": 0}
    base = a.url.rstrip("/")
    conn = aiohttp.TCPConnector(limit=0)
    http = aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None, sock_read=a.read_timeout))
    stop = asyncio.Event()

    async def pd_get():
        if not a.pd_state:
            return None
        try:
            async with http.get(a.pd_state, headers=auth, timeout=aiohttp.ClientTimeout(total=5)) as r:
                j = await r.json(content_type=None)
            if isinstance(j, dict) and "routes" in j and "router" not in j:
                j = {"router": {"stats": j}}  # the public router's /router/stats: route counters only
            return j
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"[:200]}

    def pd_brief(s):
        if not s or "router" not in s:
            return s
        rt = (s.get("router") or {}).get("stats") or {}
        ad = rt.get("adaptive") or {}
        return {"routes": rt.get("routes"), "handoff_request_failures": rt.get("handoff_request_failures"),
                "fallbacks": ad.get("fallbacks"), "tt_gate": rt.get("tt_gate"),
                "rtx_running": (s.get("rtx") or {}).get("running"), "rtx_waiting": (s.get("rtx") or {}).get("waiting"),
                "tt_running": (s.get("tt") or {}).get("running"), "tt_waiting": (s.get("tt") or {}).get("waiting"),
                "router_rtx_inflight": (ad.get("live") or {}).get("rtx_inflight"),
                "rtx_finished": (s.get("rtx") or {}).get("finished"),
                "tt_breaker": (rt.get("tt_breaker") or {}).get("state"),
                "rescue": rt.get("rescue"), "admission": rt.get("admission")}

    t0 = time.time()
    pd0 = await pd_get()

    async def poller():
        while not stop.is_set():
            s = await pd_get()
            pd_ts.append({"t": round(time.time() - t0, 2), "ours_inflight": inflight["n"], **(pd_brief(s) or {})})
            try:
                await asyncio.wait_for(stop.wait(), a.pd_poll_s)
            except asyncio.TimeoutError:
                pass

    async def stream(cls, path, body, row):
        t_q = time.time()
        row["t_queue"] = round(t_q - t0, 3)
        first = last = None
        n_chunks = n_reason = n_content = 0
        usage = None
        gaps = []
        err = None
        meta_seen = {}
        any_choice_t = []
        acquired = False
        try:
            await sem.acquire()
            acquired = True
            t_s = time.time()
            row["t_submit"] = round(t_s - t0, 3)
            row["queue_s"] = round(t_s - t_q, 4)
            inflight["n"] += 1
            inflight["max"] = max(inflight["max"], inflight["n"])
            ev.append((t_s, 1))
            async with http.post(base + path, data=json.dumps(body),
                                 headers={"Content-Type": "application/json", **auth, **row.pop("_hdr", {})}) as r:
                if r.status != 200:
                    err = f"http {r.status}: {(await r.text())[:200]}"
                else:
                    buf = b""
                    async for chunk in r.content.iter_any():
                        buf += chunk
                        while b"\n\n" in buf:
                            e, buf = buf.split(b"\n\n", 1)
                            for ln in e.split(b"\n"):
                                if not ln.startswith(b"data: "):
                                    continue
                                data = ln[6:]
                                if data == b"[DONE]":
                                    continue
                                try:
                                    j = json.loads(data)
                                except ValueError:
                                    continue
                                if j.get("error") or j.get("object") == "error":
                                    err = f"stream error event: {json.dumps(j)[:200]}"
                                if j.get("usage"):
                                    usage = j["usage"]
                                if not meta_seen:
                                    xf = j.get("extra_fields") or {}
                                    meta_seen = {"resp_model": j.get("model"),
                                                 "gateway_key": (xf.get("routing_info") or {}).get("key")}
                                ch = j.get("choices") or []
                                if not ch:
                                    continue
                                c0 = ch[0]
                                got = False
                                if not any_choice_t:
                                    any_choice_t.append(time.time())
                                if cls == "agentic":
                                    got = bool(c0.get("text"))
                                else:
                                    d = c0.get("delta") or {}
                                    # some gateways send reasoning in both `reasoning` and `reasoning_content`:
                                    # count it once
                                    rs = d.get("reasoning_content") or d.get("reasoning")
                                    if rs:
                                        n_reason += 1
                                        got = True
                                    if d.get("content"):
                                        n_content += 1
                                        got = True
                                if got:
                                    now = time.time()
                                    if first is None:
                                        first = now
                                    elif last is not None:
                                        gaps.append(now - last)
                                    last = now
                                    n_chunks += 1
                                if c0.get("finish_reason"):
                                    row["finish_reason"] = c0["finish_reason"]
        except asyncio.CancelledError:
            err = "timeout: cancelled at the hard deadline (window end + drain)"
        except asyncio.TimeoutError:
            err = "timeout: socket read timeout"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
        finally:
            if acquired:
                sem.release()
                inflight["n"] -= 1
                ev.append((time.time(), -1))
        t_end = time.time()
        out_tok = (usage or {}).get("completion_tokens")
        if err is None and n_chunks == 0:
            if out_tok and row.get("finish_reason") and any_choice_t:
                # the model emitted only EOS / empty text: a valid reply with no visible token; TTFT = first chunk
                first = last = any_choice_t[0]
                row["ttft_from_empty_reply"] = True
            else:
                err = "stream ended with no tokens (server-side failure)"
        row.update(meta_seen)
        row.update({"t_end": round(t_end - t0, 3), "chunks": n_chunks, "completion_tokens": out_tok,
                    "server_prompt_tokens": (usage or {}).get("prompt_tokens"), "error": err})
        if "t_submit" in row:
            row["e2e_s"] = round(t_end - (t0 + row["t_submit"]), 4)
        if cls != "agentic":
            row["reasoning_chunks"], row["content_chunks"] = n_reason, n_content
        if first:
            row["ttft_s"] = round(first - (t0 + row["t_submit"]), 4)
            row["ttft_incl_queue_s"] = round(first - t_q, 4)
            row["t_first"] = round(first - t0, 3)
            row["t_last"] = round(last - t0, 3)
        if first and last and out_tok and out_tok > 1 and last > first:
            row["decode_s"] = round(last - first, 4)
            row["tg_tok_s"] = round((out_tok - 1) / (last - first), 3)
        row["max_gap_s"] = round(max(gaps), 4) if gaps else None
        rows.append(row)
        return err is None

    async def one_session(s):
        await asyncio.sleep(max(0.0, s["t"] - (time.time() - t0)))
        for ti, turn in enumerate(s["turns"]):
            if time.time() - t0 >= window:
                return
            ids = T.session_ids(s, pool, tr["head_doc"], turn["prompt_tokens"], heads)
            nh = len(heads[s["family"]])
            body = {"model": a.model, "max_tokens": turn["max_tokens"], "stream": True,
                    "stream_options": {"include_usage": True}, **SAMPLING}
            if a.agentic_mode == "chat":
                # system = the family's shared head, user = session code + growing body (prefix-stable per session)
                body["messages"] = [{"role": "system", "content": head_text[s["family"]]},
                                    {"role": "user", "content": tok.decode(ids[nh:], skip_special_tokens=False)}]
            else:
                body["prompt"] = tok.decode(ids, skip_special_tokens=False)
                body["ignore_eos"] = True
            row = {"class": "agentic", "sid": s["sid"], "turn": ti, "session_class": s["class"],
                   "family": s["family"], "prompt_tokens": turn["prompt_tokens"], "max_tokens": turn["max_tokens"],
                   "new_tokens": turn["prompt_tokens"] - (s["turns"][ti - 1]["prompt_tokens"] if ti else 0),
                   "first_turn": ti == 0, "_hdr": {"X-Session-Id": f"mx-{tr['seed']}-{s['sid']}"}}
            ok = await stream("agentic" if a.agentic_mode == "completions" else "agentic-chat",
                              "/completions" if a.agentic_mode == "completions" else "/chat/completions", body, row)
            if not ok:
                return
            await asyncio.sleep(turn["think_s"])

    async def one_inter(x):
        await asyncio.sleep(max(0.0, x["t"] - (time.time() - t0)))
        body_text = tok.decode(pool[x["doc"]][x["offset"]: x["offset"] + x["body_tokens"]])
        prompt = (f"[{x['nonce']}] Read the following excerpt from an engineering log and answer briefly: what is "
                  f"the main problem being worked on, and what would you check next?\n\n{body_text}")
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": x["max_tokens"],
                "stream": True, "stream_options": {"include_usage": True}, **SAMPLING}
        row = {"class": "interactive", "iid": x["iid"], "body_tokens": x["body_tokens"],
               "prompt_tokens": None, "max_tokens": x["max_tokens"], "_hdr": {}}
        await stream("interactive", "/chat/completions", body, row)

    pol = asyncio.ensure_future(poller())
    tasks = [asyncio.ensure_future(one_session(s)) for s in tr["sessions"]]
    tasks += [asyncio.ensure_future(one_inter(x)) for x in inter]
    allt = asyncio.gather(*tasks, return_exceptions=True)
    try:
        await asyncio.wait_for(asyncio.shield(allt), max(1.0, t0 + window + a.drain_s - time.time()))
    except asyncio.TimeoutError:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    t_last = time.time()
    stop.set()
    await pol
    pd1 = await pd_get()
    await http.close()
    return tr, meta, inter, rows, ev, pd_ts, pd0, pd1, t0, t_last, inflight["max"]


def summarize_class(rows, lo, hi):
    meas = [r for r in rows if lo <= r.get("t_queue", -1) < hi]
    ok = [r for r in meas if r["error"] is None]
    to = [r for r in meas if (r["error"] or "").startswith("timeout")]
    span = hi - lo
    done_in = [r for r in rows if r["error"] is None and lo <= r["t_end"] < hi]
    # tokens streamed inside [lo, hi), each request's completion tokens spread uniformly over [t_first, t_last]
    streamed = 0.0
    for r in rows:
        n = r.get("completion_tokens") or 0
        if not n or "t_first" not in r:
            continue
        a0, a1 = r["t_first"], r["t_last"]
        if a1 <= a0:
            streamed += n if lo <= a0 < hi else 0
        else:
            ov = max(0.0, min(a1, hi) - max(a0, lo))
            streamed += n * ov / (a1 - a0)
    n_owner = sum(1 for r in ok if r.get("ttft_s") is not None and r["ttft_s"] <= OWNER_TTFT
                  and (r.get("tg_tok_s") or 0) >= OWNER_TG)
    n_owner_q = sum(1 for r in ok if r.get("ttft_incl_queue_s") is not None and r["ttft_incl_queue_s"] <= OWNER_TTFT
                    and (r.get("tg_tok_s") or 0) >= OWNER_TG)
    return {
        "requests_submitted": len(meas), "requests_ok": len(ok), "requests_failed": len(meas) - len(ok),
        "timeouts": len(to), "errors_non_timeout": len(meas) - len(ok) - len(to),
        "failures": sorted({(r["error"] or "")[:100] for r in meas if r["error"]})[:8],
        "completed_in_window": len(done_in),
        "output_tok_per_s_completed_in_window": round(sum(r["completion_tokens"] or 0 for r in done_in) / span, 2),
        "output_tok_per_s_streamed_in_window": round(streamed / span, 2),
        "ttft_s": T.pcts([r.get("ttft_s") for r in ok]),
        "ttft_incl_queue_s": T.pcts([r.get("ttft_incl_queue_s") for r in ok]),
        "queue_s": T.pcts([r.get("queue_s") for r in meas if r.get("queue_s") is not None]),
        "tg_tok_s_user": T.low_pcts([r.get("tg_tok_s") for r in ok]),
        "max_gap_s": T.pcts([r.get("max_gap_s") for r in ok]),
        "e2e_s": T.pcts([r.get("e2e_s") for r in ok]),
        "completion_tokens": T.pcts([r.get("completion_tokens") for r in ok]),
        "server_prompt_tokens": T.pcts([r.get("server_prompt_tokens") for r in ok]),
        "owner_slo_frac": round(n_owner / len(meas), 4) if meas else None,
        "owner_slo_frac_ttft_incl_queue": round(n_owner_q / len(meas), 4) if meas else None,
        "owner_slo_def": "ok AND ttft_s <= 5 AND tg_tok_s >= 70; denominator = all measured submissions "
                         "(failures and timeouts count as misses)",
    }


def route_delta(p0, p1):
    def g(s, *ks):
        for k in ks:
            s = (s or {}).get(k)
        return s
    if not p0 or not p1 or "router" not in p0 or "router" not in p1:
        return None
    r0, r1 = g(p0, "router", "stats", "routes") or {}, g(p1, "router", "stats", "routes") or {}
    out = {"routes": {k: r1.get(k, 0) - r0.get(k, 0) for k in set(r0) | set(r1)}}
    for name, path in (("handoff_request_failures", ("router", "stats", "handoff_request_failures")),
                       ("adaptive_fallbacks", ("router", "stats", "adaptive", "fallbacks")),
                       ("broker_handoffs", ("broker", "handoffs")),
                       ("rescue_rescued", ("router", "stats", "rescue", "rescued")),
                       ("rescue_lost", ("router", "stats", "rescue", "lost")),
                       ("admission_timeout", ("router", "stats", "admission", "timeout")),
                       ("admission_rerouted", ("router", "stats", "admission", "rerouted")),
                       ("tt_breaker_opens", ("router", "stats", "tt_breaker", "opens"))):
        v0, v1 = g(p0, *path), g(p1, *path)
        if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
            out[name] = v1 - v0
    f0, f1 = g(p0, "rtx", "finished") or {}, g(p1, "rtx", "finished") or {}
    out["rtx_finished"] = {k: f1.get(k, 0) - f0.get(k, 0) for k in set(f0) | set(f1)}
    return out


def main():
    ap = argparse.ArgumentParser(description="Mixed-load window (agentic sessions + interactive chats) against an "
                                             "OpenAI-compatible endpoint.")
    ap.add_argument("--trace", required=True, help="session trace (bench/traces/trace-r2-w960-s20261101.json)")
    ap.add_argument("--pool", required=True, help="token pool (traffic-tokpool-v1, see bench/pool)")
    ap.add_argument("--tokenizer", required=True, help="Qwen3.8-27B tokenizer.json, or a directory that holds it")
    ap.add_argument("--url", required=True, help="API base URL including /v1, for example http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="model name that the endpoint expects")
    ap.add_argument("--api-key-env", default="", help="name of an environment variable that holds the API key "
                                                      "(sent as Authorization: Bearer); the key is never recorded")
    ap.add_argument("--config", required=True, help="label for this run, for example baseline or pd-split")
    ap.add_argument("--pd-state", default="", help="optional P/D router status URL to poll (read-only), for example "
                                                   "http://ROUTER:8790/router/stats")
    ap.add_argument("--pd-poll-s", type=float, default=5.0)
    ap.add_argument("--max-inflight", type=int, default=8)
    ap.add_argument("--warmup-s", type=float, default=60)
    ap.add_argument("--drain-s", type=float, default=120)
    ap.add_argument("--read-timeout", type=float, default=600)
    ap.add_argument("--inter-seed", type=int, default=20261213)
    ap.add_argument("--inter-gap-s", type=float, default=20.0)
    ap.add_argument("--inter-min", type=int, default=200)
    ap.add_argument("--inter-max", type=int, default=2000)
    ap.add_argument("--inter-out", type=int, default=300)
    ap.add_argument("--agentic-mode", choices=("chat", "completions"), default="chat")
    ap.add_argument("--note", default="")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.max_inflight != 8:
        print(f"warning: --max-inflight {a.max_inflight}; published results use 8, so this run is not comparable",
              file=sys.stderr)
    tr, meta, inter, rows, ev, pd_ts, pd0, pd1, t0, t_last, max_seen = asyncio.run(main_async(a))
    lo, hi = a.warmup_s, tr["window_s"]
    for r in rows:
        r.pop("_hdr", None)
    by = {c: [r for r in rows if r["class"] == c] for c in ("agentic", "interactive")}
    summ = {c: summarize_class(v, lo, hi) for c, v in by.items()}
    summ["all"] = summarize_class(rows, lo, hi)
    summ["client_inflight"] = T.inflight_summary(ev, t0, lo, hi) | {"max_observed": max_seen, "cap": a.max_inflight}
    bg = [x for x in pd_ts if lo <= x["t"] < hi and "routes" in x]
    os.makedirs(a.out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t0))
    base = os.path.join(a.out_dir, f"{a.config}-{stamp}")
    with open(base + ".requests.jsonl", "w") as f:
        for r in sorted(rows, key=lambda r: r.get("t_queue", 0)):
            f.write(json.dumps({"config": a.config, "model": a.model, "utc_start": stamp, **r}) + "\n")
    with open(base + ".pdstate.jsonl", "w") as f:
        f.write(json.dumps({"t": 0, "kind": "before", "full": pd0}) + "\n")
        for x in pd_ts:
            f.write(json.dumps(x) + "\n")
        f.write(json.dumps({"t": round(t_last - t0, 2), "kind": "after", "full": pd1}) + "\n")
    rec = {
        "schema": "mixed-load-window-v1", "client": CLIENT_VERSION, "config": a.config, "model": a.model,
        "utc_start": stamp,
        "utc_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_last)), "wall_s": round(t_last - t0, 1),
        "window": {"warmup_s": lo, "measured_s": hi - lo, "arrivals_until_s": hi, "drain_s": a.drain_s,
                   "measured": f"requests queued in [{lo}, {hi}) s; rates over the same interval"},
        "agentic": {"trace": {k: tr[k] for k in ("profile", "seed", "rate_sessions_per_min", "window_s",
                                                   "burstiness", "n_sessions", "n_turns")}
                    | {"sha": T.trace_hash(tr), "file": os.path.basename(a.trace)},
                    "pool_sha256": meta["sha256"], "pool_content_sha256": meta["content_sha256"],
                    "pool_corpus": meta.get("corpus"), "mode": a.agentic_mode,
                    "endpoint": ("/v1/chat/completions: system = family head text, user = session code + body text, "
                                 "decoded from the trace token ids; max_tokens = trace output; model thinks, "
                                 "reasoning deltas count as output; replies may end early at EOS")
                    if a.agentic_mode == "chat"
                    else "/v1/completions text prompt; ignore_eos requested (some gateways drop it)"},
        "interactive": {"endpoint": "/v1/chat/completions", "seed": a.inter_seed, "mean_gap_s": a.inter_gap_s,
                        "arrivals": "Poisson", "body_tokens": [a.inter_min, a.inter_max], "max_tokens": a.inter_out,
                        "n_arrivals": len(inter), "fresh": "unique 12-hex nonce first + random corpus slice",
                        "output_counting": "reasoning_content (or reasoning, counted once) + content deltas; "
                                           "completion_tokens from usage"},
        "sampling": SAMPLING, "max_inflight_cap": a.max_inflight,
        "cap_mechanism": "client-side asyncio.Semaphore shared by both classes; ttft_s from send, queue wait "
                         "recorded separately",
        "slo_owner": {"ttft_max_s": OWNER_TTFT, "tg_min_tok_s": OWNER_TG},
        "pd_state_polled": bool(a.pd_state), "pd_route_delta_whole_run": route_delta(pd0, pd1),
        "pd_background": {
            "samples": len(bg),
            "tt_running_p50_p95": T.pcts([x.get("tt_running") for x in bg], (0.5, 0.95)),
            "rtx_running_p50_p95": T.pcts([x.get("rtx_running") for x in bg], (0.5, 0.95)),
            "ours_inflight_p50_p95": T.pcts([x.get("ours_inflight") for x in bg], (0.5, 0.95)),
            "excess_running_over_ours_p50_p95_max": T.pcts(
                [max(0, (x.get("tt_running") or 0) + (x.get("rtx_running") or 0) - x["ours_inflight"]) for x in bg],
                (0.5, 0.95)),
            "note": "excess = TT running + RTX running - our in-flight; under P/D one request can be counted on "
                    "both engines briefly, and our queued-at-router requests are not running, so this is only a "
                    "rough background indicator; route-counter deltas minus our request count are the better one"},
        "our_requests_sent_whole_run": sum(1 for r in rows if "t_submit" in r),
        "notes": a.note, "summary": summ,
        "files": {"requests": os.path.basename(base + ".requests.jsonl"),
                  "pdstate": os.path.basename(base + ".pdstate.jsonl")},
    }
    with open(base + ".summary.json", "w") as f:
        json.dump(rec, f, indent=1)
    for c in ("agentic", "interactive"):
        s = summ[c]
        print(f"{a.config} {c}: sub={s['requests_submitted']} ok={s['requests_ok']} to={s['timeouts']} "
              f"err={s['errors_non_timeout']} TTFT50/95={s['ttft_s'].get('p50')}/{s['ttft_s'].get('p95')} "
              f"TG50/10={s['tg_tok_s_user'].get('p50')}/{s['tg_tok_s_user'].get('p10')} "
              f"gap50/95={s['max_gap_s'].get('p50')}/{s['max_gap_s'].get('p95')} "
              f"out/s={s['output_tok_per_s_completed_in_window']} SLO={s['owner_slo_frac']}")
    print("routes:", json.dumps(rec["pd_route_delta_whole_run"]), "inflight:", json.dumps(summ["client_inflight"]))
    print("summary:", base + ".summary.json")


if __name__ == "__main__":
    main()
