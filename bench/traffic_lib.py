#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Session trace and statistics helpers for the mixed-load benchmark (bench/mixed.py).

This is the slim, public part of the lab's traffic driver. It holds:

- the agentic-pd-v1 session shape (percentiles below) and the seeded trace generator `make_trace`;
- the token pool reader `load_pool` (schema traffic-tokpool-v1, see bench/pool/build_pool.py);
- `family_heads` and `session_ids`, which turn a trace session into an exact token-id prompt;
- the percentile helpers that mixed.py uses in its summary.

A trace holds only session shapes (arrival time, turn sizes, output budgets, think times, pool offsets). It holds no
text. The text comes from the token pool. `make_trace` reads only the length of each pool document, so the public pool
(same document lengths as the pool we measured with) gives byte-identical traces.

Command line:
  python3 traffic_lib.py trace --doc-tokens agent-v1 --rate 2 --window-s 960 --seed 20261101 --out trace.json
  python3 traffic_lib.py hash trace.json
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import lzma
import math
import random
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Pct:
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    p99: float
    max: float


def sample(p: Pct, rng: random.Random) -> float:
    """Inverse CDF, linear between the given percentiles (no fitted distribution)."""
    qs = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0)
    vs = (p.p10, p.p25, p.p50, p.p75, p.p90, p.p99, p.max)
    u = rng.random()
    if u <= qs[0]:
        # below p10: linear from 0.6*p10 (a little spread keeps sessions distinct)
        return vs[0] * (0.6 + 0.4 * u / qs[0])
    i = min(bisect.bisect_left(qs, u), len(qs) - 1)
    q0, q1, v0, v1 = qs[i - 1], qs[i], vs[i - 1], vs[i]
    return v0 + (v1 - v0) * (u - q0) / (q1 - q0)


def gamma_gap(rate: float, burstiness: float, rng: random.Random) -> float:
    """Gap between arrivals. Shape 1.0 = Poisson."""
    if burstiness == 1.0:
        return rng.expovariate(rate)
    return rng.gammavariate(burstiness, 1.0 / (rate * burstiness))


MAX_MODEL_LEN = 131072

# The session shape of the agentic-pd-v1 profile: percentiles for output length, turn growth, turns per session,
# think/tool time and sub-agent fan-out. Start contexts are scaled so that every prompt fits a 131072-token context
# window. Do not change these values: every published trace and record depends on them.
PROFILE = {
    "name": "agentic-pd-v1",
    "source": "session-shape percentiles of the agentic-pd-v1 profile (bench/traffic_lib.py); start contexts scaled "
              "to max-model-len 131072",
    "max_ctx": MAX_MODEL_LEN - 4096 - 64,
    "families": {  # shared system/tool heads: identical in every session of the family (what makes prefix caches hot)
        "coding": {"share": 0.8, "head_tokens": 12288},
        "chat": {"share": 0.2, "head_tokens": 3072},
    },
    "classes": {
        # interactive: a session that arrives mid-conversation, i.e. a returning user whose context the server
        # does not hold
        "interactive": {
            "start_ctx": Pct(16_000, 30_000, 52_000, 80_000, 100_000, 115_000, 118_000),
            "turns": Pct(4, 8, 15, 30, 60, 120, 200),
            "output": Pct(106, 153, 273, 571, 1_245, 4_096, 4_096),  # capped at 4096
            "think_s": Pct(2, 5, 12, 30, 75, 120, 120),  # tool + think time, capped at 120 s
        },
        "subagent": {
            "start_ctx": Pct(6_000, 12_000, 21_300, 35_000, 55_400, 90_000, 96_000),
            "turns": Pct(3, 6, 13, 25, 42, 60, 60),
            "output": Pct(90, 130, 206, 450, 1_020, 4_096, 4_096),
            "think_s": Pct(1, 3, 8, 20, 45, 100, 120),
        },
    },
    "chat_start_ctx": Pct(4_000, 5_500, 8_000, 14_000, 22_000, 40_000, 48_000),
    "turn_growth": Pct(247, 398, 750, 1_565, 3_166, 12_310, 16_000),  # max capped at 16k
    # an arrival is an interactive session (p) or a sub-agent fan-out of k sessions
    "p_interactive": 0.4,
    "fanout": {1: 0.40, 2: 0.20, 3: 0.15, 4: 0.10, 6: 0.10, 8: 0.05},
}
PROFILES = {PROFILE["name"]: PROFILE}

# Token lengths of the 8 pool documents under the Qwen3.8-27B tokenizer. The public pool (bench/pool) has exactly
# these lengths, so `trace --doc-tokens agent-v1` and `trace --pool <public pool>` give the same trace.
AGENT_V1_DOC_TOKENS = (150256, 158633, 157225, 156452, 152069, 157254, 145793, 147066)


def mean_sessions_per_arrival(prof=PROFILE) -> float:
    f = prof["fanout"]
    return prof["p_interactive"] + (1 - prof["p_interactive"]) * sum(k * w for k, w in f.items())


# --------------------------------------------------------------------------------------------------------------------
# token pool

_POOL = {}


def load_pool(path):
    """Read a traffic-tokpool-v1 file: line 1 = JSON header, then one JSON list of token ids per document (xz)."""
    if path not in _POOL:
        with lzma.open(path, "rb") as f:
            raw = f.read()
        lines = raw.decode().splitlines()
        meta = json.loads(lines[0])
        docs = [json.loads(ln) for ln in lines[1:] if ln.strip()]
        with open(path, "rb") as f:
            meta["sha256"] = hashlib.sha256(f.read()).hexdigest()  # the .xz file
        # the decompressed content: stable even if another xz version compresses the same pool differently
        meta["content_sha256"] = hashlib.sha256(raw).hexdigest()
        _POOL[path] = (meta, docs)
    return _POOL[path]


# --------------------------------------------------------------------------------------------------------------------
# trace


def make_trace(rate_per_min: float, window_s: float, seed: int, burstiness: float = 1.0, pool_docs=None,
               prof=PROFILE) -> dict:
    """Sessions arriving on [0, window_s) at `rate_per_min` sessions per minute (fan-out groups count every session).

    Every random draw descends from `seed`, so a level's trace is identical for every system it is replayed against.
    Body text: docs 0..n-2 of the pool (contiguous slices, one per session); heads: the last doc.
    """
    rng = random.Random(seed)
    n_docs = len(pool_docs) if pool_docs else 8
    body_docs = list(range(n_docs - 1))
    doc_len = [len(d) for d in pool_docs] if pool_docs else [150_000] * n_docs
    head_doc = n_docs - 1
    # Nested, exact-rate levels: one master stream of arrivals is generated at a nominal rate, and a level takes its
    # first n = rate * window sessions, time-scaled so they span the window.
    n_target = max(1, int(round(rate_per_min * window_s / 60.0)))
    arr_rate = 1.0 / mean_sessions_per_arrival(prof)  # nominal: one session per second
    sessions = []
    t = gamma_gap(arr_rate, burstiness, rng)
    sid = 0
    fan_k, fan_w = zip(*prof["fanout"].items())
    while sid < n_target:
        if rng.random() < prof["p_interactive"]:
            group = [("interactive", 1)]
        else:
            k = rng.choices(fan_k, fan_w)[0]
            group = [("subagent", k)]
        cls, k = group[0]
        fam = "coding" if rng.random() < prof["families"]["coding"]["share"] else "chat"  # one family per group
        for j in range(k):
            c = prof["classes"][cls]
            head = prof["families"][fam]["head_tokens"]
            start = int(sample(prof["chat_start_ctx"] if fam == "chat" else c["start_ctx"], rng))
            start = max(start, head + 512)
            n_turns = max(1, int(round(sample(c["turns"], rng))))
            turns = []
            ctx = start
            for i in range(n_turns):
                out = max(16, int(sample(c["output"], rng)))
                if ctx + out > prof["max_ctx"]:
                    break
                think = sample(c["think_s"], rng)
                turns.append({"prompt_tokens": ctx, "max_tokens": out, "think_s": round(think, 3)})
                ctx = ctx + out + int(sample(prof["turn_growth"], rng))  # next prompt: + the reply + the tool result
            if not turns:
                continue
            body_need = turns[-1]["prompt_tokens"] - head
            d = rng.choice(body_docs)
            if body_need > doc_len[d] - 16:
                # trim turns that would need more text than one document holds (never wrap: no pasted repeats)
                turns = [x for x in turns if x["prompt_tokens"] - head <= doc_len[d] - 16]
                body_need = turns[-1]["prompt_tokens"] - head if turns else 0
                if not turns:
                    continue
            off = rng.randrange(0, max(1, doc_len[d] - body_need - 8))
            sessions.append({"sid": sid, "group_t": round(t, 3), "t": t, "fan_j": j, "class": cls,
                             "family": fam, "fanout": k, "head_tokens": head, "doc": d, "offset": off,
                             "code": rng.randrange(16 ** 6), "turns": turns})
            sid += 1
            if sid >= n_target:
                break
        t += gamma_gap(arr_rate, burstiness, rng)
    t_next = t + gamma_gap(arr_rate, burstiness, rng)
    scale = window_s / t_next  # the (n+1)-th arrival would land exactly at the window end
    for s in sessions:
        s["t"] = round(s["t"] * scale + 0.05 * s.pop("fan_j"), 3)  # fan-out siblings 50 ms apart
        s["group_t"] = round(s["group_t"] * scale, 3)
    return {"schema": "traffic-trace-v1", "profile": prof["name"], "seed": seed, "rate_sessions_per_min": rate_per_min,
            "window_s": window_s, "burstiness": burstiness, "head_doc": head_doc, "sessions": sessions,
            "n_sessions": len(sessions), "n_turns": sum(len(s["turns"]) for s in sessions)}


def trace_hash(tr: dict) -> str:
    return hashlib.sha256(json.dumps(tr["sessions"], sort_keys=True).encode()).hexdigest()[:16]


def session_ids(s: dict, pool_docs, head_doc: int, n_tokens: int, fam_heads: dict) -> list[int]:
    """Token ids of a session's prompt of length n_tokens: family head + 8-token session code + body slice."""
    head = fam_heads[s["family"]]
    code = [1000 + ((s["code"] >> (4 * i)) & 0xF) * 7 + i for i in range(8)]  # plain-text ids, distinct per session
    body = pool_docs[s["doc"]][s["offset"]: s["offset"] + (n_tokens - len(head) - 8)]
    ids = head + code + body
    assert len(ids) == n_tokens, (len(ids), n_tokens)
    return ids


def family_heads(pool_docs, head_doc: int, prof=PROFILE) -> dict:
    d = pool_docs[head_doc]
    return {"coding": d[: prof["families"]["coding"]["head_tokens"]],
            "chat": d[60_000: 60_000 + prof["families"]["chat"]["head_tokens"]]}


# --------------------------------------------------------------------------------------------------------------------
# statistics


def pcts(vals, qs=(0.5, 0.9, 0.95, 0.99)) -> dict:
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {}
    out = {}
    for q in qs:
        i = min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))
        out[f"p{int(q * 100)}"] = round(v[i], 4)
    out["max"] = round(v[-1], 4)
    out["mean"] = round(sum(v) / len(v), 4)
    out["n"] = len(v)
    return out


def low_pcts(vals) -> dict:
    """For rates (higher is better): p50 and the bad tail p10 / p5."""
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {}
    at = lambda q: round(v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))], 3)  # noqa: E731
    return {"p50": at(0.5), "p10": at(0.1), "p5": at(0.05), "min": round(v[0], 3),
            "mean": round(sum(v) / len(v), 3), "n": len(v)}


def inflight_summary(ev, t0, lo, hi):
    """Time-weighted in-flight level over [t0+lo, t0+hi) from (+1/-1) events."""
    ev = sorted(ev)
    level = 0
    dwell = {}
    prev = t0 + lo
    for t, d in ev:
        tt = min(max(t, t0 + lo), t0 + hi)
        if tt > prev:
            dwell[level] = dwell.get(level, 0.0) + (tt - prev)
            prev = tt
        level += d
    if t0 + hi > prev:
        dwell[level] = dwell.get(level, 0.0) + (t0 + hi - prev)
    tot = sum(dwell.values()) or 1.0
    mean = sum(k * v for k, v in dwell.items()) / tot
    return {"mean": round(mean, 3), "max": max(dwell) if dwell else 0,
            "share": {str(k): round(v / tot, 4) for k, v in sorted(dwell.items())}}


# --------------------------------------------------------------------------------------------------------------------
# command line


def cmd_trace(a):
    if a.pool:
        meta, docs = load_pool(a.pool)
    else:
        lens = AGENT_V1_DOC_TOKENS if a.doc_tokens == "agent-v1" else [int(x) for x in a.doc_tokens.split(",")]
        docs = [range(n) for n in lens]  # make_trace only reads len()
    tr = make_trace(a.rate, a.window_s, a.seed, a.burstiness, docs, PROFILES[a.profile])
    tr["doc_tokens"] = [len(d) for d in docs]
    with open(a.out, "w") as f:
        json.dump(tr, f)
    nt = [t for s in tr["sessions"] for t in s["turns"]]
    print(f"trace {a.out}: {tr['n_sessions']} sessions, {tr['n_turns']} turns, sha {trace_hash(tr)}; prompt p50 "
          f"{pcts([t['prompt_tokens'] for t in nt]).get('p50')} out p50 {pcts([t['max_tokens'] for t in nt]).get('p50')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace", help="generate a seeded session trace")
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--pool", help="token pool (only its document lengths are read)")
    g.add_argument("--doc-tokens", help="'agent-v1' or a comma list of document token lengths")
    t.add_argument("--profile", default=PROFILE["name"], choices=sorted(PROFILES))
    t.add_argument("--rate", type=float, required=True, help="sessions per minute")
    t.add_argument("--window-s", type=float, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--burstiness", type=float, default=1.0)
    t.add_argument("--out", required=True)
    h = sub.add_parser("hash", help="print the trace hash that summaries record")
    h.add_argument("trace")
    a = ap.parse_args(argv)
    if a.cmd == "trace":
        cmd_trace(a)
    else:
        with open(a.trace) as f:
            print(trace_hash(json.load(f)))


if __name__ == "__main__":
    sys.exit(main())
