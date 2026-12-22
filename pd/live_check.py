#!/usr/bin/env python3
"""Live check of the router's RTX-only path against the real RTX decode service. Writes one bench/runs record.

What it checks (no speed claim beyond the client-side timings it records):
  1. tokenization: the router's HF tokenizer + chat template give the same ids as the RTX server's /tokenize, over a
     set of chat shapes (plain, multi-turn, thinking off, tools, list content) and a raw completion prompt;
  2. a short chat request through the router, non-streaming and streaming (SSE pass-through, usage chunk), at the
     recommended sampling T=1.0 top_p 0.95 top_k 20; the router's prompt-token count equals the server's usage;
  3. a two-turn session (~3k tokens, then +~0.6k): the router's held-prefix estimate for turn 2 against the RTX
     server's own prefix-cache hit counter delta (vllm:prefix_cache_hits_total).

    python3 live_check.py --router http://127.0.0.1:8790 --rtx http://DECODE_HOST:8765 --tokenizer DIR \
        --router-log router.log --out bench/runs/pd-router-live-<utc>.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenize_hf import HFTokenizer  # noqa: E402

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
NOTHINK = {"enable_thinking": False}

# Text used for the two-turn prefix-cache check. In a repository checkout the public docs
# provide it; an installed decode host (pd-split/router/live_check.py) uses this built-in
# public text instead, so the check does not depend on private design notes.
_BUILTIN_CORPUS = """\
Prefill/decode disaggregation runs the prompt on one engine and the token generation on another.
The prefill engine reads the prompt and builds the KV cache; a transport moves the attention KV,
the recurrent state of hybrid layers, and the draft-layer KV to the decode engine, which continues
from the imported state. On a Tenstorrent prefill engine the KV cache is kept in packed block-float
tiles, and the decode engine converts those tiles into its own paged cache layout as it imports them.
The handoff is pipelined by token block: each completed block is sent while the next block is still
being computed. A bounded broker arena holds frames until the decode workers release them, and a
checksum on every frame detects corruption. The decode engine computes the last prompt token from
the imported state so the first output token is sampled without a long decode-side prefill.
"""


def post(url, body, headers=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        return json.loads(data), dict(r.headers), time.monotonic() - t0


def stream(url, body, headers=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    t0 = time.monotonic()
    first, usage, text, raw = None, None, [], b""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        hdr = dict(r.headers)
        for line in r:
            raw += line
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                if piece and first is None:
                    first = time.monotonic() - t0
                text.append(piece)
    return {"ttft_s": first, "total_s": time.monotonic() - t0, "usage": usage, "text": "".join(text),
            "done": raw.rstrip().endswith(b"[DONE]"), "headers": hdr, "bytes": len(raw)}


def metric(rtx, name):
    with urllib.request.urlopen(rtx + "/metrics", timeout=10) as r:
        for line in r.read().decode().splitlines():
            if line.startswith(name + "{"):
                return float(line.rsplit(" ", 1)[1])
    return None


def tokenize_cases(model):
    tool = {"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                             "parameters": {"type": "object", "properties": {
                                                 "path": {"type": "string"}}, "required": ["path"]}}}
    return [
        ("plain", {"messages": [{"role": "user", "content": "hi"}]}),
        ("system+user", {"messages": [{"role": "system", "content": "You are terse."},
                                      {"role": "user", "content": "What is 2+2? Explain ünïcödé & 漢字."}]}),
        ("multi-turn", {"messages": [{"role": "system", "content": "You are terse."},
                                     {"role": "user", "content": "What is 2+2?"},
                                     {"role": "assistant", "content": "4"},
                                     {"role": "user", "content": "And 3+3?"}]}),
        ("thinking-off", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": NOTHINK}),
        ("tools", {"messages": [{"role": "user", "content": "open README.md"}], "tools": [tool]}),
        ("list-content", {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one"},
                                                                    {"type": "text", "text": "part two"}]}]}),
    ]


def _repo_root():
    for p in (HERE, *HERE.parents):
        if (p / "docs" / "pd-handoff.md").exists():
            return p
    return None


def corpus(chars):
    root = _repo_root()
    if root is not None:
        names = ("architecture.md", "pd-handoff.md", "configuration.md")
        t = "\n\n".join((root / "docs" / n).read_text() for n in names if (root / "docs" / n).exists())
    else:
        t = ""
    if len(t) < chars:
        t = (t + "\n\n" + _BUILTIN_CORPUS) if t else _BUILTIN_CORPUS
    return (t * (chars // len(t) + 1))[:chars]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", required=True)
    ap.add_argument("--rtx", required=True)
    ap.add_argument("--model", default="pdrtx")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--router-log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tok = HFTokenizer(a.tokenizer)
    rec = {"schema": "pd-router-live/v1", "kind": "MEASURED", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "what": "pd-router RTX-only path vs the live RTX decode service (pd-rtx-decode, svc-final arm)",
           "router": a.router, "rtx": a.rtx, "model": a.model, "tokenizer": a.tokenizer, "sampling": SAMPLING,
           "caveats": ["client-side timings from the operator host; n=1; no speed claim",
                       "TT handoff path not exercised (router --tt-handoff off)"]}

    # 1. tokenization
    tk = []
    for name, b in tokenize_cases(a.model):
        srv, _, _ = post(a.rtx + "/tokenize", {"model": a.model, "add_generation_prompt": True, **b})
        mine = tok.chat_ids(b)
        tk.append({"case": name, "n_server": len(srv["tokens"]), "n_router": len(mine), "equal": srv["tokens"] == mine})
    s = "The quick brown fox — 42 tokens? ünïcödé\n\tindent"
    srv, _, _ = post(a.rtx + "/tokenize", {"model": a.model, "prompt": s})
    tk.append({"case": "completion-prompt", "n_server": len(srv["tokens"]), "n_router": len(tok.text_ids(s)),
               "equal": srv["tokens"] == tok.text_ids(s)})
    rec["tokenize"] = tk
    rec["tokenize_all_equal"] = all(x["equal"] for x in tk)

    log_off = Path(a.router_log).stat().st_size if Path(a.router_log).exists() else 0
    reqs = []
    # 2. short chat, non-stream and stream
    m = [{"role": "user", "content": "In one sentence: why does prefill cost more than a decode step?"}]
    body = {"model": "qwen3.8-27b-pd", "messages": m, "max_tokens": 64, "chat_template_kwargs": NOTHINK, **SAMPLING}
    r, hdr, dt = post(a.router + "/v1/chat/completions", body)
    reqs.append({"name": "short-nonstream", "route_header": hdr.get("x-pd-route"), "client_total_s": round(dt, 3),
                 "usage": r.get("usage"), "router_prompt_tokens": len(tok.chat_ids(body)),
                 "finish_reason": r["choices"][0].get("finish_reason"),
                 "text_head": (r["choices"][0]["message"].get("content") or "")[:160]})
    st = stream(a.router + "/v1/chat/completions",
                {**body, "stream": True, "stream_options": {"include_usage": True}})
    reqs.append({"name": "short-stream", "route_header": st["headers"].get("x-pd-route"),
                 "client_ttft_s": round(st["ttft_s"], 3) if st["ttft_s"] else None,
                 "client_total_s": round(st["total_s"], 3), "usage": st["usage"], "sse_done": st["done"],
                 "sse_bytes": st["bytes"], "text_head": st["text"][:160]})

    # 3. two-turn session: router held estimate vs the server's prefix-cache hits
    sid = {"x-session-id": f"live-{int(time.time())}"}
    salt = f"[session {sid['x-session-id']}]\n"
    t1 = [{"role": "system", "content": salt + "You answer questions about this design document.\n\n" + corpus(11000)},
          {"role": "user", "content": "What link speed was measured between the two hosts? One line."}]
    sess = []
    for turn, msgs in enumerate([t1, None], 1):
        if msgs is None:
            msgs = t1 + [{"role": "assistant", "content": prev_answer},
                         {"role": "user", "content": corpus(13500)[11000:] + "\n\nWhat does this added part say? "
                                                                              "Two lines."}]
        b = {"model": "qwen3.8-27b-pd", "messages": msgs, "max_tokens": 48, "chat_template_kwargs": NOTHINK,
             **SAMPLING}
        h0, q0 = metric(a.rtx, "vllm:prefix_cache_hits_total"), metric(a.rtx, "vllm:prefix_cache_queries_total")
        st = stream(a.router + "/v1/chat/completions", {**b, "stream": True, "stream_options": {"include_usage": True}},
                    headers=sid)
        h1, q1 = metric(a.rtx, "vllm:prefix_cache_hits_total"), metric(a.rtx, "vllm:prefix_cache_queries_total")
        prev_answer = st["text"]
        sess.append({"turn": turn, "route_header": st["headers"].get("x-pd-route"), "usage": st["usage"],
                     "client_ttft_s": round(st["ttft_s"], 3) if st["ttft_s"] else None,
                     "client_total_s": round(st["total_s"], 3), "server_prefix_hits_delta": h1 - h0,
                     "server_prefix_queries_delta": q1 - q0})
    rec["requests"] = reqs
    rec["session"] = sess

    time.sleep(0.5)
    lines = Path(a.router_log).read_text()[log_off:].splitlines()
    rec["router_log"] = [json.loads(l) for l in lines if l.strip()]
    ses_logs = [l for l in rec["router_log"] if l.get("session") == "h:" + sid["x-session-id"]]
    if len(ses_logs) == 2:
        rec["held_check"] = {"router_held_turn2": ses_logs[1]["held"], "router_lcp_turn2": ses_logs[1]["held_lcp"],
                             "server_hits_turn2": sess[1]["server_prefix_hits_delta"],
                             "prompt_tokens_turn2": ses_logs[1]["prompt_tokens"]}
    rec["usage_matches_router_count"] = all(
        (l.get("usage") or {}).get("prompt_tokens") == l.get("prompt_tokens") for l in rec["router_log"])
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
