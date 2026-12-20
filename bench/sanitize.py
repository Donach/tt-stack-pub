#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Remove endpoint URLs, host names and addresses from a benchmark summary before you share it.

Input kinds:
- a mixed-load summary (bench/mixed.py, schema mixed-load-window-v1);
- a llm-inference-bench result (llm_decode_bench.py --output, from bench/localmaxxing.sh).

What it does:
- drops the keys url, client_host, pd_state_url, server_url, hostname, uname, env, gateway_key, routing_info;
- replaces URLs, IPv4/IPv6 addresses, host:port pairs, this machine's host name and every --redact value in every
  string with "<redacted>";
- for a mixed-load summary, checks the result against bench/schema/mixed-load-window-v1.schema.json (needs the
  Python package jsonschema; skipped with a warning when it is missing).

Usage:
  sanitize.py RUN.summary.json -o RUN.shared.json [--redact my-gpu-box --redact 10.0.0.0]
  sanitize.py --check RUN.shared.json        (exit 1 if anything still looks like a host or the schema fails)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = os.path.join(HERE, "schema", "mixed-load-window-v1.schema.json")
TOOL = "bench/sanitize.py v1"
DROP_KEYS = {"url", "client_host", "pd_state_url", "server_url", "hostname", "uname", "env", "gateway_key",
             "routing_info"}
PATTERNS = [
    re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>)]+"),  # URLs
    re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![\d.])"),  # IPv4 (+port)
    re.compile(r"\[?\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b\]?(?::\d+)?"),  # IPv6 (+port)
    re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}:\d{2,5}\b"),  # name.domain:port
    re.compile(r"\blocalhost:\d{2,5}\b"),
    re.compile(r"\b[a-zA-Z0-9-]+\.(?:ts\.net|local|lan|internal|home|corp)\b"),  # private DNS names
]


class Scrubber:
    def __init__(self, extra):
        self.words = [w for w in extra if w]
        self.count = 0
        self.removed = set()

    def text(self, s: str) -> str:
        out = s
        for rx in PATTERNS:
            out = rx.sub("<redacted>", out)
        for w in self.words:
            out = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(w) + r"(?![A-Za-z0-9_-])", "<redacted>", out)
        if out != s:
            self.count += 1
        return out

    def walk(self, x, path=""):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                if k in DROP_KEYS:
                    self.removed.add(f"{path}.{k}".lstrip("."))
                    continue
                out[self.text(k) if isinstance(k, str) else k] = self.walk(v, f"{path}.{k}")
            return out
        if isinstance(x, list):
            return [self.walk(v, path + "[]") for v in x]
        if isinstance(x, str):
            return self.text(x)
        return x


def leftovers(x, words) -> list[str]:
    """Strings that still look like an address or a redact word."""
    bad = []

    def go(v):
        if isinstance(v, dict):
            for k, w in v.items():
                if k in DROP_KEYS:
                    bad.append(f"key {k}")
                go(k)
                go(w)
        elif isinstance(v, list):
            for w in v:
                go(w)
        elif isinstance(v, str):
            if any(rx.search(v) for rx in PATTERNS) or any(w and w in v for w in words):
                bad.append(v[:120])
    go(x)
    return bad


def validate(rec) -> list[str]:
    if rec.get("schema") != "mixed-load-window-v1":
        return []
    try:
        import jsonschema
    except ImportError:
        print("warning: python package jsonschema not found; schema check skipped", file=sys.stderr)
        return []
    with open(SCHEMA) as f:
        schema = json.load(f)
    v = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}" for e in v.iter_errors(rec)]


def sanitize(rec, extra):
    words = list(extra)
    host = socket.gethostname()
    if host and host not in ("localhost",) and len(host) > 2:
        words.append(host)
        words.append(host.split(".")[0])
    for k in ("client_host",):
        if isinstance(rec.get(k), str):
            words.append(rec[k])
    if isinstance((rec.get("startup_diagnostics") or {}).get("hostname"), str):
        words.append(rec["startup_diagnostics"]["hostname"])
    sc = Scrubber(sorted(set(words), key=lambda w: (-len(w), w)))
    had_pd = bool(rec.get("pd_state_url"))
    out = sc.walk(rec)
    if rec.get("schema") == "mixed-load-window-v1" and "pd_state_polled" not in out:
        out["pd_state_polled"] = had_pd
    if isinstance(out.get("metadata"), dict) and "server" in out["metadata"]:
        out["metadata"]["server"] = "<redacted>"
        sc.removed.add("metadata.server (value)")
    out["sanitized"] = {"tool": TOOL, "removed_keys": sorted(sc.removed), "redacted_strings": sc.count}
    return out, words


def main():
    ap = argparse.ArgumentParser(description="Strip URLs, hosts and addresses from a benchmark summary.")
    ap.add_argument("input")
    ap.add_argument("-o", "--out", help="output file (default: INPUT with .shared.json)")
    ap.add_argument("--redact", action="append", default=[], help="extra word to remove (host name, user name)")
    ap.add_argument("--check", action="store_true", help="only check INPUT; exit 1 on a problem")
    a = ap.parse_args()
    with open(a.input) as f:
        rec = json.load(f)
    if a.check:
        probs = leftovers({k: v for k, v in rec.items()}, a.redact) + validate(rec)
        if "sanitized" not in rec:
            probs.append("no 'sanitized' block: run sanitize.py without --check first")
        for p in probs:
            print("problem:", p)
        print("ok" if not probs else f"{len(probs)} problem(s)")
        return 1 if probs else 0
    out, words = sanitize(rec, a.redact)
    probs = leftovers({k: v for k, v in out.items() if k != "sanitized"}, words) + validate(out)
    dst = a.out or (a.input[:-5] if a.input.endswith(".json") else a.input) + ".shared.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {dst}: removed keys {out['sanitized']['removed_keys']}, "
          f"{out['sanitized']['redacted_strings']} string(s) changed")
    for p in probs:
        print("problem:", p)
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
