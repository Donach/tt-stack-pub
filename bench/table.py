#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print a markdown table (config x request class) from mixed-load summary JSONs.

Usage: table.py baseline.summary.json pd-split.summary.json ...
"""
import json
import sys

hdr = ("| config | class | req sub / ok | errors | timeouts | TTFT p50 / p95 s | TTFT incl. client queue p50 / p95 s "
       "| TG/user p50 / p10 tok/s | longest gap p50 / p95 s | out tok/s (completed in window) "
       "| out tok/s (streamed in window) | owner SLO | client in-flight mean / max |")


def main(paths):
    if not paths:
        raise SystemExit(__doc__)
    print(hdr)
    print("|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
    recs = []
    for p in paths:
        with open(p) as f:
            recs.append(json.load(f))
    for r in recs:
        inf = r["summary"]["client_inflight"]
        for c in ("agentic", "interactive", "all"):
            s = r["summary"][c]
            f = lambda d, k: d.get(k, "")  # noqa: E731
            print(f"| {r['config']} | {c} | {s['requests_submitted']} / {s['requests_ok']} | {s['errors_non_timeout']} | "
                  f"{s['timeouts']} | {f(s['ttft_s'], 'p50')} / {f(s['ttft_s'], 'p95')} | "
                  f"{f(s['ttft_incl_queue_s'], 'p50')} / {f(s['ttft_incl_queue_s'], 'p95')} | "
                  f"{f(s['tg_tok_s_user'], 'p50')} / {f(s['tg_tok_s_user'], 'p10')} | "
                  f"{f(s['max_gap_s'], 'p50')} / {f(s['max_gap_s'], 'p95')} | {s['output_tok_per_s_completed_in_window']} | "
                  f"{s['output_tok_per_s_streamed_in_window']} | {s['owner_slo_frac']} | "
                  f"{inf['mean']} / {inf['max_observed']} |")
    print()
    for r in recs:
        bg = (r.get("pd_background") or {}).get("excess_running_over_ours_p50_p95_max")
        print(r["config"], r["utc_start"], r["utc_end"], "pool:", (r["agentic"].get("pool_sha256") or "")[:12],
              "routes:", json.dumps(r.get("pd_route_delta_whole_run")),
              "ours_sent:", r.get("our_requests_sent_whole_run"), "bg:", json.dumps(bg),
              "fail:", r["summary"]["all"]["failures"])


if __name__ == "__main__":
    main(sys.argv[1:])
