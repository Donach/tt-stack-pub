#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plumbing mock for a dry run of mixed.py: a fake OpenAI-compatible server.

/v1/completions streams text chunks. /v1/chat/completions streams reasoning deltas (sent in both `reasoning` and
`reasoning_content`, as some gateways do) and then content deltas. Each chunk carries 3 tokens, like a server with
multi-token prediction. Speed: prompt length / --pp seconds before the first token, then --tg tokens per second.
It does not run a model and its numbers mean nothing; it only proves that the client, the summary and the table work.

Usage: mock.py [PORT] [--pp 20000] [--tg 60]
"""
import argparse
import asyncio
import json

from aiohttp import web

state = {"running": 0, "max": 0, "requests": 0}


def make_app(pp, tg):
    async def handle(request):
        body = await request.json()
        chat = "messages" in body
        n_in = len(json.dumps(body.get("messages") or body.get("prompt"))) // 4
        n_out = int(body.get("max_tokens", 16))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        state["running"] += 1
        state["requests"] += 1
        state["max"] = max(state["max"], state["running"])
        try:
            await asyncio.sleep(n_in / pp)
            sent = 0
            while sent < n_out:
                k = min(3, n_out - sent)
                await asyncio.sleep(k / tg)
                sent += k
                if chat:
                    d = ({"reasoning": " r" * k, "reasoning_content": " r" * k} if sent < n_out * 0.8
                         else {"content": " c" * k})
                    ev = {"model": "mock", "choices": [{"index": 0, "delta": d}],
                          "extra_fields": {"routing_info": {"key": "mock-key"}}}
                else:
                    ev = {"model": "mock", "choices": [{"index": 0, "text": " x" * k}]}
                await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            ev = {"choices": [{"index": 0, "finish_reason": "length"}],
                  "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}}
            await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\ndata: [DONE]\n\n")
        finally:
            state["running"] -= 1
        return resp

    async def st(request):
        return web.json_response({"mock_max_concurrent": state["max"], "mock_requests": state["requests"]})

    async def router_stats(request):  # the shape of the P/D router's /router/stats, route counters only
        return web.json_response({"routes": {"mock": state["requests"]}, "handoff_request_failures": 0})

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/v1/completions", handle)
    app.router.add_post("/v1/chat/completions", handle)
    app.router.add_get("/state", st)
    app.router.add_get("/router/stats", router_stats)
    return app


def main():
    ap = argparse.ArgumentParser(description="mock OpenAI-compatible streaming server for mixed.py dry runs")
    ap.add_argument("port", nargs="?", type=int, default=18089)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--pp", type=float, default=20000.0, help="fake prefill speed, tokens/s")
    ap.add_argument("--tg", type=float, default=60.0, help="fake decode speed per request, tokens/s")
    a = ap.parse_args()
    web.run_app(make_app(a.pp, a.tg), host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
