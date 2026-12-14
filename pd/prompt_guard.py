"""Refuse prompt-logprob requests before they reach the RTX engine (PD-SPLIT-DESIGN §8.9, round 2).

Why: vLLM computes prompt logprobs as full-vocabulary logits for every prompt token of a prefill chunk (all-gathered
over TP: [chunk, 248,320]). On the 10 GB 3080s at gpu_memory_utilization 0.85 a 4k-token prompt asked for 486 MiB with
121 MiB free, and the OOM inside sample_tokens killed the engine (pd-e2e 2026-10-31 21:43 CET). vLLM 0.32 has no
flag that disables prompt logprobs (`--max-logprobs` caps the top-k count, not the prompt side), so the guard sits in
front: the router refuses them, and the engine's own API server refuses them through `vllm serve --middleware
prompt_guard.middleware` (tools/pd-split/rtx/decode-serve.sh, GUARD=1).

A request asks for prompt logprobs when (vLLM 0.32 protocol.to_sampling_params):
  /v1/completions       prompt_logprobs is set, or echo is true and logprobs is set;
  /v1/chat/completions  prompt_logprobs is set, or echo is true (top_logprobs defaults to 0, which still computes).
Requests that ask for logprobs of SAMPLED tokens only are unaffected.
"""

from __future__ import annotations

import json
import logging
import sys

log = logging.getLogger("pd.prompt_guard")

MESSAGE = ("prompt logprobs are disabled on this decode engine: computing them materializes full-vocabulary logits "
           "for every prompt token and runs the 10 GB GPUs out of memory (P/D split, PD-SPLIT-DESIGN §8.9)")


def asks_prompt_logprobs(path: str, body: dict) -> str | None:
    """The field that makes this request compute prompt logprobs, or None."""
    if not isinstance(body, dict):
        return None
    if body.get("prompt_logprobs") is not None:
        return "prompt_logprobs"
    if body.get("echo"):
        if path.endswith("/chat/completions"):
            if body.get("top_logprobs", 0) is not None:
                return "echo (chat: top_logprobs -> prompt_logprobs)"
        elif body.get("logprobs") is not None:
            return "echo + logprobs"
    return None


def error_body(why: str) -> dict:
    return {"error": {"message": f"{MESSAGE}; refused field: {why}", "type": "invalid_request_error",
                      "param": "prompt_logprobs", "code": 400}}


GUARDED = ("/v1/completions", "/v1/chat/completions")
_BANNER = False


def banner(where: str) -> None:
    global _BANNER
    if not _BANNER:
        _BANNER = True
        print(f"PD_PROMPT_GUARD engaged ({where}): prompt-logprob requests are refused with HTTP 400", file=sys.stderr,
              flush=True)


async def middleware(request, call_next):
    """Starlette http middleware for `vllm serve --middleware prompt_guard.middleware`."""
    banner("engine middleware")
    if request.method == "POST" and request.url.path in GUARDED:
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        why = asks_prompt_logprobs(request.url.path, body)
        if why:
            from starlette.responses import JSONResponse

            log.warning("PD_PROMPT_GUARD refused %s (%s)", request.url.path, why)
            return JSONResponse(error_body(why), status_code=400)
    return await call_next(request)


if "vllm" in sys.modules:  # imported by `vllm serve --middleware`: say so at boot, not at the first request
    banner("engine middleware")
