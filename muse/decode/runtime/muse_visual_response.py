"""Relay vLLM's token response as OpenAI chat after the media import is confirmed."""

import json
from pathlib import Path
import re

import httpx
from anyio import CancelScope
from fastapi.responses import JSONResponse, Response, StreamingResponse


VISION_MAX_INLINE_BYTES = 64 << 20
_INLINE_IMAGE_TYPES = {"data:image/jpeg;base64", "data:image/png;base64",
                       "data:image/webp;base64", "data:image/gif;base64"}
_INLINE_VIDEO_TYPES = {"data:video/mp4;base64", "data:video/jpeg;base64"}
_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}", re.ASCII)


class PrivateVisionEndpoints:
    """Keep the internal vLLM render, derender and raw generation APIs local."""

    def __init__(self, app):
        self.app = app
        print("MUSE_RTX_PRIVATE_VISION engaged", flush=True)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"].rstrip("/")
            client = scope.get("client")
            private = path.startswith("/inference/") or path.endswith(("/render", "/derender"))
            if private and (client is None or client[0] not in ("127.0.0.1", "::1")):
                await JSONResponse({"detail": "Not Found"}, status_code=404)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def has_media(body: dict) -> bool:
    media_types = ("image_url", "video_url", "input_image", "input_video", "image_embeds", "video_embeds")
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict)
        and (part.get("type") in media_types or "image_url" in part or "video_url" in part)
        for msg in messages if isinstance(msg, dict) and isinstance(msg.get("content"), list)
        for part in msg["content"]
    )


def validate_inline_media(body: dict) -> None:
    """Keep media fetching inside the submitted payload, as on Qwen's split route."""
    data_urls = []
    total_bytes = 0
    for msg in body["messages"]:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if not isinstance(part, dict):
                raise ValueError("Invalid Muse chat content")
            kind = part.get("type")
            if kind in ("text", "input_text", "output_text", "refusal", "thinking"):
                if "image_url" in part or "video_url" in part:
                    raise ValueError("Media needs an image_url or video_url content part")
                continue
            if kind not in ("image_url", "video_url"):
                raise ValueError("Muse accepts image_url and video_url media parts")
            source = part.get(kind)
            url = source.get("url") if isinstance(source, dict) else None
            if not isinstance(url, str):
                raise ValueError("Muse vision needs an inline data URL")
            total_bytes += len(url)
            if total_bytes > VISION_MAX_INLINE_BYTES:
                raise ValueError("Inline media exceeds the Muse request size limit")
            data_urls.append((kind, url))
    for kind, url in data_urls:
        mime, _, encoded = url.partition(",")
        allowed = _INLINE_IMAGE_TYPES if kind == "image_url" else _INLINE_VIDEO_TYPES
        if mime not in allowed:
            raise ValueError("Muse vision accepts inline images, MP4 and JPEG sequences")
        payloads = encoded.split(",") if mime == "data:video/jpeg;base64" else [encoded]
        if any(len(part) % 4 or _BASE64.fullmatch(part) is None for part in payloads):
            raise ValueError("Invalid base64 media data")


def visual_import_status(path: Path, tp: int) -> str | None:
    if path.with_suffix(".cached.ack").is_file():
        return "cached"
    if all(path.with_suffix(f".rank{rank}.ack").is_file() for rank in range(tp)):
        return "imported"
    return None


def visual_error(message: str, *, status_code: int = 502) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "vision_route_error"}}, status_code=status_code)


def derender_context(body: dict, tokens: list[int]) -> dict:
    # The parser needs chat and tool options, but it does not decode media.
    # Do not copy the full inline media into every streaming chunk.
    messages = [
        dict(msg, content=[
            part for part in msg["content"]
            if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}
        ]) if isinstance(msg.get("content"), list) else msg
        for msg in body["messages"]
    ]
    return {
        "model": body.get("model"),
        "prompt_tokens": len(tokens),
        "prompt_token_ids": tokens,
        "chat_request": dict(body, messages=messages),
    }


async def _next_token_event(lines):
    async for line in lines:
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                return None
            event = json.loads(payload)
            if "error" in event:
                raise ValueError("RTX returned an error during vision generation")
            return event
    raise ValueError("RTX vision stream ended without a final event")


class _VisualStream(StreamingResponse):
    def __init__(self, chunks, upstream, headers):
        super().__init__(chunks, media_type="text/event-stream", headers=headers)
        self.upstream = upstream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.upstream.aclose()


async def relay_visual(
    http: httpx.AsyncClient, decode: dict, body: dict, path: Path, *, tensor_parallel: int,
) -> Response:
    """The first successful output event is the fence for import receipts."""
    context = derender_context(body, decode["token_ids"])
    request = http.build_request("POST", "/inference/v1/generate", json=decode)
    stream = bool(decode.get("stream"))
    handed_off = False
    upstream = await http.send(request, stream=stream)
    try:
        if not upstream.is_success:
            return visual_error("RTX rejected the prepared vision request", status_code=upstream.status_code)
        if stream:
            lines = upstream.aiter_lines()
            first = await _next_token_event(lines)
            if first is None:
                return visual_error("RTX sent no vision output")
        confirmation = visual_import_status(path, tensor_parallel)
        if confirmation is None:
            return visual_error("RTX vision handoff was not confirmed")
        headers = {"x-pd-handoff-id": path.stem, "x-pd-route": "tt", "x-pd-vision-prefix": confirmation}
        if not stream:
            result = await http.post("/v1/chat/completions/derender", json={
                **context, "stream": False, "generate_response": upstream.json(),
            })
            if not result.is_success:
                return visual_error("Could not format the vision response")
            return Response(result.content, media_type="application/json", headers=headers)

        async def chunks():
            event = first
            state = None
            try:
                while event is not None:
                    result = await http.post("/v1/chat/completions/derender", json={
                        **context, "stream": True, "generate_chunk": event, "stream_state": state,
                    })
                    result.raise_for_status()
                    payload = result.json()
                    state = payload["stream_state"]
                    if payload.get("chunk") is not None:
                        yield f"data: {json.dumps(payload['chunk'], separators=(',', ':'))}\n\n"
                    event = await _next_token_event(lines)
                yield "data: [DONE]\n\n"
            except (httpx.HTTPError, ValueError, KeyError):
                yield 'data: {"error":{"message":"Vision stream interrupted","type":"vision_route_error"}}\n\n'
        response = _VisualStream(chunks(), upstream, headers)
        handed_off = True
        return response
    finally:
        if not handed_off:
            with CancelScope(shield=True):
                await upstream.aclose()
