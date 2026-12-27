#!/usr/bin/env python3
"""OpenAI-compatible P/D router for Muse Glimmer 1.5 (TT Blackhole prefill -> 40GbE -> RTX 3080 TP=4 decode).

Routes:
  - Short prompts (< PD_MIN_TOKENS, default 2048): forwarded directly to local RTX decode (`127.0.0.1:8765`).
  - Long prompts (>= PD_MIN_TOKENS): routed by estimated TT queue + handoff cost vs local RTX prefix miss cost.
    A TT request prefills tokens[:-1] (N-1 rule) on the Tenstorrent prefill host via
    Protocol V2 zero-copy 40GbE TCP streaming, writes the FP8 KV payload to `/dev/shm/muse-pd/<id>.bin`,
    and forwards the full prompt to RTX with the exported length in `kv_transfer_params`.
  - MUSE_PD_TT_HANDOFF_BLOCK_TOKENS aligns the exported prefix to a complete RTX cache block.
    RTX computes the remaining prompt tokens. Zero keeps the N-1 rule.
  - Automatic fail-safe fallback to local RTX prefill if TT is unreachable or errors.
  - MUSE_PD_RTX_DECODE_PREFILL_WEIGHT (default 0) adds a bounded routing bias
    toward TT while this router observes RTX streaming decodes.
  - MUSE_PD_TT_FIRST=1 sends every compatible prefill to TT first.
    MUSE_PD_TT_FIRST_QUEUE_SECONDS (default 10) bounds the admission wait.
    Queue overflow uses RTX only when the engine and this listener are idle.
    TT outages return a retryable 503.
  - MUSE_PD_TT_QUEUE=sjf reuses the P/D TT gate to prefer the shortest export.
    At MUSE_PD_TT_QUEUE_AGING_S (default 60), waiters take precedence in arrival order.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import mmap
import os
import re
import socket
import struct
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import uvicorn
from anyio import CancelScope, create_task_group, to_thread
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse


SHM_DIR = Path(os.environ.get("MUSE_PD_SHM_DIR", "/dev/shm/muse-pd"))
SHM_TTL_S = float(os.environ.get("MUSE_PD_SHM_TTL_S", "300"))
_RTX_OUTAGE_STATUSES = (502, 503, 504)
_RTX_TRANSPORT_ERRORS = (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException)
_PROCESS_START = re.compile(rb"^process_start_time_seconds ([0-9.eE+-]+)$", re.MULTILINE)
_RTX_WORK_METRICS = {"vllm:num_requests_running", "vllm:num_requests_waiting"}


class _TTUnavailable(Exception):
    pass


def _rtx_reports_idle(metrics: str) -> bool:
    seen = set()
    for line in metrics.splitlines():
        name = re.split(r"[\s{]", line, maxsplit=1)[0]
        if name not in _RTX_WORK_METRICS:
            continue
        # vLLM exports these as Prometheus gauges, one sample per engine/model.
        match = re.fullmatch(r'[^\s{]+(?:\{.*\})?\s+(\S+)(?:\s+\d+)?', line)
        if match is None:
            return False
        try:
            if float(match[1]) != 0:
                return False
        except ValueError:
            return False
        seen.add(name)
    return seen == _RTX_WORK_METRICS


def _sweep_stale_shm() -> None:
    if not SHM_DIR.is_dir():
        return
    cutoff = time.time() - SHM_TTL_S
    try:
        for entry in SHM_DIR.iterdir():
            if entry.suffix in (".bin", ".tmp", ".ack"):
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
    except OSError:
        pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:])
        if k <= 0:
            raise EOFError("TT TCP closed")
        got += k
    return bytes(buf)


def _recv_into_exact(sock: socket.socket, mv: memoryview) -> None:
    got = 0
    n = len(mv)
    while got < n:
        k = sock.recv_into(mv[got:])
        if k <= 0:
            raise EOFError("TT TCP closed")
        got += k


class TTProtoV2Client:
    """Thread-safe persistent Protocol V2 TCP client to the Tenstorrent prefill host."""

    def __init__(self, host: str, port: int, timeout_s: float = 300.0, connect_timeout_s: float = 2.0):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.connect_timeout_s = connect_timeout_s
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    def _connect(self) -> socket.socket:
        if self._sock is None:
            s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
            s.settimeout(self.timeout_s)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
            self._sock = s
        return self._sock

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def prefill_to_shm(
        self, tokens: list[int], handoff_id: str, namespace: tuple[str, str] | None = None,
        *, vision_rows_bf16: bytes | None = None, vision_width: int = 6656,
        visual_cache_salt: str | None = None,
    ) -> tuple[Path, int, float]:
        SHM_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SHM_DIR / f"{handoff_id}.bin"
        tmp_path = SHM_DIR / f".{handoff_id}.tmp"
        request = {"tokens": tokens, "kv_dtype": "fp8", "stream": True, "skip_lm_head": True}
        if namespace is not None:
            request["cache_namespace"] = namespace
        if visual_cache_salt is not None:
            if self.host != "127.0.0.1" or not re.fullmatch(r"[a-f0-9]{64}", visual_cache_salt):
                raise ValueError("visual handoffs require a private connection and a media cache identity")
            request["visual_cache_salt"] = visual_cache_salt
        if vision_rows_bf16 is not None:
            if visual_cache_salt is None:
                raise ValueError("vision rows require a media cache identity")
            if vision_width <= 0:
                raise ValueError("invalid vision row width")
            count, remainder = divmod(len(vision_rows_bf16), vision_width * 2)
            if remainder or not 1 <= count <= 8192:
                raise ValueError("invalid BF16 vision payload size")
            request["vision_rows_bf16"] = count
        req = json.dumps(request, separators=(",", ":")).encode("utf-8")
        t0 = time.perf_counter()
        _sweep_stale_shm()
        with self._lock:
            for attempt in range(2):
                reused = self._sock is not None
                received_begin = False
                mm = None
                fd = None
                try:
                    s = self._connect()
                    s.sendall(struct.pack("<I", len(req)) + req)
                    if vision_rows_bf16 is not None:
                        s.sendall(vision_rows_bf16)
                    ft, mlen = struct.unpack("<BI", _recv_exact(s, 5))
                    if ft != 1 or not 0 < mlen <= 64 * 1024:
                        raise RuntimeError(f"Invalid BEGIN frame: type={ft} header_bytes={mlen}")
                    received_begin = True
                    meta = json.loads(_recv_exact(s, mlen).decode("utf-8"))
                    total_bytes = int(meta["total_payload_bytes"])
                    if (meta["version"] != 2 or meta["n_tokens"] != len(tokens)
                            or meta["kv_dtype"] != "fp8_e4m3fn" or total_bytes <= 0):
                        raise RuntimeError("Unexpected TT handoff metadata")
                    if visual_cache_salt is not None and (
                        meta.get("visual_cache_salt") != visual_cache_salt
                        or meta.get("vision_rows_bf16") != request.get("vision_rows_bf16", 0)
                    ):
                        raise RuntimeError("TT did not acknowledge the visual handoff")
                    hbytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                    base = 4 + len(hbytes)
                    # Receive Protocol V2 DATA frames directly into mmap'd tmpfs (zero bytearray copy)
                    fd = os.open(tmp_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                    # Reserve capacity up front. A sparse mmap write on full tmpfs can SIGBUS.
                    os.posix_fallocate(fd, 0, base + total_bytes)
                    mm = mmap.mmap(fd, base + total_bytes, access=mmap.ACCESS_WRITE)
                    mm[0:4] = struct.pack("<I", len(hbytes))
                    mm[4:base] = hbytes
                    mv = memoryview(mm)
                    frames = []
                    try:
                        while True:
                            (ft,) = struct.unpack("<B", _recv_exact(s, 1))
                            if ft == 2:
                                off, nb = struct.unpack("<QQ", _recv_exact(s, 16))
                                if nb == 0 or off + nb > total_bytes:
                                    raise RuntimeError(f"Frame out of bounds: {off}+{nb} > {total_bytes}")
                                with mv[base + off : base + off + nb] as frame:
                                    _recv_into_exact(s, frame)
                                frames.append((off, off + nb))
                            elif ft == 3:
                                (next_tok,) = struct.unpack("<I", _recv_exact(s, 4))
                                end = 0
                                for start, frame_end in sorted(frames):
                                    if start != end:
                                        raise RuntimeError("TT handoff has overlapping or missing data")
                                    end = frame_end
                                if end != total_bytes:
                                    raise RuntimeError("TT handoff ended before all data arrived")
                                break
                            else:
                                raise RuntimeError(f"Unexpected frame type {ft}")
                    finally:
                        mv.release()
                        mm.close()
                        mm = None
                        os.close(fd)
                        fd = None
                    os.replace(tmp_path, out_path)
                    break
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    if mm is not None:
                        mm.close()
                    if fd is not None:
                        os.close(fd)
                    tmp_path.unlink(missing_ok=True)
                    self.close()
                    if attempt == 0 and reused and not received_begin:
                        continue
                    raise
                except Exception:
                    if mm is not None:
                        mm.close()
                    if fd is not None:
                        os.close(fd)
                    tmp_path.unlink(missing_ok=True)
                    self.close()
                    raise
        return out_path, int(next_tok), (time.perf_counter() - t0) * 1000.0


class PrefixTracker:
    """Bounded estimate of RTX's full-block prefix cache, scoped by model and cache salt."""

    def __init__(self, capacity_tokens: int, block_size: int = 64):
        self.block_size = block_size
        self.cap = capacity_tokens // block_size
        self._seen: OrderedDict[int, None] = OrderedDict()
        self.epoch = 0

    def clear(self) -> None:
        self._seen.clear()
        self.epoch += 1

    def _chain(self, tokens: list[int], namespace: tuple[str, str]):
        h = hash(namespace)
        for i in range(0, len(tokens) - self.block_size, self.block_size):
            h = hash((h, tuple(tokens[i : i + self.block_size])))
            yield h

    def cached_prefix(self, tokens: list[int], namespace: tuple[str, str]) -> int:
        n = 0
        if self.cap:
            for h in self._chain(tokens, namespace):
                if h not in self._seen:
                    break
                self._seen.move_to_end(h)
                n += self.block_size
        return n

    def insert(self, tokens: list[int], namespace: tuple[str, str]) -> None:
        # A prompt larger than the budget would evict its own initial blocks.
        if not self.cap or len(tokens) // self.block_size > self.cap:
            return
        for h in self._chain(tokens, namespace):
            self._seen[h] = None
            self._seen.move_to_end(h)
        while len(self._seen) > self.cap:
            self._seen.popitem(last=False)


def _tokenization_input(path: str, body: dict, allow_token_ids: bool = False) -> dict | None:
    # RTX must evaluate the whole prompt when its logits are part of the response.
    if (body.get("prompt_logprobs") is not None or body.get("echo")
            or body.get("truncate_prompt_tokens") is not None
            or body.get("prompt_embeds") is not None or body.get("skip_reading_prefix_cache")):
        return None

    fields = ("model", "add_special_tokens")
    if path == "/v1/chat/completions":
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        for msg in messages:
            if not isinstance(msg, dict):
                return None
            content = msg.get("content")
            if isinstance(content, list) and any(
                not isinstance(part, dict) or part.get("type") != "text" for part in content
            ):
                return None
        # These can alter rendering in the generation endpoint according to its config.
        if (body.get("documents") is not None or body.get("chat_template") is not None
                or body.get("response_format") is not None
                or (body.get("tools") and body.get("tool_choice") == "none")):
            return None
        fields += (
            "messages", "tools", "chat_template_kwargs", "add_generation_prompt",
            "continue_final_message",
        )
    else:
        # Leave raw IDs and batches to vLLM, which validates the model vocabulary.
        if not isinstance(body.get("prompt"), str) and not (
            allow_token_ids and isinstance(body.get("prompt"), list)
        ):
            return None
        fields += ("prompt",)
    request = {key: body[key] for key in fields if key in body}
    if path == "/v1/chat/completions" and (effort := body.get("reasoning_effort")) is not None:
        # Chat completion applies this top-level field when rendering. /tokenize
        # only accepts it inside chat_template_kwargs (vLLM 0.32).
        kwargs = body.get("chat_template_kwargs")
        if not isinstance(effort, str) or (kwargs is not None and not isinstance(kwargs, dict)):
            return None
        kwargs = dict(kwargs or {})
        if effort != "auto":
            kwargs["reasoning_effort"] = effort
        kwargs.setdefault("enable_thinking", effort != "none")
        request["chat_template_kwargs"] = kwargs
    return request


def _valid_tokens(value) -> bool:
    return isinstance(value, list) and bool(value) and all(type(t) is int and t >= 0 for t in value)


def _prefill_finished(event, *, continuing_only=False) -> bool:
    """Recognize a choice generated after prefill, including a tool call or empty stop."""
    if not isinstance(event, dict) or "error" in event:
        return False
    for choice in event.get("choices") or ():
        if not isinstance(choice, dict) or choice.get("finish_reason") in ("error", "abort"):
            continue
        if choice.get("finish_reason") is not None:
            if continuing_only:
                continue
            return True
        if choice.get("text"):
            return True
        delta = choice.get("delta") or {}
        if any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls", "function_call")):
            return True
    return False


class _UpstreamStream(StreamingResponse):
    def __init__(self, upstream: httpx.Response, prefix_ready, upstream_error=None, on_finish=None):
        self.upstream = upstream
        self.upstream_error = upstream_error
        self.on_finish = on_finish

        async def chunks():
            observe = prefix_ready
            pending = b""
            async for chunk in upstream.aiter_bytes():
                if observe is not None:
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        if not line.startswith(b"data:"):
                            continue
                        try:
                            event = json.loads(line[5:])
                        except ValueError:
                            continue
                        if _prefill_finished(event):
                            observe(event)
                            observe = None
                            break
                    if len(pending) > 1024 * 1024:
                        observe = None
                yield chunk

        super().__init__(
            chunks(), status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
        )

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        except _RTX_TRANSPORT_ERRORS as exc:
            if self.upstream_error is not None:
                self.upstream_error(exc)
            raise
        finally:
            if self.on_finish is not None:
                self.on_finish()
            with CancelScope(shield=True):
                await self.upstream.aclose()


def _remove_handoff(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        print(f"MUSE_PD_ROUTER handoff cleanup failed ({exc})", flush=True)


def build_app(
    rtx_url: str, tt_client: TTProtoV2Client, min_pd_tokens: int,
    benchmark_tokens: tuple[str, int, int] | None = None,
    *,
    vision_render_url: str | None = None,
    vision_prepare=None,
    vision_revision: str | None = None,
    vision_tt_client: TTProtoV2Client | None = None,
    vision_tp: int = 4,
    vision_wait_s: float = 30,
    vision_max_waiting: int = 4,
) -> FastAPI:
    stats = {
        "total": 0, "tt_handoffs": 0, "tt_handoff_tokens": 0, "tt_handoff_seconds": 0.0,
        "local_short": 0, "local_cached": 0, "local_cheaper": 0, "local_tt_busy": 0,
        "local_tt_unavailable": 0, "local_unsupported": 0, "local_only": 0,
        "fallbacks": 0, "tokenize_fallbacks": 0, "cached_tokens_est": 0, "rtx_prefix_resets": 0,
    }
    # Warm TT prefill + transfer ~= fixed + n / throughput. RTX cost depends on the prefix miss.
    tt_fixed_s = float(os.environ.get("MUSE_PD_TT_FIXED_S", "0.3"))
    tt_tok_s = float(os.environ.get("MUSE_PD_TT_TOK_S", "4800"))
    rtx_tok_s = float(os.environ.get("MUSE_PD_RTX_TOK_S", "2850"))
    decode_prefill_weight = float(os.environ.get("MUSE_PD_RTX_DECODE_PREFILL_WEIGHT", "0"))
    tt_first = os.environ.get("MUSE_PD_TT_FIRST", "0") == "1"
    tt_first_uncached = int(os.environ.get("MUSE_PD_TT_FIRST_UNCACHED_TOKENS", "0"))
    track_rtx_inflight = tt_first or tt_first_uncached > 0
    tt_first_wait_s = float(os.environ.get("MUSE_PD_TT_FIRST_QUEUE_SECONDS", "10"))
    tt_max_queue = int(os.environ.get("MUSE_PD_TT_MAX_QUEUE", "1"))
    tt_queue = os.environ.get("MUSE_PD_TT_QUEUE", "fifo")
    tt_queue_age_s = float(os.environ.get("MUSE_PD_TT_QUEUE_AGING_S", "60"))
    tt_backoff_s = float(os.environ.get("MUSE_PD_TT_BACKOFF_S", "10"))
    tokenize_timeout_s = float(os.environ.get("MUSE_PD_TOKENIZE_TIMEOUT_S", "2"))
    local_only = os.environ.get("MUSE_PD_LOCAL_ONLY", "0") == "1"
    prefix_cap = int(os.environ.get("MUSE_PD_PREFIX_CAP_TOKENS", "500000"))
    prefix_block = int(os.environ.get("MUSE_PD_PREFIX_BLOCK_TOKENS", "64"))
    handoff_block = int(os.environ.get("MUSE_PD_TT_HANDOFF_BLOCK_TOKENS", "0"))
    if (tt_queue not in {"fifo", "sjf"}
            or not math.isfinite(tt_queue_age_s) or tt_queue_age_s < 0
            or not math.isfinite(decode_prefill_weight) or decode_prefill_weight < 0
            or not math.isfinite(tt_first_wait_s) or tt_first_wait_s <= 0
            or (track_rtx_inflight and local_only)
            or min(tt_fixed_s, tt_max_queue, tt_backoff_s, prefix_cap, tt_first_uncached, handoff_block) < 0
            or min(tt_tok_s, rtx_tok_s, prefix_block, tokenize_timeout_s) <= 0):
        raise ValueError("Invalid MUSE_PD timing, queue, or prefix-cache configuration")
    vision_fields = (vision_render_url, vision_prepare, vision_revision, vision_tt_client)
    vision_enabled = all(value is not None for value in vision_fields)
    if any(value is not None for value in vision_fields) and (
        not vision_enabled or vision_tp < 1 or local_only
        or not math.isfinite(vision_wait_s) or vision_wait_s <= 0 or vision_max_waiting < 0
    ):
        raise ValueError("Vision requires a renderer, encoder, identity, and private TT connection")
    if vision_enabled:
        from muse_visual_response import has_media, relay_visual, validate_inline_media, visual_error

    vision_gate = asyncio.Lock()
    vision_waiting = 0
    tracker = PrefixTracker(prefix_cap, prefix_block)
    rtx_process_start = None
    rtx_outage = False
    tt_lock = asyncio.Lock()
    tt_gate = None
    if tt_queue == "sjf":
        # Ship the existing P/D gate alongside this standalone router for the SJF arm.
        from ttgate import TTGate

        tt_gate = TTGate(limit=1, policy=tt_queue, max_wait_s=tt_queue_age_s)
    reservations: dict[str, float] = {}
    tt_active_id = None
    tt_started_at = 0.0
    tt_unavailable_until = 0.0
    tt_task: asyncio.Task | None = None
    active_rtx_decodes = 0
    rtx_inflight = 0
    pd_threshold = 2 if tt_first else max(2, min_pd_tokens)
    if decode_prefill_weight:
        stats["tt_decode_pressure_handoffs"] = 0
    if track_rtx_inflight or vision_enabled:
        stats.update(tt_first_idle_overflows=0, tt_first_overflow_rejected=0, tt_first_prefill_errors=0)

    @asynccontextmanager
    async def lifespan(app):
        print(
            f"MUSE_PD_ROUTER engaged rtx={rtx_url} tt={tt_client.host}:{tt_client.port} "
            f"min_pd_tokens={pd_threshold} prefix_cap_tokens={prefix_cap} prefix_block_tokens={prefix_block} "
            f"tt_fixed_s={tt_fixed_s} tt_tok_s={tt_tok_s} rtx_tok_s={rtx_tok_s} "
            f"MUSE_PD_LOCAL_ONLY engaged={int(local_only)} MUSE_PD_TT_MAX_QUEUE engaged={tt_max_queue} "
            f"MUSE_PD_RTX_DECODE_PREFILL_WEIGHT engaged={decode_prefill_weight} "
            f"MUSE_PD_TT_FIRST engaged={int(tt_first)} tt_first_queue_seconds={tt_first_wait_s} "
            f"MUSE_PD_TT_FIRST_UNCACHED_TOKENS engaged={tt_first_uncached} "
            f"MUSE_PD_TT_HANDOFF_BLOCK_TOKENS engaged={handoff_block} "
            f"MUSE_PD_TT_QUEUE engaged={tt_queue} aging_s={tt_queue_age_s} "
            f"tt_backoff_s={tt_backoff_s} tokenize_timeout_s={tokenize_timeout_s}",
            flush=True,
        )
        async with httpx.AsyncClient(base_url=rtx_url, timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            app.state.http = client
            try:
                yield
            finally:
                if tt_task is not None:
                    await asyncio.shield(tt_task)
                tt_client.close()
                if vision_enabled:
                    vision_tt_client.close()

    app = FastAPI(title="Muse Glimmer 1.5 P/D Router (TT Blackhole -> RTX 3080 TP=4)", lifespan=lifespan)

    def _reset_prefixes(epoch: int, reason: str) -> None:
        if tracker.cap and tracker.epoch == epoch:
            tracker.clear()
            stats["rtx_prefix_resets"] += 1
            print(f"MUSE_PD_ROUTER RTX prefix estimate reset ({reason})", flush=True)

    def _observe_outage(epoch: int, reason: str) -> None:
        nonlocal rtx_outage
        if tracker.cap and tracker.epoch == epoch and not rtx_outage:
            _reset_prefixes(epoch, reason)
            rtx_outage = True

    def _observe_recovery(epoch: int) -> int:
        nonlocal rtx_outage
        if tracker.epoch == epoch and rtx_outage:
            rtx_outage = False
            # Requests started during the outage can still report delayed failures.
            tracker.clear()
            return tracker.epoch
        return epoch

    def _transport_failure(epoch: int, exc: Exception) -> None:
        # A local pool timeout or a slow upstream response can occur without a cache loss.
        if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ConnectTimeout)):
            _observe_outage(epoch, type(exc).__name__)

    def _gateway_error(exc: Exception) -> JSONResponse:
        timed_out = isinstance(exc, httpx.TimeoutException)
        return JSONResponse(
            {"error": {"message": "RTX decoder timed out" if timed_out else "RTX decoder unavailable",
                       "type": "server_error"}},
            status_code=504 if timed_out else 502,
        )

    def _tt_retry(message: str) -> JSONResponse:
        return JSONResponse({"error": {"message": message, "type": "server_error"}},
                            status_code=503, headers={"Retry-After": "1"})

    def _tt_busy() -> bool:
        return bool(tt_gate.inflight) if tt_gate is not None else tt_lock.locked()

    @app.get("/health")
    async def health():
        epoch = tracker.epoch
        try:
            r = await app.state.http.get("/health")
            healthy = r.status_code == 200
            if healthy:
                _observe_recovery(epoch)
            elif r.is_server_error:
                _observe_outage(epoch, f"health HTTP {r.status_code}")
        except _RTX_TRANSPORT_ERRORS as exc:
            _transport_failure(epoch, exc)
            healthy = False
        state = {
            "status": "ok" if healthy else "degraded",
            "rtx_url": rtx_url,
            "tt_tcp": f"{tt_client.host}:{tt_client.port}",
            "min_pd_tokens": pd_threshold,
            "tt_active": _tt_busy(),
            "tt_waiting": len(reservations) - int(_tt_busy()),
            "stats": stats,
        }
        if vision_enabled:
            state.update(vision_encoder_active=vision_gate.locked(), vision_encoder_waiting=vision_waiting)
        if decode_prefill_weight:
            state["rtx_active_decode_streams"] = active_rtx_decodes
        return state

    @app.get("/v1/models")
    async def models():
        r = await app.state.http.get("/v1/models")
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/metrics")
    async def metrics():
        nonlocal rtx_process_start
        epoch = tracker.epoch
        try:
            r = await app.state.http.get("/metrics")
        except _RTX_TRANSPORT_ERRORS as exc:
            _transport_failure(epoch, exc)
            return _gateway_error(exc)
        if r.status_code in _RTX_OUTAGE_STATUSES:
            _observe_outage(epoch, f"metrics HTTP {r.status_code}")
        elif tracker.cap and tracker.epoch == epoch and r.is_success:
            # The pinned decoder exports this in single-process mode. A passive scrape
            # can detect a restart without another request on the generation path.
            identity = _PROCESS_START.search(r.content)
            if identity is not None and identity[1] != rtx_process_start:
                # The first scrape may arrive after an otherwise unobserved restart.
                rtx_process_start = identity[1]
                if not rtx_outage:
                    _reset_prefixes(epoch, "decoder process identity")
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "text/plain; version=0.0.4"),
        )

    async def _tokenize(tok_req: dict) -> list[int] | None:
        epoch = tracker.epoch
        try:
            # Generation and handoff must agree on every input token. On failure, RTX renders it.
            async with asyncio.timeout(tokenize_timeout_s):
                tr = await app.state.http.post("/tokenize", json=tok_req, timeout=tokenize_timeout_s)
                if tr.status_code in _RTX_OUTAGE_STATUSES:
                    _observe_outage(epoch, f"tokenize HTTP {tr.status_code}")
                tr.raise_for_status()
                result = tr.json()
                toks = result.get("tokens")
                max_len = result.get("max_model_len")
                if _valid_tokens(toks) and (type(max_len) is not int or len(toks) < max_len):
                    return toks
        except _RTX_TRANSPORT_ERRORS as exc:
            _transport_failure(epoch, exc)
            print(f"MUSE_PD_ROUTER /tokenize error ({exc}); proxying to RTX", flush=True)
        except (TimeoutError, httpx.HTTPError, ValueError, AttributeError) as exc:
            print(f"MUSE_PD_ROUTER /tokenize error ({exc}); proxying to RTX", flush=True)
        return None

    async def _run_tt(
        hid: str, tokens: list[int], cached: int, abandoned: asyncio.Event, prefer_tt: bool,
        slot: AsyncExitStack, namespace: tuple[str, str], visual=None,
    ) -> Path | None:
        nonlocal tt_task, tt_unavailable_until, tt_active_id
        try:
            if visual is None:
                handoff_path, _, tt_ms = await asyncio.to_thread(tt_client.prefill_to_shm, tokens, hid, namespace)
            else:
                handoff_path, _, tt_ms = await asyncio.to_thread(
                    vision_tt_client.prefill_to_shm, tokens, hid, namespace,
                    vision_rows_bf16=visual.tt_rows or None, visual_cache_salt=visual.cache_salt,
                )
            stats["tt_handoffs"] += 1
            stats["tt_handoff_tokens"] += len(tokens)
            stats["tt_handoff_seconds"] += tt_ms / 1000
            print(f"MUSE_PD_ROUTER handoff={hid} n_tokens={len(tokens)} cached_est={cached} tt_ms={tt_ms:.1f}", flush=True)
            if abandoned.is_set():
                _remove_handoff(handoff_path)
                return None
            return handoff_path
        except Exception as exc:
            tt_unavailable_until = time.monotonic() + tt_backoff_s
            stats["tt_first_prefill_errors" if prefer_tt else "fallbacks"] += 1
            print(f"MUSE_PD_ROUTER TT prefill failed ({exc})", flush=True)
            return None
        finally:
            reservations.pop(hid)
            tt_task = None
            tt_active_id = None
            await slot.aclose()

    async def _rtx_idle_for_overflow() -> bool:
        if rtx_inflight:
            return False
        try:
            async with asyncio.timeout(1):
                response = await app.state.http.get("/metrics", timeout=1)
            # A request can reach the same decoder while the scrape is in flight.
            return not rtx_inflight and response.is_success and _rtx_reports_idle(response.text)
        except (TimeoutError, httpx.HTTPError):
            return False

    def _rtx_prefill_cost(uncached_tokens: int) -> float:
        # Bias only the route comparison. The prefix tracker is still an estimate.
        # A router observes its own streaming decodes, so this is a lower bound.
        pressure = min(1.0, active_rtx_decodes * decode_prefill_weight)
        return uncached_tokens / rtx_tok_s * (1.0 + pressure)

    async def _try_tt(
        tokens: list[int], namespace: tuple[str, str], prefer_tt: bool, *, visual=None,
    ) -> tuple[str, Path, int] | None:
        nonlocal tt_task, tt_started_at, tt_active_id
        n = len(tokens)
        exported = n - 1
        if visual is not None:
            exported = visual.prefix_tokens
        elif handoff_block and exported >= handoff_block:
            # Close every sliding-window group's oldest block at the common cache boundary.
            exported -= exported % handoff_block
        prefix = tokens[:exported]
        work_s = tt_fixed_s + exported / tt_tok_s
        cached = tracker.cached_prefix(prefix, namespace)
        rtx_cost = _rtx_prefill_cost(n - cached)
        now = time.monotonic()
        queue_s = sum(reservations.values())
        if tt_active_id is not None:
            elapsed = now - tt_started_at
            head_s = reservations[tt_active_id]
            if elapsed >= head_s and not prefer_tt:
                stats["local_tt_busy"] += 1
                return None
            queue_s -= elapsed
        tt_cost = queue_s + work_s
        if now < tt_unavailable_until:
            stats["local_tt_unavailable"] += 1
            if prefer_tt:
                raise _TTUnavailable
            return None
        if reservations and len(reservations) >= 1 + tt_max_queue:
            stats["local_tt_busy"] += 1
            return None
        if not prefer_tt and tt_cost >= rtx_cost:
            stats["local_cached" if cached > 0 else "local_cheaper"] += 1
            stats["cached_tokens_est"] += cached
            pressure_note = (
                f" rtx_score={rtx_cost*1000:.0f}ms active_rtx_decodes={active_rtx_decodes}"
                if decode_prefill_weight else ""
            )
            print(
                f"MUSE_PD_ROUTER local n={n} cached_est={cached} "
                f"rtx_est={(n - cached)*1000/rtx_tok_s:.0f}ms tt_est={tt_cost*1000:.0f}ms"
                f"{pressure_note}",
                flush=True,
            )
            return None

        hid = uuid.uuid4().hex[:16]
        reservations[hid] = work_s
        abandoned = asyncio.Event()
        worker = None
        slot = AsyncExitStack()
        try:
            try:
                # If TT overruns, stop waiting once local RTX is expected to finish sooner.
                async with asyncio.timeout(tt_first_wait_s if prefer_tt else rtx_cost - work_s):
                    await slot.enter_async_context(tt_gate.slot(exported) if tt_gate is not None else tt_lock)
            except TimeoutError:
                if prefer_tt and time.monotonic() < tt_unavailable_until:
                    raise _TTUnavailable
                stats["local_tt_busy"] += 1
                return None
            if time.monotonic() < tt_unavailable_until:
                stats["local_tt_unavailable"] += 1
                if prefer_tt:
                    raise _TTUnavailable
                return None
            # A local generation may have populated the cache while this request waited.
            cached = tracker.cached_prefix(prefix, namespace)
            tt_cost = work_s + time.monotonic() - now
            if not prefer_tt and _rtx_prefill_cost(n - cached) <= tt_cost:
                stats["local_cached" if cached > 0 else "local_tt_busy"] += 1
                stats["cached_tokens_est"] += cached
                return None
            tt_started_at = time.monotonic()
            tt_active_id = hid
            if tt_gate is not None:
                print(
                    f"MUSE_PD_TT_QUEUE dispatch={hid} export_tokens={exported} "
                    f"wait_s={tt_started_at - now:.3f} waiting={len(reservations) - 1}",
                    flush=True,
                )
            pressure_routed = not prefer_tt and decode_prefill_weight and (n - cached) / rtx_tok_s <= tt_cost
            worker = tt_task = asyncio.create_task(_run_tt(hid, prefix, cached, abandoned, prefer_tt, slot, namespace, visual))
            path = await asyncio.shield(worker)
            if prefer_tt and path is None:
                raise _TTUnavailable
            if pressure_routed and path is not None:
                stats["tt_decode_pressure_handoffs"] += 1
            return (hid, path, exported) if path is not None else None
        except asyncio.CancelledError:
            if worker is not None:
                # The thread still owns the TT slot until it exits. Discard its unsubmitted result.
                abandoned.set()
                if worker.done() and not worker.cancelled():
                    path = worker.result()
                    if path is not None:
                        _remove_handoff(path)
            raise
        finally:
            if worker is None:
                reservations.pop(hid)
                await slot.aclose()

    async def _generate(path: str, body, *, stream=False, prefix_ready=None, handoff_path=None):
        nonlocal rtx_inflight
        http = app.state.http
        epoch = tracker.epoch
        req = http.build_request("POST", path, json=body)
        if track_rtx_inflight:
            rtx_inflight += 1

        def _release_request():
            nonlocal rtx_inflight
            if track_rtx_inflight:
                rtx_inflight -= 1

        try:
            r = await http.send(req, stream=stream)
        except _RTX_TRANSPORT_ERRORS as exc:
            _release_request()
            _transport_failure(epoch, exc)
            # Connection or pool failures precede submission. Other failures may
            # leave a request in the decoder and its connector still owns the file.
            if handoff_path is not None and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
                _remove_handoff(handoff_path)
            return _gateway_error(exc)
        except BaseException:
            _release_request()
            raise

        if not r.is_success:
            if r.status_code in _RTX_OUTAGE_STATUSES:
                _observe_outage(epoch, f"generation HTTP {r.status_code}")
            if handoff_path is not None:
                _remove_handoff(handoff_path)
            prefix_ready = None

        decoding = False

        def _record_if_current(event):
            nonlocal epoch, decoding, active_rtx_decodes
            epoch = _observe_recovery(epoch)
            if tracker.epoch == epoch and prefix_ready is not None:
                prefix_ready()
            if decode_prefill_weight and stream and _prefill_finished(event, continuing_only=True):
                decoding = True
                active_rtx_decodes += 1

        def _release_decoder_stream():
            nonlocal active_rtx_decodes
            if decoding:
                active_rtx_decodes -= 1
            _release_request()

        observe_output = r.is_success and (prefix_ready is not None or rtx_outage or (stream and decode_prefill_weight))
        if stream:
            return _UpstreamStream(
                r, _record_if_current if observe_output else None,
                lambda exc: _transport_failure(epoch, exc),
                _release_decoder_stream if decode_prefill_weight or track_rtx_inflight else None,
            )
        if observe_output:
            try:
                event = r.json()
            except ValueError:
                pass
            else:
                if _prefill_finished(event):
                    _record_if_current(event)
        _release_request()
        return Response(content=r.content, status_code=r.status_code, media_type="application/json")

    async def _proxy_visual(body: dict, request: Request) -> Response:
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return visual_error("A model is required for Muse vision", status_code=400)
        try:
            validate_inline_media(body)
        except ValueError as exc:
            return visual_error(str(exc), status_code=400)
        nonlocal vision_waiting
        http = app.state.http
        disconnected = False

        async def watch_disconnect(scope):
            nonlocal disconnected
            while (await request.receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            scope.cancel()

        if vision_gate.locked() or vision_waiting:
            if vision_waiting >= vision_max_waiting:
                return _tt_retry("Muse vision encoder queue is full")
            vision_waiting += 1
            acquired = False
            try:
                async with create_task_group() as tasks:
                    tasks.start_soon(watch_disconnect, tasks.cancel_scope)
                    try:
                        async with asyncio.timeout(vision_wait_s):
                            await vision_gate.acquire()
                            acquired = True
                    except TimeoutError:
                        pass
                    finally:
                        tasks.cancel_scope.cancel()
            except BaseException:
                if acquired:
                    vision_gate.release()
                raise
            finally:
                vision_waiting -= 1
            if acquired and disconnected:
                vision_gate.release()
            if disconnected:
                return Response(status_code=499)
            if not acquired:
                return _tt_retry("Muse vision encoder wait timed out")
        else:
            await vision_gate.acquire()
        try:
            if await request.is_disconnected():
                return Response(status_code=499)
            try:
                render_start = time.monotonic()
                rendered = await http.post(
                    vision_render_url.rstrip("/") + "/v1/chat/completions/render", json=body, timeout=30,
                )
                if not rendered.is_success:
                    return Response(rendered.content, status_code=rendered.status_code, media_type="application/json")
                encode_start = time.monotonic()
                print(f"MUSE_PD_VISION encode started render_ms={(encode_start - render_start) * 1000:.1f}",
                      flush=True)
                prepared = await to_thread.run_sync(vision_prepare, rendered.json())
                visual = prepared.handoff(model=model, encoder_revision=vision_revision, block_tokens=prefix_block)
                print(
                    f"MUSE_PD_VISION prepared prompt_tokens={len(prepared.request.token_ids)} "
                    f"encoder_cache_hit={int(prepared.encoder_cache_hit)} "
                    f"render_ms={(encode_start - render_start) * 1000:.1f} "
                    f"encode_and_pack_ms={(time.monotonic() - encode_start) * 1000:.1f}",
                    flush=True,
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                print(f"MUSE_PD_ROUTER vision preparation failed type={type(exc).__name__}", flush=True)
                return visual_error("Muse vision preparation failed")
        finally:
            vision_gate.release()
        if visual.prefix_tokens <= 0:
            return visual_error("Muse vision prompt has no aligned prefill prefix", status_code=400)
        if await request.is_disconnected():
            return Response(status_code=499)

        handoff = None
        async with create_task_group() as tasks:
            tasks.start_soon(watch_disconnect, tasks.cancel_scope)
            try:
                handoff = await _try_tt(
                    prepared.request.token_ids, (model, visual.cache_salt), True, visual=visual,
                )
            except _TTUnavailable:
                pass
            finally:
                tasks.cancel_scope.cancel()
        if disconnected or await request.is_disconnected():
            if handoff is not None:
                _remove_handoff(handoff[1])
            return Response(status_code=499)
        if handoff is None:
            return _tt_retry("Tenstorrent vision prefill unavailable or busy")
        hid, path, _ = handoff
        try:
            decode = prepared.rtx_request(visual, model=model, handoff_id=hid)
        except (ValueError, KeyError, TypeError):
            _remove_handoff(path)
            return visual_error("Could not prepare the RTX vision request")
        try:
            return await relay_visual(http, decode, body, path, tensor_parallel=vision_tp)
        except (httpx.HTTPError, ValueError, KeyError):
            # After submission the connector owns the KV artifact and may
            # still be reading it. The idle sweep handles abandoned files.
            return visual_error("RTX vision generation failed")

    async def _proxy(path: str, request: Request):
        body = await request.json()
        stats["total"] += 1
        if not isinstance(body, dict):
            if tt_first:
                return JSONResponse({"error": {"message": "Expected a request object",
                                               "type": "invalid_request_error"}}, status_code=422)
            return await _generate(path, body)
        body.pop("kv_transfer_params", None)  # Only the router may attach a handoff.
        if vision_enabled and path == "/v1/chat/completions" and has_media(body):
            return await _proxy_visual(body, request)
        model = body.get("model")
        salt = body.get("cache_salt")
        namespace = (model or "", salt or "")
        tokens = None
        tokenization_failed = False
        if local_only:
            stats["local_only"] += 1
        else:
            tok_req = _tokenization_input(path, body, allow_token_ids=benchmark_tokens is not None)
            if tok_req is None or any(v is not None and not isinstance(v, str) for v in (model, salt)):
                stats["local_unsupported"] += 1
            else:
                raw_prompt = tok_req.get("prompt")
                if isinstance(raw_prompt, list) and benchmark_tokens is not None:
                    expected_model, vocab_size, max_len = benchmark_tokens
                    if (model == expected_model and body.get("add_special_tokens") in (None, False)
                            and len(raw_prompt) < max_len
                            and _valid_tokens(raw_prompt) and max(raw_prompt) < vocab_size):
                        tokens = raw_prompt
                else:
                    tokens = await _tokenize(tok_req)
                if tokens is None:
                    stats["tokenize_fallbacks"] += 1
                    tokenization_failed = not isinstance(raw_prompt, list)
                elif len(tokens) < pd_threshold:
                    stats["local_short"] += 1

        handoff = None
        tt_failed = False
        prefer_tt = tt_first
        if tokens is not None and len(tokens) >= pd_threshold:
            if tt_first_uncached and not prefer_tt:
                # A warm RTX prefix can make a long prompt cheap to append.
                prefer_tt = len(tokens) - tracker.cached_prefix(tokens[:-1], namespace) >= tt_first_uncached
            disconnected = False

            async def _watch_disconnect(scope):
                nonlocal disconnected
                while (await request.receive())["type"] != "http.disconnect":
                    pass
                disconnected = True
                scope.cancel()

            async with create_task_group() as tasks:
                tasks.start_soon(_watch_disconnect, tasks.cancel_scope)
                try:
                    handoff = await _try_tt(tokens, namespace, prefer_tt)
                except _TTUnavailable:
                    tt_failed = True
                finally:
                    tasks.cancel_scope.cancel()
            if disconnected:
                if handoff is not None:
                    _remove_handoff(handoff[1])
                return Response(status_code=499)

        if tt_failed:
            return _tt_retry("Tenstorrent prefill unavailable")
        if handoff is not None:
            hid, handoff_path, exported = handoff
            try:
                if await request.is_disconnected():
                    _remove_handoff(handoff_path)
                    return Response(status_code=499)
            except asyncio.CancelledError:
                _remove_handoff(handoff_path)
                raise
            body["kv_transfer_params"] = {"muse_tt_handoff": hid, "n_tokens": exported}
        elif prefer_tt and tokens is not None and len(tokens) >= pd_threshold:
            if await request.is_disconnected():
                return Response(status_code=499)
            idle = await _rtx_idle_for_overflow()
            if await request.is_disconnected():
                return Response(status_code=499)
            if time.monotonic() < tt_unavailable_until:
                return _tt_retry("Tenstorrent prefill unavailable")
            if not idle or rtx_inflight:
                stats["tt_first_overflow_rejected"] += 1
                return _tt_retry("Tenstorrent prefill overloaded and RTX idle state unconfirmed")
            stats["tt_first_idle_overflows"] += 1
        elif tt_first and (tokens is None or len(tokens) != 1):
            if tokenization_failed:
                return _tt_retry("Tokenization unavailable for TT-first prefill")
            return JSONResponse(
                {"error": {"message": "TT-first routing requires a compatible tokenized prompt",
                           "type": "invalid_request_error"}},
                status_code=422,
            )

        def _record_prefix():
            tracker.insert(tokens[:-1], namespace)

        return await _generate(
            path, body, stream=bool(body.get("stream")),
            prefix_ready=_record_prefix if tracker.cap and tokens is not None else None,
            handoff_path=handoff[1] if handoff is not None else None,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await _proxy("/v1/chat/completions", request)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _proxy("/v1/completions", request)

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rtx-url", default="http://127.0.0.1:8765")
    ap.add_argument("--tt-host", required=True)
    ap.add_argument("--tt-port", type=int, default=8000)
    ap.add_argument("--tokenizer", help="Accepted for existing launchers. Uses vLLM's /tokenize endpoint.")
    ap.add_argument("--min-pd-tokens", type=int, default=2048)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--http-keepalive-s", type=int, default=5,
                    help="Idle HTTP connection timeout in seconds")
    ap.add_argument("--benchmark-token-ids", nargs=3, metavar=("MODEL", "VOCAB_SIZE", "MAX_LEN"),
                    help="Allow validated token-ID prompts from the local traffic replay client")
    ap.add_argument("--vision-render-url", help="Private loopback vLLM render service URL")
    ap.add_argument("--vision-weights", type=Path, help="Local Muse INT4 vision checkpoint")
    ap.add_argument("--vision-revision", help="Immutable vision encoder, checkpoint and render identity")
    ap.add_argument("--vision-tt-port", type=int, help="Forwarded private Tenstorrent media TCP port")
    ap.add_argument("--vision-cache-mib", type=int, default=64, help="Host budget for exact vision embedding reuse")
    ap.add_argument("--vision-threads", type=int, default=2, help="Intra-op CPU threads for the vision encoder")
    args = ap.parse_args()
    if args.vision_cache_mib < 0:
        ap.error("--vision-cache-mib must be nonnegative")
    if args.vision_threads < 1:
        ap.error("--vision-threads must be positive")
    if args.http_keepalive_s < 0:
        ap.error("--http-keepalive-s must be non-negative")

    benchmark_tokens = None
    if args.benchmark_token_ids is not None:
        if args.host not in ("127.0.0.1", "::1"):
            ap.error("--benchmark-token-ids requires a loopback listener")
        model, vocab, length = args.benchmark_token_ids
        try:
            vocab_size, max_len = int(vocab), int(length)
            if not model or vocab_size < 1 or max_len < 2:
                raise ValueError
        except ValueError:
            ap.error("--benchmark-token-ids requires a model and positive vocabulary and context limits")
        benchmark_tokens = (model, vocab_size, max_len)
        print(f"MUSE_PD_BENCHMARK_TOKEN_IDS engaged model={model} vocab={vocab_size} max_len={max_len}", flush=True)

    tt = TTProtoV2Client(
        args.tt_host, args.tt_port,
        connect_timeout_s=float(os.environ.get("MUSE_PD_TT_CONNECT_TIMEOUT_S", "2")),
    )
    vision = {}
    if any((args.vision_render_url, args.vision_weights, args.vision_revision, args.vision_tt_port)):
        if not all((args.vision_render_url, args.vision_weights, args.vision_revision, args.vision_tt_port)):
            ap.error("Vision requires --vision-render-url, --vision-weights, --vision-revision and --vision-tt-port")
        for value in (args.vision_render_url, args.rtx_url):
            endpoint = urlsplit(value)
            if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "::1"):
                ap.error("Vision requires loopback render and RTX endpoints")
        from functools import partial

        import torch
        from muse_vision_encoder import load_vision_encoder
        from muse_visual_render import VisionRowCache, encode_rendered_vision

        torch.set_num_threads(args.vision_threads)
        torch.set_num_interop_threads(1)
        cpu_attention = os.environ.get("MUSE_PD_VISION_CPU_ATTENTION", "0") == "1"
        encoder, _, counts = load_vision_encoder(args.vision_weights, cpu_attention=cpu_attention)
        if cpu_attention:
            args.vision_revision += ":cpu-attention-v1"
            print("MUSE_PD_VISION_CPU_ATTENTION engaged", flush=True)
        cache = VisionRowCache(args.vision_cache_mib << 20) if args.vision_cache_mib else None
        if cache is not None:
            print(f"MUSE_VISION_ROW_CACHE engaged budget_mib={args.vision_cache_mib}", flush=True)
        vision = dict(
            vision_render_url=args.vision_render_url,
            vision_prepare=partial(encode_rendered_vision, encoder=encoder, cache=cache),
            vision_revision=args.vision_revision,
            vision_tt_client=TTProtoV2Client("127.0.0.1", args.vision_tt_port),
        )
        print(
            f"MUSE_PD_VISION engaged revision={args.vision_revision} cpu_threads={args.vision_threads} "
            f"weights={counts}", flush=True,
        )
    app = build_app(args.rtx_url, tt, args.min_pd_tokens, benchmark_tokens=benchmark_tokens, **vision)
    print(f"MUSE_PD_HTTP_KEEPALIVE engaged idle_s={args.http_keepalive_s}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=args.http_keepalive_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
