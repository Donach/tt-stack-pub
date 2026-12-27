#!/usr/bin/env python3
"""TP=2 Muse Glimmer 1.5 HTTP server for 2x Blackhole P150a (mesh 1x2).

Endpoints:
  - GET  /health               Readiness + active TP=2 banners
  - GET  /v1/models            OpenAI model list
  - POST /v1/chat/completions  OpenAI chat completions (B=1..4 TP=2)
  - POST /pd/export            Binary KV export wire-compatible with the Muse
                               `tools/muse-glimmer/rtx/tp4_kv_adapter.py::parse_tt_pd_export`
"""
import argparse
import json
import threading
import time
import uuid
from bisect import bisect_left
from pathlib import Path

from .config import MuseTP2Config, TP2LeverFlags


def build_app(engine, model_id: str):
    from fastapi import FastAPI, HTTPException, Request, Response

    app = FastAPI(title="Muse Glimmer 1.5 TP=2 Blackhole Server")

    @app.get("/health")
    def health():
        return {"status": "ok", "tp": 2, "model": model_id, "banners": engine.banners}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "tt-stack-tp2"}]}

    @app.post("/pd/export")
    async def pd_export(request: Request):
        body = await request.json()
        tokens = body.get("tokens")
        kv_dtype = body.get("kv_dtype", "fp8")
        if not tokens:
            raise HTTPException(status_code=400, detail="tokens must be non-empty")
        payload = engine.prefill_and_export_pd(tokens, export_dtype=kv_dtype)
        return Response(content=bytes(payload), media_type="application/octet-stream")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        temperature = float(body.get("temperature", 0.0))
        if temperature != 0.0:
            raise HTTPException(
                status_code=400,
                detail="TP=2 bring-up server supports greedy decoding (temperature=0.0) only",
            )
        t0 = time.perf_counter()
        text, prompt_toks, comp_toks = engine.generate_chat(
            body["messages"],
            max_tokens=int(body.get("max_tokens", 256)),
            reasoning_effort=body.get("reasoning_effort"),
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", model_id),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            },
        }

    return app


class TP2ServingEngine:
    def __init__(self, model_path: str, *, max_seq_len: int = 131072):
        import torch
        import ttnn
        from transformers import AutoTokenizer

        from .dflash2 import tp2_merge_sharded_argmax
        from .kv_cache import MuseTP2KVCache
        from .layer import _mesh_replicated
        from .model import MuseTP2Model
        from .weights import LazyMuseStateDict

        self._torch = torch
        self._ttnn = ttnn
        self._merge_argmax = tp2_merge_sharded_argmax
        self._mesh_replicated = _mesh_replicated
        self._lock = threading.Lock()

        raw_cfg = json.loads((Path(model_path) / "config.json").read_text())
        self.flags = TP2LeverFlags.from_env()
        self.cfg = MuseTP2Config.from_hf_dict(raw_cfg, flags=self.flags)
        self._media_token_ids = frozenset((raw_cfg.get("image_token_id", 200092), raw_cfg.get("video_token_id", 200091)))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        rc = ttnn.FabricRouterConfig()
        # 4352 B packet size matches 1088 B bfloat8_b tiles (4 tiles/pkt) used by direct bf8 AR (-10 ms / 4k-52L)
        rc.max_packet_payload_size_bytes = 4352 if self.flags.prefill_bf8_act else 8192
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D, router_config=rc)
        self.mesh_device = ttnn.open_mesh_device(
            ttnn.MeshShape(1, 2),
            l1_small_size=32768,
            trace_region_size=256 * 1024 * 1024,
        )
        self.state_dict = LazyMuseStateDict(model_path)
        self.embed_w = self.state_dict["model.language_model.embed_tokens.weight"].to(torch.bfloat16)
        rope_len = ((max_seq_len + self.cfg.flags.prefill_chunk - 1) // self.cfg.flags.prefill_chunk) * self.cfg.flags.prefill_chunk
        self.model = MuseTP2Model(self.mesh_device, self.cfg, self.state_dict, max_rope_len=rope_len)
        self.kv_cache = MuseTP2KVCache(
            self.mesh_device,
            layer_types=self.cfg.layer_types,
            max_seq_len=max_seq_len,
            kv_dtype_mode=self.flags.kv_dtype,
        )
        self.banners = list(self.model.banners)
        self.lightning_indexer = None
        li_mode = self.flags.lightning_indexer_mode
        if li_mode is not None:
            from .lightning_indexer import DeviceLightningIndexer, MuseLightningIndexer

            if not self.flags.lightning_indexer_path:
                flag = {
                    "cpu": "MUSE_TP2_LIGHTNING_INDEXER=1",
                    "device": "MUSE_TP2_LIGHTNING_INDEXER_DEVICE=1",
                    "shadow": "MUSE_TP2_LIGHTNING_INDEXER_SHADOW=1",
                }[li_mode]
                raise ValueError(f"{flag} requires MUSE_TP2_LIGHTNING_INDEXER_PATH")
            if li_mode == "cpu":
                self.lightning_indexer = MuseLightningIndexer(
                    self.flags.lightning_indexer_path,
                    min_ctx=self.flags.lightning_indexer_min_ctx,
                )
            else:
                self.lightning_indexer = DeviceLightningIndexer(
                    self.flags.lightning_indexer_path,
                    mesh_device=self.mesh_device,
                    min_ctx=self.flags.lightning_indexer_min_ctx,
                    weight_dtype=self.flags.lightning_indexer_dtype,
                    shadow=(li_mode == "shadow"),
                )
            print(self.lightning_indexer.banner, flush=True)
            if self.lightning_indexer.banner not in self.banners:
                self.banners.append(self.lightning_indexer.banner)

        # Optional DFlash-2 prompt context projector (fc + hidden_norm) so RTX speculative
        # decode starts with full 2048-token draft context KV instead of only the final token.
        import os

        self._dflash_fc_w = None
        self._dflash_hnorm_w = None
        self._dflash_taps: tuple[int, ...] = (2, 14, 26, 38, 50)
        self._dflash_window: int = 2048
        asst_dir = Path(
            os.environ.get(
                "MUSE_TP2_ASSISTANT_PATH",
                str(Path(model_path).parent / "Muse-Glimmer-1.5-30B-INT4-assistant"),
            )
        )
        if os.environ.get("MUSE_TP2_DFLASH_CTX", "1") != "0" and asst_dir.is_dir():
            from .weights import cached_ttnn_tensor, resolve_tensor_cache_dir

            asst_sd = LazyMuseStateDict(str(asst_dir))
            dtag = f"muse_glimmer_15_dflash2_attn_{self.flags.attn_dtype}_mlp_{self.flags.mlp_dtype}"
            dcache = resolve_tensor_cache_dir(asst_sd, tp_size=self.cfg.tp_size, tag=dtag)
            self._dflash_fc_w = cached_ttnn_tensor(
                self.mesh_device,
                dcache,
                "fc_w",
                lambda: _mesh_replicated(
                    self.mesh_device,
                    asst_sd["fc.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
                    ttnn.bfloat8_b,
                ),
            )
            self._dflash_hnorm_w = cached_ttnn_tensor(
                self.mesh_device,
                dcache,
                "hidden_norm",
                lambda: ttnn.from_torch(
                    asst_sd["hidden_norm.weight"].to(torch.bfloat16).reshape(1, 1, 1, self.cfg.hidden_size),
                    device=self.mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                ),
            )
            b_dctx = (
                f"MUSE_TP2_DFLASH_CTX engaged: taps={self._dflash_taps} "
                f"window={self._dflash_window} dim={self.cfg.hidden_size} dtype=bf16"
            )
            print(b_dctx, flush=True)
            self.banners.append(b_dctx)

    def _embed_target(self, ids: list[int]):
        """Embed token ids and run MuseGlimmerModel's weightless fp32-acc RMSNorm on Blackhole."""
        torch = self._torch
        ttnn = self._ttnn
        e = self.embed_w[torch.tensor(ids, dtype=torch.long)].unsqueeze(0).unsqueeze(0)
        x_raw = self._mesh_replicated(self.mesh_device, e, ttnn.bfloat16)
        try:
            return ttnn.rms_norm(
                x_raw,
                weight=None,
                epsilon=self.cfg.rms_norm_eps,
                compute_kernel_config=self.model.norm_ck,
            )
        finally:
            x_raw.deallocate(True)

    def _embed_visual_chunk(self, ids, positions, rows):
        """Overlay already-normalized perception rows on normalized text embeddings."""
        ttnn = self._ttnn
        text = self._embed_target(ids)
        try:
            host = ttnn.to_torch(ttnn.get_device_tensors(text)[0])
            host[0, 0].index_copy_(0, positions, rows)
            return self._mesh_replicated(self.mesh_device, host, ttnn.bfloat16)
        finally:
            text.deallocate(True)

    def _next_token_from_hidden(self, normed_hidden, *, last_idx: int):
        """Compute next token from the last REAL token row `last_idx` via last-tile slice +
        on-device TP=2 sharded top-k argmax (3,200x smaller D2H than full-vocab readback)."""
        ttnn = self._ttnn
        rows = int(normed_hidden.shape[2])
        if last_idx < 0 or last_idx >= rows:
            raise ValueError(f"last_idx={last_idx} out of bounds for hidden rows={rows}")
        tile_start = (last_idx // 32) * 32
        local_idx = last_idx - tile_start
        h_tile = ttnn.slice(normed_hidden, [0, 0, tile_start, 0], [1, 1, tile_start + 32, self.cfg.hidden_size])
        try:
            # Softcap tanh is strictly monotonic -> raw=True is argmax-invariant (skips 3 full-vocab ops)
            logits = self.model.compute_logits(h_tile, raw=True)
        finally:
            h_tile.deallocate(True)
        try:
            return self._merge_argmax(logits, n_rows=local_idx + 1, vocab_per_chip=self.cfg.vocab_per_chip)[local_idx]
        finally:
            logits.deallocate(True)

    def prefill_and_export_pd(
        self,
        token_ids: list[int],
        *,
        export_dtype: str = "fp8",
        skip_lm_head: bool = False,
        on_begin=None,
        on_chunk_ready=None,
        on_finish=None,
        vision_rows=None,
    ):
        """Chunked 2048-token prefill with overlapped per-layer async FP8 `/pd/export`.

        Holds `self._lock` until `on_finish` completes (streaming) or an immutable
        `bytes` copy is materialized (non-streaming), so concurrent requests can
        never overwrite `kv_cache._pipe_buf` mid-send.
        """
        import gc

        # In-process only. The caller supplies normalized BF16 rows in expanded
        # prompt order, including video rows separated by timestamp tokens.
        media_positions = None
        if vision_rows is not None:
            torch = self._torch
            media_positions = [pos for pos, token in enumerate(token_ids) if token in self._media_token_ids]
            if not media_positions or (
                not isinstance(vision_rows, torch.Tensor)
                or vision_rows.device.type != "cpu"
                or vision_rows.dtype != torch.bfloat16
                or vision_rows.shape != (len(media_positions), self.cfg.hidden_size)
            ):
                raise ValueError("Muse vision rows must be CPU BF16 and match every perception placeholder")
            if not torch.isfinite(vision_rows).all().item():
                raise ValueError("Muse vision rows must be finite")

        next_media_row = 0
        with self._lock:
            n = len(token_ids)
            chunk = self.flags.prefill_chunk
            self.kv_cache.populated_layers.clear()
            self.kv_cache.populated_tokens = 0
            self.kv_cache.clear_swa_prev_kv()
            if self.lightning_indexer is not None:
                self.lightning_indexer.reset()
            use_dflash_ctx = self._dflash_fc_w is not None and self._dflash_hnorm_w is not None
            meta = self.kv_cache.start_pipelined_export(
                n,
                export_dtype=export_dtype,
                on_chunk_ready=on_chunk_ready,
                dflash_ctx_window=self._dflash_window if use_dflash_ctx else 0,
                hidden_size=self.cfg.hidden_size,
            )
            if on_begin is not None:
                on_begin(meta)
            pt_glob = self.kv_cache._seq_page_table(self.kv_cache.global_pages)
            next_tok = 0
            ctx_win_start = max(0, n - self._dflash_window)
            was_gc = gc.isenabled()
            gc.disable()
            try:
                for start in range(0, n, chunk):
                    sub = token_ids[start : min(n, start + chunk)]
                    n_real = len(sub)
                    # Pad to 512-token buckets (512, 1024, 1536, 2048) so only 4 TTNN SDPA/matmul
                    # shapes exist across all prompt lengths, eliminating live-request JIT stalls.
                    pad = (512 - (n_real % 512)) % 512
                    ids = sub + [0] * pad
                    media_end = next_media_row
                    if media_positions is not None:
                        media_end = bisect_left(media_positions, start + n_real, lo=next_media_row)
                    if media_end > next_media_row:
                        media_slice = slice(next_media_row, media_end)
                        local_positions = torch.tensor(media_positions[media_slice], dtype=torch.long) - start
                        x_tt = self._embed_visual_chunk(ids, local_positions, vision_rows[media_slice])
                        next_media_row = media_end
                    else:
                        x_tt = self._embed_target(ids)
                    need_ctx = use_dflash_ctx and (start + n_real > ctx_win_start)
                    cap_out: dict[int, object] | None = {} if need_ctx else None
                    normed = self.model.forward_hidden(
                        x_tt,
                        is_decode=False,
                        kv_cache=self.kv_cache,
                        page_table=pt_glob if start > 0 else None,
                        chunk_start=start,
                        n_real_tokens=n_real,
                        capture_layers=self._dflash_taps if need_ctx else None,
                        captured_out=cap_out,
                        lightning_indexer=self.lightning_indexer,
                        total_tokens=n,
                    )
                    x_tt.deallocate(True)
                    if need_ctx and cap_out is not None:
                        ttnn = self._ttnn
                        taps = [cap_out[lid] for lid in self._dflash_taps]
                        cat = ttnn.concat(taps, dim=-1)
                        for t in taps:
                            t.deallocate(True)
                        proj = ttnn.linear(
                            cat,
                            self._dflash_fc_w,
                            dtype=ttnn.bfloat16,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            compute_kernel_config=self.model.norm_ck,
                        )
                        cat.deallocate(True)
                        ctx_h = ttnn.rms_norm(
                            proj,
                            weight=self._dflash_hnorm_w,
                            epsilon=self.cfg.rms_norm_eps,
                            compute_kernel_config=self.model.norm_ck,
                        )
                        proj.deallocate(True)
                        self.kv_cache.write_dflash_ctx_chunk(ctx_h, start_pos=start, n_real=n_real)
                        ctx_h.deallocate(True)
                    if start + n_real >= n and not skip_lm_head:
                        next_tok = self._next_token_from_hidden(normed, last_idx=n_real - 1)
                    normed.deallocate(True)
                payload = self.kv_cache.finish_pipelined_export(next_token=next_tok)
                if on_finish is not None:
                    on_finish(next_tok)
                    return None, next_tok
                if on_chunk_ready is not None:
                    return bytes(payload), next_tok
                return bytes(payload)
            finally:
                self.kv_cache.clear_swa_prev_kv()
                if was_gc:
                    gc.enable()

    def warmup_prefill_shapes(self) -> None:
        """Pre-compile all 4 final-chunk bucket shapes (2048 + {512,1024,1536,2048}) at startup
        so live requests never pay a 15-20s TTNN JIT stall on a new prompt length."""
        import os

        if os.environ.get("MUSE_TP2_SKIP_WARMUP", "0").strip().lower() in ("1", "true", "yes"):
            return
        t0 = time.perf_counter()
        chunk = self.flags.prefill_chunk
        buckets = (512, 1024, 1536, chunk)
        for rem in buckets:
            self.prefill_and_export_pd([1] * (chunk + rem), export_dtype="fp8", skip_lm_head=True)
        dt = time.perf_counter() - t0
        banner = f"MUSE_TP2_PREFILL_WARMUP engaged: buckets={buckets} done_s={dt:.1f}"
        print(banner, flush=True)
        self.banners.append(banner)

    def generate_chat(self, messages: list[dict], *, max_tokens: int = 256, reasoning_effort: str | None = None):
        kwargs = {"tokenize": True, "add_generation_prompt": True}
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        raw_prompt = self.tokenizer.apply_chat_template(messages, **kwargs)
        prompt_ids = list(raw_prompt["input_ids"]) if hasattr(raw_prompt, "keys") else list(raw_prompt)
        # Minimal greedy bring-up loop; traced decode + batched DFlash-2 plugs in here
        with self._lock:
            out_ids: list[int] = []
            seq = list(prompt_ids)
            for _ in range(max_tokens):
                n_real = len(seq)
                pad = (32 - (n_real % 32)) % 32
                x_tt = self._embed_target(seq + [0] * pad)
                normed = self.model.forward_hidden(x_tt, is_decode=False)
                x_tt.deallocate(True)
                tok = self._next_token_from_hidden(normed, last_idx=n_real - 1)
                normed.deallocate(True)
                out_ids.append(tok)
                seq.append(tok)
                if tok == self.tokenizer.eos_token_id:
                    break
            return self.tokenizer.decode(out_ids, skip_special_tokens=True), len(prompt_ids), len(out_ids)


def start_pd_tcp_server(engine, host: str, port: int, *, media_enabled: bool = False):
    """Zero-copy raw TCP binary `/pd/export` server (eliminates ~150 ms HTTP/ASGI chunking
    on 68 MB FP8 payloads over 40GbE).

    Wire framing:
      Request:  `<I` (uint32 JSON len) + UTF-8 JSON `{"tokens": [...], "kv_dtype": "fp8"}`
      Response: `<Q` (uint64 payload len) + raw `/pd/export` binary payload (sent via sendall(memoryview))
    """
    import re
    import socket
    import struct

    if media_enabled and host != "127.0.0.1":
        raise ValueError("the media P/D listener must bind to IPv4 loopback")

    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = conn.recv_into(mv[got:])
            if k <= 0:
                raise EOFError("client closed")
            got += k
        return bytes(buf)

    def _handle(conn: socket.socket):
        import queue

        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
            while True:
                hdr = _recv_exact(conn, 4)
                (rlen,) = struct.unpack("<I", hdr)
                if rlen == 0 or rlen > 32 * 1024 * 1024:
                    # Quietly close non-Protocol-V2 probes (e.g. HTTP GET health checks hitting :8000)
                    return
                req = json.loads(_recv_exact(conn, rlen).decode("utf-8"))
                media_kwargs = {}
                media_count = req.get("vision_rows_bf16", 0)
                media_salt = req.get("visual_cache_salt")
                if "visual_cache_salt" in req or "vision_rows_bf16" in req:
                    if (
                        not media_enabled or req.get("stream") is not True
                        or req.get("skip_lm_head") is not True
                        or not isinstance(media_salt, str) or not re.fullmatch(r"[a-f0-9]{64}", media_salt)
                        or type(media_count) is not int or not 0 <= media_count <= 8192
                    ):
                        return
                    tokens = req.get("tokens")
                    if not isinstance(tokens, list) or not all(
                        type(token) is int and 0 <= token < engine.cfg.vocab_size for token in tokens
                    ):
                        return
                    if sum(token in engine._media_token_ids for token in tokens) != media_count:
                        return
                if media_count:
                    width = engine.cfg.hidden_size
                    torch = engine._torch
                    # Keep receive buffers writable for frombuffer and avoid a
                    # second full copy of the visual portion.
                    try:
                        conn.settimeout(15)
                        raw = bytearray(media_count * width * 2)
                        view = memoryview(raw)
                        while view:
                            received = conn.recv_into(view)
                            if received == 0:
                                return
                            view = view[received:]
                    except TimeoutError:
                        return
                    finally:
                        conn.settimeout(None)
                    media_kwargs["vision_rows"] = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(
                        media_count, width
                    )
                if req.get("stream", False):
                    # Protocol V2: framed async streaming overlapped with prefill (eliminates 68MB burst + RTO)
                    send_q: queue.Queue = queue.Queue()
                    send_err: list[BaseException] = []
                    sender_started = False

                    def _sender():
                        try:
                            hdr_res = engine.kv_cache._pipe_hdr_reserve
                            mv = memoryview(engine.kv_cache._pipe_buf)
                            while True:
                                item = send_q.get()
                                if item is None:
                                    break
                                kind = item[0]
                                if kind == 1:
                                    meta_b = item[1]
                                    conn.sendall(struct.pack("<BI", 1, len(meta_b)))
                                    conn.sendall(meta_b)
                                elif kind == 2:
                                    k_off, nbytes, v_off, vnbytes = item[1]
                                    if nbytes > 0:
                                        conn.sendall(struct.pack("<BQQ", 2, k_off, nbytes))
                                        conn.sendall(mv[hdr_res + k_off : hdr_res + k_off + nbytes])
                                    if vnbytes > 0:
                                        conn.sendall(struct.pack("<BQQ", 2, v_off, vnbytes))
                                        conn.sendall(mv[hdr_res + v_off : hdr_res + v_off + vnbytes])
                        except BaseException as exc:
                            send_err.append(exc)

                    st = threading.Thread(target=_sender, daemon=True)

                    def _on_begin(meta):
                        nonlocal sender_started
                        if media_salt is not None:
                            meta = dict(meta, vision_rows_bf16=media_count, visual_cache_salt=media_salt)
                        st.start()
                        sender_started = True
                        send_q.put((1, json.dumps(meta, separators=(",", ":")).encode("utf-8")))

                    def _on_ready(k_off, kn, v_off, vn):
                        send_q.put((2, (k_off, kn, v_off, vn)))

                    def _on_finish(next_tok: int):
                        send_q.put(None)
                        st.join()
                        if send_err:
                            raise send_err[0]
                        conn.sendall(struct.pack("<BI", 3, int(next_tok)))

                    try:
                        engine.prefill_and_export_pd(
                            req["tokens"],
                            export_dtype=req.get("kv_dtype", "fp8"),
                            skip_lm_head=bool(req.get("skip_lm_head", False)),
                            on_begin=_on_begin,
                            on_chunk_ready=_on_ready,
                            on_finish=_on_finish,
                            **media_kwargs,
                        )
                    finally:
                        if sender_started and st.is_alive():
                            send_q.put(None)
                            st.join()
                else:
                    payload = engine.prefill_and_export_pd(req["tokens"], export_dtype=req.get("kv_dtype", "fp8"))
                    conn.sendall(struct.pack("<Q", len(payload)))
                    conn.sendall(payload)
        except EOFError:
            pass
        finally:
            conn.close()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)

    def _accept_loop():
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=_handle, args=(conn,), daemon=True).start()

    threading.Thread(target=_accept_loop, daemon=True).start()
    return srv


def main(argv=None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-1.5-30B-tp2")
    ap.add_argument("--max-seq-len", type=int, default=131072)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--pd-tcp-port", type=int, default=0, help="Optional zero-copy raw TCP /pd/export port")
    ap.add_argument("--pd-media-tcp-port", type=int, default=0, help="Trusted media P/D listener on IPv4 loopback")
    args = ap.parse_args(argv)

    engine = TP2ServingEngine(args.model_path, max_seq_len=args.max_seq_len)
    engine.warmup_prefill_shapes()
    if args.pd_tcp_port > 0:
        start_pd_tcp_server(engine, args.host, args.pd_tcp_port)
        print(f"MUSE_TP2_PD_TCP engaged: {args.host}:{args.pd_tcp_port} (zero-copy 40GbE)", flush=True)
    if args.pd_media_tcp_port > 0:
        start_pd_tcp_server(engine, "127.0.0.1", args.pd_media_tcp_port, media_enabled=True)
        print(f"MUSE_TP2_PD_MEDIA_TCP engaged: 127.0.0.1:{args.pd_media_tcp_port}", flush=True)
    app = build_app(engine, args.model_id)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
