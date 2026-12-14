"""pd-router --token-log DIR: per-request token ids of production traffic, for offline drafter studies.

One JSON line per finished request in DIR/tokens-YYYYMMDD.jsonl (UTC date of the finish). Local disk only; nothing is
sent anywhere. Fields:

  ts, t            the router record's arrival time (ISO, UTC) and the finish time (epoch s)
  session, route   the router's session key and final route (rtx, tt-serve, tt-direct, ...); kind = chat|completion
  status           HTTP status the client saw (None when no backend answered)
  prompt_len       len(prompt ids) (the router's own tokenization: chat template + tokenizer of the decode model)
  prompt_full      true: prompt_ids is the whole prompt (first time this process sees the session, the session fell
                   out of the LRU, or there is no session key); false: prompt_ids are the ids after the longest
                   common prefix with the session's previous LOGGED prompt, and lcp is that prefix length
  lcp              see above (0 with prompt_full)
  prompt_ids       full prompt or delta (see above); null when the router could not tokenize the request
  out_ids          output token ids of choice 0: the stream's own token_ids when the backend sent them (only when the
                   client asked for return_token_ids; the router never changes the request for logging), else the
                   output text re-tokenized with the router's tokenizer, and then out_ids_from_text = true
  out_ids_from_text  see above. Re-tokenized ids are an approximation: reasoning is rendered as
                   "<reasoning>\\n</think>\\n\\n<content>" and tool calls in the qwen3_xml form; tokenization of a
                   decoded string can merge differently from what the model sampled
  finish_reason, usage   as the backend reported them (usage: the router record's)

Rebuild: prompt(record) = prev_prompt(session)[:lcp] + prompt_ids, where prev_prompt is the previous record of the
same session in file order (token_log_to_replay.py). The writer thread is the only place the per-session state
changes, so file order IS the order the deltas were computed in.

Cost on the event loop: one list append per relayed chunk and one queue.put_nowait per finished request. Parsing,
re-tokenization, the LCP and the write run on one daemon thread. A full queue or any error drops that record and counts
it (stats()["errors"]); a request never waits for or fails because of the log.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import OrderedDict
from pathlib import Path

from tracker import _pack, lcp_bytes

log = logging.getLogger("pd.router.token_log")


def parse_output(chunks: list[bytes], stream: bool) -> dict:
    """Choice 0 of a relayed answer: {"token_ids": [...] | None, "text": str, "finish_reason", "usage"}."""
    evs: list[dict] = []
    raw = b"".join(chunks)
    if stream:
        for line in raw.split(b"\n"):
            if not line.startswith(b"data:"):
                continue
            p = line[5:].strip()
            if not p or p == b"[DONE]":
                continue
            try:
                evs.append(json.loads(p))
            except ValueError:
                continue
    elif raw:
        try:
            js = json.loads(raw)
            if isinstance(js, dict):
                evs.append(js)
        except ValueError:
            pass
    tids: list[int] = []
    have_tids = False
    reasoning, content, tools = [], [], OrderedDict()
    finish = usage = None
    for ev in evs:
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            if (ch.get("index") or 0) != 0:
                continue
            if isinstance(ch.get("token_ids"), list):
                have_tids = True
                tids.extend(int(x) for x in ch["token_ids"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if isinstance(ch.get("text"), str):
                content.append(ch["text"])
            m = ch.get("delta") if stream else ch.get("message")
            if not isinstance(m, dict):
                continue
            r = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(r, str):
                reasoning.append(r)
            if isinstance(m.get("content"), str):
                content.append(m["content"])
            for i, tc in enumerate(m.get("tool_calls") or []):
                k = tc.get("index", i) if stream else i
                fn = tc.get("function") or {}
                cur = tools.setdefault(k, {"name": "", "arguments": ""})
                cur["name"] += fn.get("name") or ""
                a = fn.get("arguments")
                cur["arguments"] += a if isinstance(a, str) else (json.dumps(a) if a is not None else "")
    text = ""
    if reasoning:
        text = "".join(reasoning) + "\n</think>\n\n"
    text += "".join(content)
    for tc in tools.values():
        text += _tool_xml(tc["name"], tc["arguments"])
    return {"token_ids": tids if have_tids else None, "text": text, "finish_reason": finish, "usage": usage}


def _tool_xml(name: str, arguments: str) -> str:
    """qwen3_xml tool-call rendering (what the model generates before the parser turns it into JSON)."""
    try:
        args = json.loads(arguments) if arguments else {}
    except ValueError:
        args = None
    s = f"\n\n<tool_call>\n<function={name}>\n"
    if isinstance(args, dict):
        for k, v in args.items():
            s += f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
    else:
        s += arguments + "\n"
    return s + "</function>\n</tool_call>"


class TokenLog:
    def __init__(self, dirpath: str, tokenizer, max_sessions: int = 512, max_tokens: int = 64 << 20,
                 max_queue: int = 2048, start: bool = True):
        self.dir = Path(dirpath)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tok = tokenizer
        self.max_sessions, self.max_tokens = max_sessions, max_tokens
        self.prev: OrderedDict[str, bytes] = OrderedDict()  # session -> packed ids of its last logged prompt
        self.prev_tokens = 0
        self.q: queue.Queue = queue.Queue(max_queue)
        self.errors = 0
        self.dropped = 0  # of errors: queue full
        self.written = 0
        self.bytes = 0
        self.last_error: str | None = None
        self._f = None
        self._day = None
        self._t = None
        if start:
            self._t = threading.Thread(target=self._run, name="pd-token-log", daemon=True)
            self._t.start()

    # ---- event-loop side ---------------------------------------------------------------------------------------
    def submit(self, item: dict) -> None:
        try:
            self.q.put_nowait(item)
        except queue.Full:
            self.dropped += 1
            self.errors += 1
        except Exception as e:  # noqa: BLE001
            self._err(e)

    def stats(self) -> dict:
        return {"dir": str(self.dir), "written": self.written, "bytes": self.bytes, "errors": self.errors,
                "dropped_queue_full": self.dropped, "queued": self.q.qsize(), "sessions": len(self.prev),
                "session_tokens": self.prev_tokens, "last_error": self.last_error}

    def close(self, timeout: float = 5.0) -> None:
        if self._t is not None:
            try:
                self.q.put(None, timeout=timeout)
            except queue.Full:
                pass
            self._t.join(timeout)
        if self._f is not None:
            try:
                self._f.close()
            except OSError:
                pass
            self._f = None

    # ---- writer thread -----------------------------------------------------------------------------------------
    def _err(self, e: BaseException) -> None:
        self.errors += 1
        self.last_error = f"{type(e).__name__}: {e}"[:300]
        if self.errors <= 10 or self.errors % 1000 == 0:
            log.warning("PD_ROUTER token-log error #%d: %s", self.errors, self.last_error)

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            try:
                self.write(self.record(item))
                self.remember(item.get("session"), item.get("ids"))
            except Exception as e:  # noqa: BLE001 - logging is best effort
                self._err(e)
            if self.q.empty() and self._f is not None:
                try:
                    self._f.flush()
                except Exception as e:  # noqa: BLE001
                    self._err(e)
        if self._f is not None:
            try:
                self._f.flush()
            except Exception as e:  # noqa: BLE001
                self._err(e)

    def prompt_delta(self, session: str | None, ids: list[int]) -> tuple[bool, int, list[int]]:
        """(prompt_full, lcp, ids to log) of this prompt against the session's previous logged prompt. Pure: the
        session state changes only in remember(), once the line is written (a lost line must not become a base)."""
        old = self.prev.get(session) if session is not None else None
        if old is None:
            return True, 0, ids
        n = lcp_bytes(old, _pack(ids))
        return False, n, ids[n:]

    def remember(self, session: str | None, ids: list[int] | None) -> None:
        if session is None or ids is None:
            return
        old = self.prev.pop(session, None)
        if old is not None:
            self.prev_tokens -= len(old) // 4
        self.prev[session] = _pack(ids)
        self.prev_tokens += len(ids)
        while self.prev and (len(self.prev) > self.max_sessions or self.prev_tokens > self.max_tokens):
            _, ev = self.prev.popitem(last=False)
            self.prev_tokens -= len(ev) // 4

    def out_ids(self, text: str) -> list[int]:
        if not text:
            return []
        hf = getattr(self.tok, "tok", None)  # tokenize_hf.HFTokenizer: the raw HF tokenizer, no BOS/specials added
        if hf is not None and hasattr(hf, "encode"):
            return list(hf.encode(text, add_special_tokens=False))
        return list(self.tok.text_ids(text))

    def record(self, item: dict) -> dict:
        ids = item.get("ids")
        out = parse_output(item.get("chunks") or [], bool(item.get("stream")))
        r = {"ts": item.get("ts"), "t": round(item.get("t") or time.time(), 3), "session": item.get("session"),
             "route": item.get("route"), "kind": item.get("kind"), "status": item.get("status")}
        if ids is None:
            r.update(prompt_len=None, prompt_full=True, lcp=0, prompt_ids=None)
        else:
            full, n, delta = self.prompt_delta(item.get("session"), ids)
            r.update(prompt_len=len(ids), prompt_full=full, lcp=n, prompt_ids=delta)
        if out["token_ids"] is not None:
            r.update(out_ids=out["token_ids"], out_ids_from_text=False)
        else:
            r.update(out_ids=self.out_ids(out["text"]), out_ids_from_text=True)
        r["finish_reason"] = out["finish_reason"]
        r["usage"] = item.get("usage") if item.get("usage") is not None else out["usage"]
        return r

    def write(self, r: dict) -> None:
        day = time.strftime("%Y%m%d", time.gmtime(r["t"]))
        if day != self._day or self._f is None:
            if self._f is not None:
                self._f.close()
            self._f = open(self.dir / f"tokens-{day}.jsonl", "a", buffering=1 << 20)
            self._day = day
        line = json.dumps(r, separators=(",", ":")) + "\n"
        self._f.write(line)
        self.written += 1
        self.bytes += len(line)
