"""QWEN36_HOST_SAMPLE_WHY: say which request sent a decode step to host sampling, and why.

The device sampler (QWEN36_DEVICE_SAMPLE) and the batched MTP step (QWEN36_MTP_BATCH) serve a decode
step only when EVERY resident row can be sampled on device. One row that asks for logprobs, a
penalty, min_p, logit_bias, a grammar, ... sends the whole step to the host sampler, and the MTP
step falls back to plain decode for every user ("QWEN36_MTP_BATCH plain-decode fallback (host
sampling)"). That log line names no request and no parameter. With this flag on,
TTModelRunner.check_perform_device_sampling reports each refusal here, and this module logs ONE
line per (request, check):

    QWEN36_HOST_SAMPLE_WHY host sampling: req=<request id> check=<check> params=<name>=<value>,...

* <check> is the return point that refused device sampling (CHECKS below).
* params are the request's own client-visible parameters that make it fail that check (OpenAI
  names; logprobs is the top-N count vLLM keeps: chat `logprobs: true` alone is 0). A check
  that no single request explains (a config-level refusal) logs req=- once.
* Only request ids and numeric values / counts / kinds are logged: never prompt text, never
  logit_bias keys, bad_words strings, allowed token ids or grammar bodies.
* Rate limit: at most RATE_LINES lines per RATE_WINDOW_S; the number suppressed is carried on the
  next line that gets out. A request is logged at most once per check (bounded memory; forgotten
  when the request finishes).

Inert unless QWEN36_HOST_SAMPLE_WHY=1. Pure Python, no torch / vLLM imports (unit-tested in
tests/test_host_sample_why.py).
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict

ENV = "QWEN36_HOST_SAMPLE_WHY"
BANNER = "QWEN36_HOST_SAMPLE_WHY engaged"
TAG = "QWEN36_HOST_SAMPLE_WHY host sampling:"
RATE_LINES = 30
RATE_WINDOW_S = 60.0
MAX_SEEN = 8192

# The return points of check_perform_device_sampling, in order.
CHECKS = (
    "greedy-only",          # greedy-only device sampler, a temperature>0 row
    "sampling-tensors",     # temperature / top_k / top_p tensors missing
    "num-reqs",             # no row count
    "device-k",             # the device sampler's candidate width is 0
    "top_k",                # a sampled row's top_k above the device's exact bound
    "top_p",                # a sampled row's top_p outside (0, 1]
    "temperature",          # a sampled row's temperature outside (0, 100]
    "penalty",              # presence / frequency / repetition penalty not at its default
    "host-only-params",     # min_p, logit_bias, min_tokens, allowed_token_ids, bad_words, custom logitsprocs
    "structured-output",    # response_format / guided decoding / tool_choice required or named
    "logprobs",             # logprobs on a 2-device mesh (device logprobs need 8 or 32 devices)
)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else round(f, 4)


def _structured_kind(so) -> str:
    """The kind of structured output a request asks for (never its body)."""
    for k in ("json", "regex", "choice", "grammar", "json_object", "structural_tag"):
        v = getattr(so, k, None)
        if v not in (None, False, "", [], {}):
            return k
    return "set"


def request_offenders(sp, check: str, topk_max: int = 0) -> list[tuple[str, object]]:
    """The client-visible parameters of ONE request (a vLLM SamplingParams, or anything with the
    same attributes) that fail `check`. [] when the request does not explain the check."""
    if sp is None:
        return []
    out: list[tuple[str, object]] = []
    temp = _num(getattr(sp, "temperature", None))
    sampled = temp is not None and temp != 0
    if check == "greedy-only":
        if sampled:
            out.append(("temperature", temp))
    elif check == "top_k":
        k = _num(getattr(sp, "top_k", None))
        if sampled and k is not None and k > 0 and (topk_max <= 0 or k > topk_max):
            out.append(("top_k", k))
    elif check == "top_p":
        p = _num(getattr(sp, "top_p", None))
        if sampled and p is not None and not (0.0 < p <= 1.0):
            out.append(("top_p", p))
    elif check == "temperature":
        if sampled and not (0.0 < temp <= 100.0):
            out.append(("temperature", temp))
    elif check == "penalty":
        for name, dflt in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
            v = _num(getattr(sp, name, None))
            if v is not None and v != dflt:
                out.append((name, v))
    elif check == "host-only-params":
        v = _num(getattr(sp, "min_p", None))
        if v:
            out.append(("min_p", v))
        lb = getattr(sp, "logit_bias", None)
        if lb:
            out.append(("logit_bias", f"{len(lb)} entries"))
        v = _num(getattr(sp, "min_tokens", None))
        if v:
            out.append(("min_tokens", v))
        at = getattr(sp, "allowed_token_ids", None)
        if at:
            out.append(("allowed_token_ids", f"{len(at)} ids"))
        bw = getattr(sp, "bad_words", None)
        if bw:
            out.append(("bad_words", f"{len(bw)} words"))
    elif check == "structured-output":
        so = getattr(sp, "structured_outputs", None)
        if so is not None:
            out.append(("response_format/tool_choice", _structured_kind(so)))
    elif check == "logprobs":
        lp = getattr(sp, "logprobs", None)
        if lp is not None:
            out.append(("logprobs(top_logprobs)", _num(lp)))
    return out


class HostSampleWhy:
    """One per model runner. note() is called only when a decode step was refused device sampling."""

    def __init__(self, log, clock=time.monotonic, rate_lines: int = RATE_LINES,
                 rate_window_s: float = RATE_WINDOW_S, max_seen: int = MAX_SEEN):
        self._log = log
        self._clock = clock
        self._rate_lines = int(rate_lines)
        self._rate_window_s = float(rate_window_s)
        self._max_seen = int(max_seen)
        self._seen: OrderedDict = OrderedDict()  # (req_id or None, check) -> None
        self._window_t0 = None
        self._window_n = 0
        self._suppressed = 0
        self.lines = 0
        self._log(f"{BANNER}: one line per request that sends a decode step to host sampling (check + its "
                  f"client-visible params; ids and numbers only, never prompt text; <= {self._rate_lines} lines "
                  f"per {self._rate_window_s:.0f} s)")

    def _emit(self, msg: str) -> None:
        now = self._clock()
        if self._window_t0 is None or now - self._window_t0 >= self._rate_window_s:
            self._window_t0, self._window_n = now, 0
        if self._window_n >= self._rate_lines:
            self._suppressed += 1
            return
        self._window_n += 1
        if self._suppressed:
            msg += f" (suppressed={self._suppressed} earlier lines over the rate limit)"
            self._suppressed = 0
        self.lines += 1
        self._log(msg)

    def _first(self, key) -> bool:
        if key in self._seen:
            return False
        self._seen[key] = None
        while len(self._seen) > self._max_seen:
            self._seen.popitem(last=False)
        return True

    def note(self, check: str, rows, topk_max: int = 0, detail: str = "") -> None:
        """rows: [(req_id, SamplingParams-like)] of the batch's live rows. Logs every row that
        explains `check` (once per request and check); req=- once when none does."""
        n = 0
        hit = False
        for req_id, sp in rows:
            n += 1
            bad = request_offenders(sp, check, topk_max)
            if not bad:
                continue
            hit = True
            if not self._first((req_id, check)):
                continue
            params = ",".join(f"{k}={v}" for k, v in bad)
            self._emit(f"{TAG} req={req_id} check={check} params={params}")
        if not hit and self._first((None, check)):
            extra = f" detail={detail}" if detail else ""
            self._emit(f"{TAG} req=- check={check} params=-{extra} rows={n}")

    def forget(self, req_id) -> None:
        for key in [k for k in self._seen if k[0] == req_id]:
            del self._seen[key]
