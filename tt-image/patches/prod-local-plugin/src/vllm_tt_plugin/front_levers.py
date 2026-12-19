# SPDX-License-Identifier: Apache-2.0
"""pp/host2: serving front-end levers on the TTFT path outside the model (API-server process).

Attribution (S2-hg-ft boot 2026-10-19, B=1, client/API/engine/runner clocks on CLOCK_MONOTONIC): of the time between
the client's request and the runner, and between the runner and the client's first content token, two hops scale with
the prompt and the rest is ~10 ms:
  render  (chat template + tokenize, one executor thread)          11 / 37 / 71 ms at 4k / 16k / 32k
  api_out (first output -> first SSE chunk; the detokenizer's      5 / 16 / 34 ms
           first DecodeStream.step decodes the WHOLE prompt)

QWEN36_FRONT_TOKSPLIT=1
    A long prompt text (>= MIN_CHARS) is cut into up to PIECES pieces, only just after a [\\r\\n] run and before a
    letter or digit, and encoded with one encode_batch (the tokenizers library runs the pieces in parallel, GIL
    released). For a ByteLevel BPE behind a regex pre-tokenizer whose newline patterns end at the newline run and
    whose letter/digit patterns cannot take a preceding newline (Qwen2/3), such a cut is a pre-token boundary, BPE
    never merges across pre-tokens, and NFC does not compose a newline with a letter: the ids are the same. Falls
    back to vLLM's call whenever the request asks for offsets, uses other encode kwargs, would need truncation, a
    piece was truncated (stale backend truncation state), or fewer than 2 cuts exist.
    Boot self-test (fail closed): the ids of vLLM's own tokenizer call on a built-in corpus (prose, code, CJK, emoji,
    digits, CRLF, combining marks, chat special tokens) must equal the split path's, bitwise; the wrong-input branch
    cuts mid-word through the same encoder and must differ (else the comparison is blind). It also times both on
    this host. _MUSTFAIL=1 serves mid-word cuts, so the self-test must refuse.

QWEN36_FRONT_DETOK_WINDOW=1
    vLLM's FastIncrementalDetokenizer primes tokenizers' DecodeStream with every prompt id, so the first step decodes
    the whole prompt. Primed with the last WINDOW prompt ids instead: a ByteLevel decode of the window and of the
    window + new ids differ only in the new ids' text (a partial UTF-8 sequence at the window start garbles both
    alike). The window is the shortest suffix of WINDOW..2*WINDOW ids that decodes with no U+FFFD; a prompt ending
    inside a multi-byte character keeps the full priming (vLLM itself then emits prompt text on the first step, and a
    window would emit different prompt text; chat prompts end with the ASCII generation prompt). Boot self-test (fail closed): full-prompt and window priming give identical step text over many cut
    points, with and without skip_special_tokens, including a cut inside a multi-token character; the wrong-input
    branch primes with no context at that cut and must differ. _MUSTFAIL=1 primes with no context.

Both act only in the API-server process and only after their self-test passed in that process (the self-tests run
once, right after OpenAIServingChat is constructed, on the served tokenizer). Off: nothing is patched.
"""

from __future__ import annotations

import functools
import logging
import os
import time

ENV_TOKSPLIT = "QWEN36_FRONT_TOKSPLIT"
ENV_TOKSPLIT_MF = "QWEN36_FRONT_TOKSPLIT_MUSTFAIL"
ENV_DETOK = "QWEN36_FRONT_DETOK_WINDOW"
ENV_DETOK_MF = "QWEN36_FRONT_DETOK_WINDOW_MUSTFAIL"

MIN_CHARS = 8192
MAX_PIECES = 4
WINDOW = 8

try:
    from vllm_tt_plugin.logger import init_tt_logger

    logger = init_tt_logger(__name__)
except Exception:  # host unit tests
    logger = logging.getLogger(__name__)

_state = {"tok_ok": False, "detok_ok": False, "backend": None, "pieces": 0, "tok_mf": False, "detok_mf": False,
          "post_noop": False, "tok_used": 0, "tok_fallback": 0, "selftested": False}


def _on(name):
    v = (os.environ.get(name) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{name}={v!r}: only 0 or 1 is defined")
    return v == "1"


# ------------------------------------------------------------------------------------------------------ tokenization
def _safe_cut(text, i):
    return text[i - 1] in "\r\n" and (text[i].isalpha() or text[i].isdigit())


def split_points(text, pieces, unsafe=False):
    """Cut positions (sorted, distinct) near len/pieces multiples. Safe cuts: just after a [\\r\\n] run, before a
    letter or digit. unsafe=True (the wrong-input branch / MUSTFAIL): inside a run of letters instead."""
    n, out = len(text), []
    for k in range(1, pieces):
        i = k * n // pieces
        while 0 < i < n:
            if unsafe:
                if text[i - 1].isalpha() and text[i].isalpha():
                    break
            elif _safe_cut(text, i):
                break
            i += 1
        if 0 < i < n and (not out or i > out[-1]):
            out.append(i)
    return out


def split_encode(backend, text, pieces, unsafe=False):
    """ids of `text` via encode_batch over its pieces, or None (no cut found / a piece was truncated)."""
    pts = split_points(text, pieces, unsafe=unsafe)
    if not pts:
        return None
    bounds = [0, *pts, len(text)]
    encs = backend.encode_batch([text[a:b] for a, b in zip(bounds, bounds[1:])], add_special_tokens=False)
    # The backend keeps the truncation state vLLM's last HF call set. A piece that hit it was cut short (encode_batch
    # does not report it in .overflowing): fall back to the tokenizer's own call.
    trunc = getattr(backend, "truncation", None)
    if trunc and any(len(e.ids) >= int(trunc.get("max_length") or 0) for e in encs):
        return None
    ids = []
    for e in encs:
        ids.extend(e.ids)
    return ids


def selftest_corpus():
    """Deterministic texts that exercise the cut rule: every one longer than 3 * MIN_CHARS."""
    para = ("The quick brown fox jumps over the lazy dog. It's 2026 and we'll test, don't we? "
            "Numbers 12345 67890, a tab\there, and   spaces before a newline   \n")
    code = ("def f(x):\n    return x * 2  # comment\n\nclass A:\n    pass\n\n"
            "for i in range(10):\n\tprint(i)\n\n12 = 'digit after newline'\n")
    intl = ("中文测试，模型应该正确处理。\n日本語のテキスト。\n한국어 텍스트입니다.\nÜber naïve café — e\u0301 combining\n"
            "emoji 😀😀🧪 and 𝔘𝔫𝔦𝔠𝔬𝔡𝔢\nالعربية نص\nкириллица текст\n")
    chat = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    crlf = para.replace("\n", "\r\n")
    texts = []
    for body in (para * 400, code * 500, intl * 300, (para + code + intl) * 150, crlf * 400,
                 "\n".join(["line"] * 9000), (para + "\n\n\n" + intl + "\n \n") * 200):
        texts.append(chat.format(body))
    return texts


def toksplit_selftest(tokenizer, pieces, mustfail=False, encode_kwargs=None):
    """Raises RuntimeError (REFUSED) unless the split path reproduces tokenizer(text, **kw)["input_ids"] exactly on
    the corpus and the wrong-input branch differs. Returns timing info."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch"):
        raise RuntimeError("QWEN36_FRONT_TOKSPLIT self-test REFUSED: the served tokenizer has no tokenizers backend")
    texts = selftest_corpus()
    bad, blind_ok, t_full, t_split = [], False, [], []
    for k, text in enumerate(texts):
        kw = dict(encode_kwargs or {"truncation": True, "max_length": 4 * len(text) + 16, "add_special_tokens": False})
        t0 = time.perf_counter()
        ref = list(tokenizer(text, **kw)["input_ids"])
        t1 = time.perf_counter()
        got = split_encode(backend, text, pieces, unsafe=mustfail)
        t2 = time.perf_counter()
        t_full.append(t1 - t0)
        t_split.append(t2 - t1)
        if got != ref:
            bad.append(k)
        wrong = split_encode(backend, text, pieces, unsafe=True)
        if wrong is not None and wrong != ref:
            blind_ok = True
    if not blind_ok:
        raise RuntimeError("QWEN36_FRONT_TOKSPLIT self-test REFUSED: mid-word cuts reproduced every text (the "
                           "comparison is blind)")
    if bad:
        raise RuntimeError(f"QWEN36_FRONT_TOKSPLIT self-test REFUSED: split ids differ from the tokenizer's on "
                           f"corpus texts {bad} (mustfail={mustfail})")
    post_noop = backend.encode("x", add_special_tokens=True).ids == backend.encode("x", add_special_tokens=False).ids
    longest = max(range(len(texts)), key=lambda i: len(texts[i]))
    return {"texts": len(texts), "full_ms": round(t_full[longest] * 1e3, 2), "split_ms": round(t_split[longest] * 1e3, 2),
            "chars": len(texts[longest]), "post_noop": post_noop, "backend": backend}


def _install_toksplit():
    from vllm.renderers import base as rbase

    BR = rbase.BaseRenderer
    orig = BR._tokenize_prompt

    @functools.wraps(orig)
    def _tokenize_prompt(self, prompt, params):
        st = _state
        if st["tok_ok"]:
            text = prompt.get("prompt") if isinstance(prompt, dict) else None
            if isinstance(text, str) and len(text) >= MIN_CHARS and not self._wants_offsets(prompt, params):
                kw = params.get_encode_kwargs()
                if set(kw) <= {"truncation", "max_length", "add_special_tokens"} and (
                    not kw.get("add_special_tokens") or st["post_noop"]
                ):
                    backend = getattr(self.get_tokenizer(), "_tokenizer", None)
                    if backend is st["backend"]:
                        ids = split_encode(backend, text, st["pieces"], unsafe=st["tok_mf"])
                        ml = kw.get("max_length") if kw.get("truncation") else None
                        if ids is not None and (ml is None or len(ids) <= ml):
                            st["tok_used"] += 1
                            return self._build_tokens_prompt(ids, prompt)
            st["tok_fallback"] += 1
        return orig(self, prompt, params)

    BR._tokenize_prompt = _tokenize_prompt


# ---------------------------------------------------------------------------------------------------- detokenization
def window_prime(backend, ids, window, mustfail=False):
    """The prompt ids to prime DecodeStream with, or None to keep vLLM's full-prompt priming. The window is the
    shortest suffix of window..2*window ids that decodes with no U+FFFD: it starts and ends on character boundaries.
    A prompt that ends inside a multi-byte character keeps the full priming (vLLM's own first step then emits
    prompt text, and a window would emit different prompt text). mustfail: no context, unguarded."""
    if mustfail:
        return []
    if ids is None or len(ids) <= 2 * window:
        return None
    for w in range(window, 2 * window + 1):
        tail = list(ids[-w:])
        if "\ufffd" not in backend.decode(tail, skip_special_tokens=False):
            return tail
    return None


def _stream_texts(tokenizers_mod, backend, prime, gen, skip):
    s = tokenizers_mod.decoders.DecodeStream(ids=list(prime), skip_special_tokens=skip)
    return [s.step(backend, g) for g in gen]


def _multitoken_char_cut(backend):
    """(prompt ids, continuation ids) cut inside a character that encodes to several tokens, or None."""
    for ch in ("𪚥", "𝔘", "🧪", "😀", "ꙮ", "𓀀", "龘"):
        pre = backend.encode("Answer: ", add_special_tokens=False).ids
        ids = backend.encode("Answer: " + ch + " done", add_special_tokens=False).ids
        if ids[: len(pre)] != pre:
            continue
        ch_ids = backend.encode(ch, add_special_tokens=False).ids
        if len(ch_ids) >= 2 and ids[len(pre): len(pre) + len(ch_ids)] == ch_ids:
            cut = len(pre) + 1
            return ids[:cut], ids[cut:]
    return None


def detok_selftest(tokenizer, window, mustfail=False):
    import tokenizers as tokenizers_mod

    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None:
        raise RuntimeError("QWEN36_FRONT_DETOK_WINDOW self-test REFUSED: the served tokenizer has no tokenizers backend")
    bad, cuts, windowed = [], 0, 0
    for text in selftest_corpus()[:4]:
        ids = backend.encode(text, add_special_tokens=False).ids
        step = max(1, (len(ids) - 64) // 40)
        for cut in list(range(2 * window + 1, len(ids) - 33, step)) + list(range(2 * window + 1, 2 * window + 40)):
            prime = window_prime(backend, ids[:cut], window, mustfail)
            windowed += prime is not None
            for skip in (True, False):
                a = _stream_texts(tokenizers_mod, backend, ids[:cut], ids[cut: cut + 32], skip)
                b = a if prime is None else _stream_texts(tokenizers_mod, backend, prime, ids[cut: cut + 32], skip)
                cuts += 1
                if a != b:
                    bad.append(cut)
    mc = _multitoken_char_cut(backend)
    if mc is None:
        raise RuntimeError("QWEN36_FRONT_DETOK_WINDOW self-test REFUSED: no multi-token character found for the "
                           "wrong-input branch (blind)")
    prompt, gen = mc
    full = _stream_texts(tokenizers_mod, backend, prompt, gen, True)
    none = _stream_texts(tokenizers_mod, backend, [], gen, True)
    p = window_prime(backend, prompt, window, mustfail)
    win = full if p is None else _stream_texts(tokenizers_mod, backend, p, gen, True)
    if full == none:
        raise RuntimeError("QWEN36_FRONT_DETOK_WINDOW self-test REFUSED: priming with no context reproduced the "
                           "multi-token character cut (the comparison is blind)")
    if win != full:
        bad.append("multitoken-char")
    if bad:
        raise RuntimeError(f"QWEN36_FRONT_DETOK_WINDOW self-test REFUSED: window={0 if mustfail else window} step text "
                           f"differs from the full-prompt priming at cuts {bad[:8]} (mustfail={mustfail})")
    if windowed * 2 < cuts // 2:
        raise RuntimeError(f"QWEN36_FRONT_DETOK_WINDOW self-test REFUSED: the window applied at only {windowed} of "
                           f"{cuts // 2} cuts (the lever would be inert)")
    ids = backend.encode(selftest_corpus()[3], add_special_tokens=False).ids
    t0 = time.perf_counter()
    tokenizers_mod.decoders.DecodeStream(ids=ids, skip_special_tokens=True).step(backend, ids[5])
    t1 = time.perf_counter()
    tokenizers_mod.decoders.DecodeStream(ids=ids[-window:], skip_special_tokens=True).step(backend, ids[5])
    t2 = time.perf_counter()
    return {"cuts": cuts, "windowed": windowed, "first_step_full_ms": round((t1 - t0) * 1e3, 2), "first_step_window_ms":
            round((t2 - t1) * 1e3, 2), "ids": len(ids)}


def _install_detok():
    import tokenizers as tokenizers_mod
    from vllm.v1.engine import detokenizer as dt

    FID = dt.FastIncrementalDetokenizer
    orig = FID.__init__

    @functools.wraps(orig)
    def __init__(self, tokenizer, request):
        orig(self, tokenizer, request)
        st = _state
        if st["detok_ok"]:
            prime = window_prime(self.tokenizer, request.prompt_token_ids, WINDOW, st["detok_mf"])
            if prime is not None:
                self.stream = tokenizers_mod.decoders.DecodeStream(ids=prime,
                                                                  skip_special_tokens=self.skip_special_tokens)

    FID.__init__ = __init__


# ------------------------------------------------------------------------------------------------- boot self-tests
def _install_selftest_hook(want_tok, want_detok):
    from vllm.entrypoints.openai.chat_completion import serving as chat_serving

    Chat = chat_serving.OpenAIServingChat
    orig = Chat.__init__

    @functools.wraps(orig)
    def __init__(self, *a, **k):
        orig(self, *a, **k)
        if _state["selftested"]:
            return
        tokenizer = self.renderer.get_tokenizer()
        run_selftests(tokenizer, want_tok, want_detok)

    Chat.__init__ = __init__


def _pieces():
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    return max(1, min(MAX_PIECES, n))


def run_selftests(tokenizer, want_tok, want_detok):
    st = _state
    st["selftested"] = True
    if want_tok:
        st["pieces"] = _pieces()
        if st["pieces"] < 2:
            raise RuntimeError("QWEN36_FRONT_TOKSPLIT REFUSED: one CPU visible, nothing to split onto")
        info = toksplit_selftest(tokenizer, st["pieces"], mustfail=st["tok_mf"])
        st["backend"], st["post_noop"] = info["backend"], info["post_noop"]
        st["tok_ok"] = True
        logger.info(
            "QWEN36_FRONT_TOKSPLIT self-test exact: %d corpus texts, split ids == tokenizer ids, mid-word cuts differ; "
            "on this host %d chars: full %.2f ms, split x%d %.2f ms",
            info["texts"], info["chars"], info["full_ms"], st["pieces"], info["split_ms"],
        )
        logger.info("QWEN36_FRONT_TOKSPLIT engaged: prompts >= %d chars tokenized in %d pieces cut after newlines%s",
                    MIN_CHARS, st["pieces"], " MUSTFAIL: mid-word cuts" if st["tok_mf"] else "")
    if want_detok:
        info = detok_selftest(tokenizer, WINDOW, mustfail=st["detok_mf"])
        st["detok_ok"] = True
        logger.info(
            "QWEN36_FRONT_DETOK_WINDOW self-test exact: %d cut/skip cases (window used at %d cuts) + a multi-token "
            "character identical to the full-prompt priming, no-context priming differs; first step on %d ids: full "
            "%.2f ms, window %.2f ms", info["cuts"], info["windowed"], info["ids"], info["first_step_full_ms"], info["first_step_window_ms"],
        )
        logger.info("QWEN36_FRONT_DETOK_WINDOW engaged: DecodeStream primed with the last %d prompt ids%s", WINDOW,
                    " MUSTFAIL: no context" if st["detok_mf"] else "")


def install():
    want_tok, want_detok = _on(ENV_TOKSPLIT), _on(ENV_DETOK)
    tok_mf, detok_mf = _on(ENV_TOKSPLIT_MF), _on(ENV_DETOK_MF)
    if tok_mf and not want_tok:
        raise RuntimeError(f"{ENV_TOKSPLIT_MF}=1 needs {ENV_TOKSPLIT}=1. Refusing to boot.")
    if detok_mf and not want_detok:
        raise RuntimeError(f"{ENV_DETOK_MF}=1 needs {ENV_DETOK}=1. Refusing to boot.")
    if not (want_tok or want_detok):
        return
    _state["tok_mf"], _state["detok_mf"] = tok_mf, detok_mf
    if want_tok:
        _install_toksplit()
    if want_detok:
        _install_detok()
    _install_selftest_hook(want_tok, want_detok)
    logger.info("[front] pp/host2 levers requested: toksplit=%s detok_window=%s (self-tests run with the chat server)",
                want_tok, want_detok)
