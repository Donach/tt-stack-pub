# SPDX-License-Identifier: Apache-2.0
"""pp/host2: the serving front end's share of TTFT (outside the model).

QWEN36_FRONT_TIMING=1 (diagnostic, host clocks only)
    Monotonic stamps per request in the API-server process and the engine-core process, logged once per request.
    Never changes what is served. CLOCK_MONOTONIC is system-wide on Linux, so these join with the runner's
    QWEN36_PREFILL_HOST_TIMING marks and the client's t0_mono / first_mono (bench/serving-bench.py).

    api  : handler entry (FastAPI already parsed the body) -> render (chat template + tokenize) -> process_inputs ->
           sent to the engine core -> first EngineCoreOutputs received (and the engine's own output timestamp) ->
           first SSE chunk with content yielded.
    core : input decoded + Request built (input thread) -> added to the scheduler (main thread) -> first scheduled.

Installed from vllm_tt_plugin.entrypoints.register (vLLM loads general plugins in the API server and in every engine
process). With every flag unset install() returns before importing anything.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import time

ENV_TIMING = "QWEN36_FRONT_TIMING"

try:
    from vllm_tt_plugin.logger import init_tt_logger

    logger = init_tt_logger(__name__)
except Exception:  # host unit tests
    logger = logging.getLogger(__name__)
_installed = set()
_ctx = contextvars.ContextVar("qwen36_front_stamps", default=None)


def _on(name):
    v = (os.environ.get(name) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{name}={v!r}: only 0 or 1 is defined")
    return v == "1"


def _now():
    return time.monotonic()


# ----------------------------------------------------------------------------------------------- API-server process
_api = {}  # internal request id -> stamps dict
# vLLM runs the route handler in its own task (with_cancellation) and the StreamingResponse iterates the generator --
# which is where generate() -> add_request() runs -- in another, so a ContextVar set in the handler is not seen there.
# Stamps travel by request object id from the handler to the stream wrapper, which sets the ContextVar in the task
# that calls add_request.
_by_req = {}


def _install_api_timing():
    from vllm.entrypoints.openai.chat_completion import serving as chat_serving
    from vllm.v1.engine import async_llm, output_processor

    Chat = chat_serving.OpenAIServingChat

    orig_create = Chat.create_chat_completion

    @functools.wraps(orig_create)
    async def create_chat_completion(self, request, raw_request=None):
        _by_req[id(request)] = {"h": _now()}
        try:
            return await orig_create(self, request, raw_request)
        finally:
            if not getattr(request, "stream", False):
                _by_req.pop(id(request), None)

    Chat.create_chat_completion = create_chat_completion

    orig_render = Chat.render_chat_request

    @functools.wraps(orig_render)
    async def render_chat_request(self, request):
        st = _by_req.get(id(request))
        t0 = _now()
        out = await orig_render(self, request)
        if st is not None:
            st["r0"], st["r1"] = t0, _now()
        return out

    Chat.render_chat_request = render_chat_request

    orig_gen = Chat.chat_completion_stream_generator

    @functools.wraps(orig_gen)
    async def chat_completion_stream_generator(self, request, result_generator, request_id, *a, **k):
        first = None
        st = _by_req.pop(id(request), None)
        if st is not None:
            st["g0"] = _now()
            _ctx.set(st)
        async for chunk in orig_gen(self, request, result_generator, request_id, *a, **k):
            if first is None and isinstance(chunk, str) and '"content":"' in chunk and '"content":""' not in chunk:
                first = _now()
                _api_log_first(request_id, first)
            yield chunk

    Chat.chat_completion_stream_generator = chat_completion_stream_generator

    AsyncLLM = async_llm.AsyncLLM
    orig_add = AsyncLLM.add_request

    @functools.wraps(orig_add)
    async def add_request(self, request_id, prompt, params, *a, **k):
        st = _ctx.get()
        if st is not None:
            st["a0"] = _now()
            st["ext"] = request_id
        return await orig_add(self, request_id, prompt, params, *a, **k)

    AsyncLLM.add_request = add_request

    orig__add = AsyncLLM._add_request

    @functools.wraps(orig__add)
    async def _add_request(self, request, prompt, parent_req, index, queue):
        st = _ctx.get()
        if st is not None:
            st["p1"] = _now()  # process_inputs + id assignment + collector done
        await orig__add(self, request, prompt, parent_req, index, queue)
        if st is not None:
            st["sent"] = _now()
            st["len"] = len(request.prompt_token_ids or [])
            _api[request.request_id] = st
            if st.get("ext"):
                _api[st["ext"]] = st

    AsyncLLM._add_request = _add_request

    OP = output_processor.OutputProcessor
    orig_po = OP.process_outputs

    @functools.wraps(orig_po)
    def process_outputs(self, engine_core_outputs, engine_core_timestamp=None, iteration_stats=None):
        t = _now()
        for o in engine_core_outputs:
            st = _api.get(o.request_id)
            if st is not None and "recv" not in st and o.new_token_ids:
                st["recv"], st["ec_ts"] = t, engine_core_timestamp
        return orig_po(self, engine_core_outputs, engine_core_timestamp, iteration_stats)

    OP.process_outputs = process_outputs


def _api_log_first(request_id, t_first):
    st = _api.pop(request_id, None)
    if st is None:
        for k in [k for k in _api if k.startswith(request_id)]:
            st = _api.pop(k)
    if st is None:
        return
    for k in [k for k, v in _api.items() if v is st]:
        _api.pop(k, None)

    def f(key):
        v = st.get(key)
        return "nan" if v is None else f"{v:.6f}"

    logger.info(
        "QWEN36_FRONT_TIMING api: rid=%s len=%s h=%s r0=%s r1=%s g0=%s a0=%s p1=%s sent=%s ec_ts=%s recv=%s first=%.6f",
        request_id, st.get("len"), f("h"), f("r0"), f("r1"), f("g0"), f("a0"), f("p1"), f("sent"), f("ec_ts"), f("recv"),
        t_first,
    )


# ------------------------------------------------------------------------------------------------ engine-core process
_core = {}


def _install_core_timing():
    from vllm.v1.engine import core as ec

    EC = ec.EngineCore
    orig_pre = EC.preprocess_add_request

    @functools.wraps(orig_pre)
    def preprocess_add_request(self, request):
        t0 = _now()
        out = orig_pre(self, request)
        _core[request.request_id] = {"in0": t0, "in1": _now(), "len": len(request.prompt_token_ids or [])}
        return out

    EC.preprocess_add_request = preprocess_add_request

    orig_addr = EC.add_request

    @functools.wraps(orig_addr)
    def add_request(self, request, request_wave=0):
        st = _core.get(request.request_id)
        if st is not None:
            st["add"] = _now()
        orig_addr(self, request, request_wave)
        if st is not None:
            st["added"] = _now()
        sch = self.scheduler
        if not getattr(sch, "_qwen36_ft_wrapped", False):
            orig_sched = sch.schedule

            def schedule(*a, **k):
                t0 = _now()
                out = orig_sched(*a, **k)
                t1 = _now()
                for nr in getattr(out, "scheduled_new_reqs", None) or []:
                    s = _core.pop(nr.req_id, None)
                    if s is not None:
                        logger.info(
                            "QWEN36_FRONT_TIMING core: rid=%s len=%d in0=%.6f in1=%.6f add=%.6f added=%.6f "
                            "sched0=%.6f sched1=%.6f",
                            nr.req_id, s["len"], s["in0"], s["in1"], s.get("add", float("nan")),
                            s.get("added", float("nan")), t0, t1,
                        )
                return out

            sch.schedule = schedule
            sch._qwen36_ft_wrapped = True

    EC.add_request = add_request


def _front_levers():
    try:
        from vllm_tt_plugin import front_levers
    except ImportError:  # host unit tests load this file by path
        import importlib.util
        import sys

        name = "pp_front_levers"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), "front_levers.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        front_levers = sys.modules[name]
    return front_levers


def install():
    """Called once per process from the plugin's general-plugin entry point."""
    if "levers" not in _installed:
        _installed.add("levers")
        _front_levers().install()  # QWEN36_FRONT_TOKSPLIT / QWEN36_FRONT_DETOK_WINDOW; returns at once when unset
    if not _on(ENV_TIMING):
        return
    if "timing" in _installed:
        return
    _installed.add("timing")
    # Both sides are patched at class level in every process: the engine core may be forked from the API server
    # after plugins loaded (then it inherits these patches and never re-runs install()), and each side's hooks are
    # inert in the other process.
    _install_api_timing()
    _install_core_timing()
    logger.info("QWEN36_FRONT_TIMING engaged: api-server + engine-core stamps (host clocks only, nothing served changes)")
