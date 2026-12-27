"""Share only the FA2 device plan arena across a target builder's FULL graphs."""

import hashlib
import os
import sys
from pathlib import Path

FLAG = "RTXOPT_FI_SHARED_INT_WORKSPACE"
WORKSPACE_BYTES = 8 * 1024 * 1024
FA2_OVERLAY_SHA = "bcddeeb22deaa9fc0be7d2b237cd139bd8cf4300f34fb54c52d19345e9497997"
FLASHINFER_DECODE_SHA = "df105a90074609961925686572b7b7e4930bf7e065003829f788452607932d6c"
SL_FA2_OVERLAY_SHA = "6fcce47c05e39b87d74b8e2da2197fc2a90ee0b6ac942fe33c6e025f2c63fdb4"
SL_RUNNER_SHA = "d4539354900fac01aa3721b42290a2e253790959138b732aec70dc89c0afd346"
SL_CUDAGRAPH_SHA = "ef2aae2eb3ec5ea97d4732f65c886b7a4688247721aacf23e536485e0ffc05ab"
SL_RING_HOOK_SHA = "ba4299bb3d17b5ef9cd8f643eb22888a71dec7a75384794304b4105e5d684ba8"


def _require(condition, reason):
    if not condition:
        raise RuntimeError(f"{FLAG}=1: {reason}")


def _validate_source(module, digest):
    source = Path(module.__file__)
    _require(hashlib.sha256(source.read_bytes()).hexdigest() == digest,
             f"unrecognized pinned source {source}")


def _validate_sources(runner, backend, decode):
    sl = os.environ.get("RTXOPT_SEQLEN_BOUNDS") == "1"
    _validate_source(backend, SL_FA2_OVERLAY_SHA if sl else FA2_OVERLAY_SHA)
    _validate_source(decode, FLASHINFER_DECODE_SHA)
    if sl:
        from vllm.v1.worker.gpu import cudagraph_utils

        _validate_source(runner, SL_RUNNER_SHA)
        _validate_source(cudagraph_utils, SL_CUDAGRAPH_SHA)
        if os.environ.get("RTXOPT_FI_PLAN_RING", "").strip() not in ("", "0"):
            hook = sys.modules.get("rtxopt_fi_plan_ring")
            _require(hook is not None and getattr(backend._PinnedPlanWorkspaces, "_rtxopt_ring", False),
                     "expected the pinned SL plan ring hook")
            _validate_source(hook, SL_RING_HOOK_SHA)
    return sl


def _validate_config(runner, backend, sl=False):
    _require(os.environ.get("RTXOPT_FI_FA2_SPEC") == "1", "requires RTXOPT_FI_FA2_SPEC=1")
    incompatible = ("RTXOPT_ATTN_SPLITKV", "RTXOPT_VERIFY_ATTN", "RTXOPT_DYNK_CG_FIX", "RTXOPT_PAD_DYN_SD")
    if not sl:
        incompatible += ("RTXOPT_SEQLEN_BOUNDS", "RTXOPT_FI_PLAN_RING")
    for flag in incompatible:
        _require(os.environ.get(flag, "").strip().lower() in ("", "0", "off"),
                 f"incompatible with {flag}")
    _require(runner.model_config.hf_config.model_type == "muse_glimmer"
             and backend.current_platform.is_device_capability(86), "requires Muse on SM86")
    _require(runner.cudagraph_manager.cudagraph_mode.name in ("FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"),
             "requires resolved FULL graphs for decode and separate mixed playback")
    parallel = runner.parallel_config
    _require(parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
             and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
             and not parallel.use_ubatching and runner.ubatch_runner is None
             and runner.pcp_manager is None and runner.batch_sharder is None,
             "requires the single-stream MRV2 lane without ubatching, sharding, or context parallelism")
    spec = runner.speculative_config
    _require(spec is not None and spec.method == "dflash" and spec.num_speculative_tokens > 0
             and spec.num_speculative_tokens_per_batch_size is None
             and not spec.enable_adaptive_verification and runner.adaptive_verification is None,
             "requires fixed-width DFlash verification")
    _require(not runner.cache_config.kv_sharing_fast_prefill, "incompatible with fast KV-sharing prefill")


def _enable_builder(builder, backend):
    _require(builder.enable_cuda_graph and builder.use_fa2_native_decode
             and not builder.use_dcp and not builder.use_trtllm_decode_attention
             and not builder.nvfp4_trtllm and builder.cache_dtype in ("fp8", "fp8_e4m3"),
             "target builder must use FP8 native FA2 FULL decode")
    wrappers = builder._decode_wrappers_cudagraph
    _require(not wrappers, "target FULL wrappers already exist")
    original = builder._get_decode_wrapper
    shared = None

    def get_decode_wrapper(batch_size, use_cudagraph=False, q_len_per_req=1):
        nonlocal shared
        if not use_cudagraph:
            return original(batch_size, use_cudagraph, q_len_per_req)

        existing = (batch_size, q_len_per_req) in wrappers
        wrapper = original(batch_size, use_cudagraph, q_len_per_req)
        if existing:
            _require(wrapper._int_workspace_buffer is shared, "captured FA2 workspace changed")
            return wrapper

        workspace = wrapper._int_workspace_buffer
        host_workspace = wrapper._pin_memory_int_workspace_buffer
        _require(type(wrapper) is backend.BatchDecodeWithPagedKVCacheWrapper
                 and wrapper.is_cuda_graph_enabled and wrapper.use_tensor_cores
                 and wrapper._backend == "fa2", "unexpected FULL decode wrapper")
        _require(workspace.device == builder.device and workspace.device.type == "cuda"
                 and workspace.dtype == backend.torch.uint8 and workspace.shape == (WORKSPACE_BYTES,)
                 and workspace.is_contiguous() and host_workspace.device.type == "cpu"
                 and host_workspace.is_pinned() and host_workspace.shape == workspace.shape
                 and host_workspace.dtype == workspace.dtype,
                 "unexpected FA2 device or pinned host workspace layout")
        # Both planners rewrite this arena on the stream that will replay the
        # selected graph. The pinned staging arena (including each SL ring)
        # and graph buffers keep their wrapper-specific ownership.
        if shared is None:
            shared = workspace
        else:
            wrapper._int_workspace_buffer = shared
        return wrapper

    builder._get_decode_wrapper = get_decode_wrapper


def _enable_target_builders(runner, backend, sl=False):
    _validate_config(runner, backend, sl)
    draft_layers = runner.speculator.draft_attn_layer_names
    builders = set()
    for groups in runner.attn_groups:
        for group in groups:
            layers = set(group.layer_names)
            if not layers - draft_layers:
                continue
            _require(not layers & draft_layers, "target and draft layers share an attention builder")
            _require(len(group.metadata_builders) == 1, "expected one metadata builder per target group")
            builder = group.metadata_builders[0]
            _require(type(builder) is backend.FlashInferMetadataBuilder,
                     "target uses a backend other than pinned FlashInfer")
            if sl:
                _require(builder not in builders, "SL requires a separate builder for each target group")
            if builder not in builders:
                _enable_builder(builder, backend)
                builders.add(builder)
    _require(bool(builders), "no target FlashInfer metadata builders")
    return len(builders)


def patch_model_runner(mod):
    if os.environ.get(FLAG, "").strip() != "1":
        return
    from flashinfer import decode
    from vllm.v1.attention.backends import flashinfer as backend

    sl = _validate_sources(mod, backend, decode)
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_fi_shared_int_workspace", False):
        return
    original = cls.initialize_kv_cache

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False, kv_cache_allocation_context=None):
        out = original(self, kv_cache_config, is_profiling, kv_cache_allocation_context)
        count = _enable_target_builders(self, backend, sl)
        if not is_profiling:
            print(f"{FLAG} engaged (pid {os.getpid()}) target_builders={count} bytes_per_builder={WORKSPACE_BYTES}",
                  file=sys.stderr, flush=True)
        return out

    cls.initialize_kv_cache = initialize_kv_cache
    cls._rtxopt_fi_shared_int_workspace = True


def reject_v1_runner(mod):
    if os.environ.get(FLAG, "").strip() != "1":
        return

    def init(self, *args, **kwargs):
        raise RuntimeError(f"{FLAG}=1 requires MRV2")

    mod.GPUModelRunner.__init__ = init
