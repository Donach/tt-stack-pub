# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from __future__ import annotations

import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import regex as re
import torch
import ttnn
from vllm.config import VllmConfig
from vllm.tasks import GenerationTask, PoolingTask, SupportedTask
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)
from vllm.v1.sample.logits_processor import LogitsProcessors, build_logitsprocs
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

from vllm_tt_plugin.async_decode import (
    AsyncTTModelRunnerOutput,
    CompletedDecodeStep,
    DeferredDecodeOutput,
    SubmittedStepContext,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.config import (
    get_tt_data_parallel_size,
    get_tt_max_batch_size,
    get_tt_output_tokens_per_step,
    get_tt_per_lane_max_num_seqs,
    is_tt_block_output_model,
)
from vllm_tt_plugin.input_batch import (
    SEED_NONE_SENTINEL,
    CachedRequestState,
    InputBatch,
    TTLaneInputBatch,
    apply_cached_req_state_update,
    build_cached_request_state,
    clone_torch_generator,
)
from vllm_tt_plugin.lane_scheduler import get_tt_step_plan
from vllm_tt_plugin.loader import TTModelLoader
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.logprobs import build_device_logprobs
from vllm_tt_plugin.model_input import (
    TTModelInput,
    TTSamplingParams,
    slice_tt_sampling_params,
)
from vllm_tt_plugin.platform import (
    TTPlatform,
    default_spec_rule,
    request_spec_rule,
)
from vllm_tt_plugin.scheduler import get_tt_forced_reset_discard_counts
from vllm_tt_plugin import kv_host_tier as _kvht
from vllm_tt_plugin import pd_export as _pdx
from vllm_tt_plugin import host_sample_why as _hsw_mod
from vllm_tt_plugin.structured_output import (
    has_structured_outputs,
    reorder_grammar_bitmask_for_tt_batch,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

import numpy as np

logger = init_tt_logger(__name__)


def _install_fabric_payload() -> None:
    """QWEN36_FABRIC_PAYLOAD=<bytes> (QB2 #57914 configure_fabric; plugin #116): worker.set_fabric() calls
    ttnn.set_fabric_config(config, reliability_mode) with the default router config (4352 B max payload on
    Blackhole = 2 bf16 tiles). Wrap it so every non-DISABLED config also carries
    FabricRouterConfig.max_packet_payload_size_bytes (8192 = 4 bf16 tiles, the CCL "ideal" for 2 KB pages;
    fabric validates the value, BH max 15232). Installed at import: worker.py imports this module before
    init_device reaches set_fabric(), and it calls ttnn.set_fabric_config through the module attribute."""
    payload = int(os.environ.get("QWEN36_FABRIC_PAYLOAD", "0") or 0)
    if payload <= 0 or getattr(ttnn.set_fabric_config, "_qwen_payload", None):
        return
    real = ttnn.set_fabric_config

    def set_fabric_config(config, *args, **kwargs):
        if config != ttnn.FabricConfig.DISABLED and "router_config" not in kwargs:
            router = ttnn.FabricRouterConfig()
            router.max_packet_payload_size_bytes = payload
            kwargs["router_config"] = router
            from loguru import logger as _loguru

            _loguru.info(f"QWEN36_FABRIC_PAYLOAD engaged: {config} max_packet_payload_size_bytes={payload}")
        return real(config, *args, **kwargs)

    set_fabric_config._qwen_payload = payload
    ttnn.set_fabric_config = set_fabric_config


_install_fabric_payload()


def _install_eth_dispatch() -> None:
    """QWEN36_ETH_DISPATCH=1 (lever ethdisp, needs tt-metal patch 0064 = #57142 port in the store overlay): open the
    mesh with DispatchCoreConfig(DispatchCoreType.ETH) so prefetch/dispatch/dispatch_s run on idle Ethernet cores and
    every op sees a 12x10 grid instead of 11x10. The pinned plugin's worker.get_dispatch_core_config only knows an
    axis, so wrap ttnn.open_mesh_device (worker.open_mesh_device calls it through the module attribute, after this
    module is imported) and replace dispatch_core_config. Fails closed: if the opened grid is not 12 columns wide the
    boot raises (an unpatched libtt_metal.so throws inside open already). Unset/0: nothing is wrapped."""
    v = os.environ.get("QWEN36_ETH_DISPATCH", "0")
    if v not in ("0", "1"):
        raise ValueError(f"QWEN36_ETH_DISPATCH={v!r}: expected 0 or 1")
    if v != "1" or getattr(ttnn.open_mesh_device, "_qwen_eth_dispatch", False):
        return
    real = ttnn.open_mesh_device

    def open_mesh_device(*args, **kwargs):
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
        mesh = real(*args, **kwargs)
        g = mesh.compute_with_storage_grid_size()
        from loguru import logger as _loguru

        if g.x != 12:
            raise RuntimeError(
                f"QWEN36_ETH_DISPATCH=1 but the opened grid is {g.x}x{g.y}, expected 12 columns "
                "(is the patch 0064 store overlay mounted?)"
            )
        _loguru.info(f"QWEN36_ETH_DISPATCH engaged: DispatchCoreType.ETH grid={g.x}x{g.y}")
        return mesh

    open_mesh_device._qwen_eth_dispatch = True
    ttnn.open_mesh_device = open_mesh_device


_install_eth_dispatch()

# Matches the upstream attention-layer naming convention used by registered
# vLLM models (e.g. "model.language_model.layers.5.self_attn") as well as
# bare "layers.5" forms used in TT spec hooks. The first capture group is
# the integer layer index.
_LAYER_NAME_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


# QWEN36_PREFILL_HOST_TIMING=1 (diagnostic only): runner-side monotonic marks per prefill step. Read once.
_PREFILL_HOST_TIMING = os.environ.get("QWEN36_PREFILL_HOST_TIMING", "0") == "1"


def _is_staged(x):
    """QWEN36_PREFIX_CKPT_DEFER: a checkpoint still staged on the device (tt/prefix_snap.StagedRef)."""
    return type(x).__name__ == "StagedRef"



# --- QWEN36_STALL_DUMP begin (cold-pp 2026-10-31: the s12phv-cold agent-sessions stall left no stack) ---
# QWEN36_STALL_DUMP_S=N (N > 0): while one execute_model / sample_tokens call is running, faulthandler dumps every
# thread's Python stack to the real stderr every N s. Disarmed when the call returns, so an idle engine never dumps.
# Diagnostic only: no device work, no effect on outputs. Off by default.
def _stall_dump_s() -> float:
    try:
        return max(0.0, float(os.environ.get("QWEN36_STALL_DUMP_S", "0") or 0))
    except ValueError:
        return 0.0


_STALL_DUMP_S = _stall_dump_s()
if _STALL_DUMP_S > 0:
    logger.info(f"QWEN36_STALL_DUMP engaged: all-thread Python stacks to stderr every {_STALL_DUMP_S:g} s while one "
                "execute_model/sample_tokens call runs (diagnostic, no device work)")


def _stall_arm() -> None:
    if _STALL_DUMP_S > 0:
        import faulthandler
        import sys

        faulthandler.dump_traceback_later(_STALL_DUMP_S, repeat=True, file=sys.__stderr__)


def _stall_disarm() -> None:
    if _STALL_DUMP_S > 0:
        import faulthandler

        faulthandler.cancel_dump_traceback_later()
# --- QWEN36_STALL_DUMP end ---


def _pd_export_mode(visual_env: bool, has_tier: bool, pd_enabled: bool) -> str:
    """Which P/D exporter the runner builds. "b1": the B1 visual initializer (no host tier). "batched": the
    host-tier exporter, with QWEN36_PD_VISUAL_EXPORT=1 adding visual N-1 export for media rows. "plain": the
    host-tier exporter for text. "off": no export."""
    if visual_env and not has_tier:
        return "b1"
    if visual_env:
        if not pd_enabled:
            raise ValueError("QWEN36_PD_VISUAL_EXPORT on a host-tier arm needs QWEN36_PD_EXPORT=1")
        return "batched"
    return "plain" if pd_enabled else "off"


@dataclass(frozen=True)
class TTSpecSamplingParams(TTSamplingParams):
    """QWEN36_MTP_SPEC_SAMPLE: TTSamplingParams plus the per-row speculative-sampling rule
    (1 = the exact rule, 0 = sample-then-compare), in the same row order as the other fields.

    The upstream decode submit (vllm_tt_plugin/async_decode.py submit_decode) turns the
    sampling params into lists with dataclasses.fields() and rebuilds them with
    type(sampling_params)(**...), so this extra field reaches the model's decode_forward
    kwargs["sampling_params"] unchanged. Only decode builds with the flag on carry it."""

    spec_rule: torch.Tensor | list[int] | None = None


def fold_seed31(seed: int) -> int:
    """Fold any integer seed into a 31-bit seed (the int32 the device path carries).

    QWEN36_DEVICE_SAMPLE: the persistent batch keeps the seed in an int32 tensor
    (SEED_NONE_SENTINEL = -1 for "no seed"), so a seed that does not fit an int32 raises
    "value cannot be converted to type int32 without overflow" on the write.  The s-sample3 code
    drew a 63-bit seed, the write raised, and the error was SWALLOWED, so the seed stayed the
    sentinel and every unseeded row shared seed 0 (two identical prompts, the same noise, the same
    tokens).

    Deterministic: the same 64-bit seed always folds to the same 31-bit value (splitmix64's
    finalizer, then the low 31 bits), so a seeded request is reproducible across boots.
    """
    x = int(seed) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    return int(x & 0x7FFFFFFF)


def _parse_layer_index(layer_name: str) -> int:
    """Extract the integer layer index from a layer name.

    Used to map ``KVCacheGroupSpec.layer_names`` back to model-side layer
    indices when distributing per-group KV cache shapes across the
    layer-indexed allocator. The hook author is expected to follow the
    ``...layers.<idx>...`` convention.
    """
    match = _LAYER_NAME_RE.search(layer_name)
    if match is None:
        raise ValueError(
            f"Could not parse a layer index from layer name '{layer_name}'. "
            "TT spec hooks must use the '...layers.<idx>...' naming convention."
        )
    return int(match.group(1))


@dataclass(frozen=True)
class _SyncForward:
    """Materialized front-packed forward result awaiting sampling.

    Carries everything ``_get_output_tokens`` needs so the sampling tail can
    run in a later ``sample_tokens`` call rather than inside ``execute_model``.
    """

    tt_out: Any
    tt_log_probs: Any
    sampling_params: TTSamplingParams
    model_input: TTModelInput
    batch_size_per_dp: list[int]
    perform_device_sampling: bool
    is_decode: bool


def _coerce_output_block(
    sampled_token_ids: torch.Tensor, num_reqs: int, width: int
) -> torch.Tensor:
    """Validate one step's sampled tokens against the output-width contract.

    Returns the tensor shaped ``[num_reqs, width]`` (reshaping the empty
    tensor) or raises when the model output violates the contract.
    """
    assert sampled_token_ids.shape[0] == num_reqs, (
        f"Number of request outputs {sampled_token_ids.shape[0]} != "
        f"number of requests in input batch {num_reqs}"
    )
    if num_reqs == 0 and sampled_token_ids.numel() == 0:
        sampled_token_ids = sampled_token_ids.reshape(0, width)
    if sampled_token_ids.dim() != 2 or sampled_token_ids.shape[1] != width:
        raise ValueError(
            "Model output width violates output_tokens_per_step: "
            f"got shape {tuple(sampled_token_ids.shape)}, expected "
            f"[num_requests, {width}]"
        )
    return sampled_token_ids


class TTModelRunner:
    def __init__(
        self,
        vllm_config: VllmConfig,
        mesh_device: ttnn.MeshDevice,
        trace_mode: str,
        enable_model_warmup: bool,
        num_devices: int,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self.device_config = vllm_config.device_config
        self._output_tokens_per_step = get_tt_output_tokens_per_step(vllm_config)
        self._is_block_output_model = is_tt_block_output_model(vllm_config)
        self._persistent_capture_released = False

        if self.model_config.is_encoder_decoder:
            raise ValueError("Encoder-decoder models aren't yet supported for TT")

        # Detect if the model has "mrope" rope_scaling type.
        # mrope requires keeping "rope_deltas" between prefill/decode phases.
        self.request_specific_rope = bool(self.model_config.uses_mrope)
        if self.request_specific_rope:
            self.previous_req_ids: set[str] = set()

        self.mesh_device = mesh_device
        self.trace_mode = trace_mode
        self.enable_model_warmup = enable_model_warmup
        # Runtime-discovered physical device count, supplied by the worker.
        self.num_devices = num_devices
        # Whether to sample on device
        self.sample_on_device_mode = getattr(TTPlatform, "sample_on_device_mode", None)
        assert self.sample_on_device_mode in (None, "all", "decode_only")
        # Whether the model supports top-K logprobs on device.
        # Detected from model_type (available to all DP ranks without
        # requiring the model to be loaded). Models like gpt-oss-120b
        # set use_topk_logprobs=True and return top-32 logprobs from device.
        # TODO: Update this check as more models add top-K logprobs support.
        # https://github.com/tenstorrent/tt-metal/issues/40810
        self.supports_topk_logprobs = (
            self.model_config.hf_config.model_type == "gpt_oss"
        )

        logger.info(
            "TTModelRunner: trace_mode=%s, "
            "sample_on_device_mode=%s, enable_model_warmup=%s",
            self.trace_mode,
            self.sample_on_device_mode,
            self.enable_model_warmup,
        )

        # mm_hash -> encoder_output
        self.encoder_cache: dict[str, torch.Tensor] = {}

        # Cached request states. Request states are tracked in the runner so
        # they don't need to be re-sent every scheduling step. For requests
        # that have been scheduled before, only the diff is received from
        # the scheduler output.
        self.requests: dict[str, CachedRequestState] = {}

        # Cache the arange needed for unpacking structured output bitmask
        self.structured_output_arange = torch.arange(0, 32)
        self.vocab_size = self.model_config.get_vocab_size()
        self.bitmask_size = cdiv(self.vocab_size, 32)

        # For on-device decode sampling, we must signal if the padded decode
        # batch layout changed since the *previous decode step*. Layout can
        # change during prefill steps (e.g. new requests added), so we keep a
        # sticky flag and clear it only after a decode input consumes it.
        self._decode_layout_changed_since_last_decode: bool = True

        # Forward/sampling split: ``execute_model`` runs the device forward,
        # enqueues a deferred sampler here, and returns ``None``; the engine
        # then calls ``sample_tokens`` which pops and runs it. FIFO matches the
        # batch-queue's oldest-first finalization order, so a single queue stays
        # correct even with one forward in flight.
        self._pending_samples: deque[Any] = deque()

        # The platform has already disabled upstream async scheduling when the
        # registered model lacks async-decode capability. Contract negotiation
        # selects reload semantics, not async eligibility.
        self.async_decode_scheduling = self.scheduler_config.async_scheduling
        self._steady_decode_lock = threading.Lock()
        self._pending_async_steps: deque[DeferredDecodeOutput] = deque()
        self._pending_async_overlap_ok: deque[bool] = deque()
        self._completed_decode_steps: deque[CompletedDecodeStep] = deque()
        self.async_decode = TTAsyncDecodeController(self)
        self.tt_data_parallel_size = get_tt_data_parallel_size(vllm_config)
        self.tt_max_batch_size = get_tt_max_batch_size(vllm_config)
        self.tt_per_lane_max_num_seqs = get_tt_per_lane_max_num_seqs(vllm_config)

        # req_id -> device slot holding its per-slot state (GDN recurrent/conv, seed
        # RNG, decode trace buffers). Needed because evict/re-add and condense move a
        # request's ROW, not its state.
        self._req_state_slot: dict[str, int] = {}
        self._pending_state_slot_settle: dict[str, int] | None = None

        # Every standard-DP rank owns its own mesh and therefore its own host
        # sampler state. Single-process modes also instantiate exactly one.
        self.host_sampler = Sampler()

        # Host-side logits processors (min_p, logit_bias, min_tokens, plus any
        # custom logits processors). Used by the host sampler when device
        # sampling isn't supported for a given batch.
        self._host_logitsprocs: LogitsProcessors = build_logitsprocs(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            is_pin_memory=False,
            is_pooling_model=False,
            custom_logitsprocs=(self.model_config.logits_processors or ()),
        )

        # QWEN36_MTP_BATCH (docs/MTP-BATCH.md): the model returns 1..K+1 tokens per request on a
        # speculative decode step. Only the synchronous, non-lane, single-token-contract path takes
        # them; anything else refuses to start.
        self._mtp_batch = os.environ.get("QWEN36_MTP_BATCH", "0") == "1"
        # QWEN36_MTP_ASYNC (vllm_tt_plugin/mtp_async.py, docs/MTP-BATCH.md section 12): the engine runs
        # async scheduling, but every decode step still goes through the synchronous submit path (the
        # model's speculative step owns its own device overlap, QWEN36_MTP_OVERLAP). What changes here
        # is only that the scheduler output is one step stale: the prefill test allows each row's
        # unreported extras (``_mtp_lag``).
        self._mtp_async = False
        self._mtp_lag = None
        if self._mtp_batch:
            from vllm_tt_plugin import mtp_async
            from vllm_tt_plugin.platform import install_mtp_batch_scheduler_patch

            self._mtp_async = mtp_async.enabled()
            if self.async_decode_scheduling and not self._mtp_async:
                raise RuntimeError(
                    "QWEN36_MTP_BATCH=1 needs async scheduling off (QWEN36_DEVICE_RESIDENT=0), or QWEN36_MTP_ASYNC=1"
                )
            if self._mtp_async and not self.async_decode_scheduling:
                raise RuntimeError("QWEN36_MTP_ASYNC=1 set but async scheduling is off")
            if self._output_tokens_per_step != 1 or self._is_block_output_model:
                raise RuntimeError("QWEN36_MTP_BATCH=1 is for single-token-contract models")
            if self.tt_data_parallel_size != 1:
                raise RuntimeError("QWEN36_MTP_BATCH=1 supports one TT lane / DP rank")
            install_mtp_batch_scheduler_patch()
            from vllm_tt_plugin.platform import gdn_id_pool_size, install_gdn_id_pool_capacity_report

            if gdn_id_pool_size() is not None:
                install_gdn_id_pool_capacity_report()  # before the engine's KV planner logs the capacity
            logger.info(
                "QWEN36_MTP_BATCH runner engaged: sync decode takes variable-length speculative "
                "outputs (%s, one lane)",
                "async scheduling on, decode through the sync submit path" if self._mtp_async
                else "async scheduling off",
            )
            if self._mtp_async:
                self._mtp_lag = mtp_async.LagBook()
                logger.info(
                    "QWEN36_MTP_ASYNC runner engaged: scheduler output one step stale, prefill test allows "
                    "each row's unreported extras (<= K), decode never takes the resident async submit"
                )
        # TTX_ARM_SWITCH=1 (ttx switch-group boots only; docs/DEV-LOOP.md "Served arm switch"): expose the in-place
        # arm switch (vllm_tt_plugin/arm_switch.py, mounted from patches/prod-local-armswitch by ttx). Unset: nothing.
        if os.environ.get("TTX_ARM_SWITCH") == "1":
            from vllm_tt_plugin import arm_switch as _arm_switch

            _arm_switch.install(self)

    def shutdown(self) -> None:
        """Deterministically release optional model-lifetime captures.

        Called from ``TTWorker.shutdown`` while the mesh is still open. This
        is intentionally not wired to ``__del__``: the runner sits in
        reference cycles, so a destructor can fire during interpreter
        teardown after the devices closed, where a device-side release is
        worse than leaking the capture to process exit.
        """
        if getattr(self, "_persistent_capture_released", False):
            return
        if getattr(self, "_kv_tier", None) is not None:
            try:
                _kvht.save_disk_snapshot(self._kv_tier)
            except Exception:
                logger.exception("QWEN36_KV_HOST_TIER disk snapshot save failed on shutdown")
        release = getattr(
            getattr(self, "model", None), "release_persistent_capture", None
        )
        if callable(release):
            try:
                release()
            except Exception:
                logger.exception("Failed to release persistent model capture")
        self._persistent_capture_released = True

    @property
    def lane_batch(self) -> TTLaneInputBatch:
        """The persistent batch as its lane-DP type.

        Valid only in lane mode, where ``initialize_kv_cache`` builds a
        ``TTLaneInputBatch``. The lane step orchestration (``_execute_lane_step``)
        reads this instead of re-casting ``input_batch`` at every use site.
        """
        return cast(TTLaneInputBatch, self.input_batch)

    @property
    def _is_lane_mode(self) -> bool:
        """Single-process multi-lane (lane-DP) mode: one engine drives
        ``tt_data_parallel_size`` in-process DP replicas. In this mode the
        persistent batch is a ``TTLaneInputBatch`` that owns the lane layout
        (stable per-lane device slots, merged sampling) and the runner only
        orchestrates; single-process execution and standard multi-process DP
        ranks keep the plain ``InputBatch``, one per engine.

        Derived (rather than cached in ``__init__``) so it depends only on
        already-set runner state -- this mirrors ``uses_tt_lane_coordinator``:
        vLLM sees a single engine (``data_parallel_size == 1``) while the TT
        backend runs more than one lane.
        """
        return (
            self.parallel_config.data_parallel_size == 1
            and self.tt_data_parallel_size > 1
        )

    def load_model(self) -> None:
        loader = TTModelLoader(self.load_config)
        self.model = loader.load_model(
            vllm_config=self.vllm_config, model_config=self.model_config
        )

    def _uses_async_scheduler(self) -> bool:
        """Whether upstream publishes outputs through placeholder accounting.

        Synchronously produced outputs such as final prefills still require
        lifecycle-deferred host state when the engine uses ``AsyncScheduler``.
        """
        return bool(
            getattr(getattr(self, "scheduler_config", None), "async_scheduling", False)
        )

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        # TT backend currently supports text generation only.
        # (No transcription support yet.)
        return ["generate"]

    def get_supported_pooling_tasks(self) -> list[PoolingTask]:
        # TT backend does not support pooling/embedding tasks yet.
        return []

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.get_supported_pooling_tasks())

        return tuple(tasks)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on ``kv_cache_config``.

        Args:
            kv_cache_config: Configuration for the KV cache. May contain one
                group (uniform attention) or multiple groups (hybrid models
                like Gemma3/4 / GPT-OSS that mix sliding-window and full
                attention layers).
        """
        kv_cache_groups = kv_cache_config.kv_cache_groups
        self._validate_kv_cache_groups(kv_cache_groups)

        # Stash on the runner for downstream phases that need to walk the
        # group structure during input prep / forward.
        self.kv_cache_config = kv_cache_config

        # Upstream's hybrid kv cache manager equalises *page size*
        # (block_size × num_kv_heads × head_size × dtype_bytes) across
        # groups, not block_size itself: when groups have different
        # ``num_kv_heads × head_size`` (e.g. Gemma4's full layers use
        # head_dim=512 vs sliding head_dim=256), upstream's
        # ``unify_kv_cache_spec_page_size`` adjusts ``block_size`` per
        # spec instead. Use each group's own ``block_size`` here; the
        # input batch / MultiGroupBlockTable already takes a per-group
        # list. ``self.cache_config.block_size`` (the user-specified
        # value) is still used elsewhere for per-request bounds — that's
        # the smaller of the unified sizes, which conservatively
        # overestimates for the larger-block groups (extra block-table
        # rows allocated, never indexed).
        per_group_block_sizes = [g.kv_cache_spec.block_size for g in kv_cache_groups]

        max_num_reqs = self.tt_max_batch_size
        max_model_len = self.model_config.max_model_len
        max_num_batched_tokens = self.scheduler_config.max_num_batched_tokens
        if self._is_lane_mode:
            # Lane-chunked persistent batch: rows are partitioned into
            # ``tt_data_parallel_size`` lanes of ``tt_per_lane_max_num_seqs``
            # slots, so a request's persistent row is its stable device slot.
            # ``num_lanes * per_lane == tt_max_batch_size`` (the global
            # max_num_seqs in lane mode), so the slot count matches the device
            # batch the merged step executes.
            self.input_batch: InputBatch = TTLaneInputBatch(
                num_lanes=self.tt_data_parallel_size,
                per_lane=self.tt_per_lane_max_num_seqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=max_num_batched_tokens,
                vocab_size=self.vocab_size,
                block_sizes=per_group_block_sizes,
                kernel_block_sizes=per_group_block_sizes,
                logitsprocs=self._host_logitsprocs,
                disable_logprobs=self._is_block_output_model,
                output_tokens_per_step=self._output_tokens_per_step,
            )
        else:
            self.input_batch = InputBatch(
                max_num_reqs=max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=max_num_batched_tokens,
                vocab_size=self.vocab_size,
                block_sizes=per_group_block_sizes,
                kernel_block_sizes=per_group_block_sizes,
                logitsprocs=self._host_logitsprocs,
                disable_logprobs=self._is_block_output_model,
                output_tokens_per_step=self._output_tokens_per_step,
            )

        # QWEN36_DEVICE_SAMPLE: the per-request seed for the requests that have none (the
        # device sampler's noise is keyed by (the request's seed, the row's position); with
        # seed 0 for every unseeded request two identical prompts produce identical tokens).
        self._ds_req_seed: dict[str, int] = {}

        # QWEN36_MTP_SPEC_SAMPLE: the per-request speculative-sampling rule (1 = exact, 0 =
        # sample-then-compare): vllm_xargs['tt_spec_rule'] when the request names one (checked at
        # admission by TTPlatform.validate_request), else the arm's default. Filled only while
        # the model serves the rule (_tt_spec_sample_serve); with the flag off nothing is kept.
        self._ss_req_rule: dict[str, int] = {}

        # QWEN36_HOST_SAMPLE_WHY: one log line per request that sends a decode step to host sampling
        # (which check refused device sampling, and the request's client-visible params). None = off.
        self._hsw = _hsw_mod.HostSampleWhy(logger.info) if _hsw_mod.enabled() else None

        # The block tables in the persistent input batch have
        # max_num_blocks_per_req = cdiv(max_model_len, block_size) but this
        # does not take into account num blocks in KV cache. Actual max is
        # min of these two. Used to slice block tables during input prep.
        self.max_num_blocks_per_req = min(
            cdiv(max_model_len, self.cache_config.block_size),
            kv_cache_config.num_blocks,
        )

        # Cache layer→group index mapping for hybrid models so submit_*
        # can expand ``block_tables_per_group`` into ``block_tables_per_layer``
        # without re-deriving vLLM's group construction order. Recurrent groups
        # stay scheduler-visible but are not attention layers. Non-hybrid
        # configurations (single group) skip the expansion entirely. The
        # check is on ``len(kv_cache_groups)`` rather than the model class so
        # it works on every DP rank, including standard-DP subprocesses whose
        # local parallel config is collapsed to DP=1 by upstream before the TT
        # worker loads the model.
        self._layer_to_group_idx: list[int] | None = None
        self._mamba_group_indices: list[int] = []
        if len(kv_cache_groups) > 1:
            attention_names = sorted(
                (
                    layer_name
                    for group in kv_cache_groups
                    if isinstance(group.kv_cache_spec, AttentionSpec)
                    for layer_name in group.layer_names
                ),
                key=_parse_layer_index,
            )
            ordinal = {name: i for i, name in enumerate(attention_names)}
            mapping: list[int | None] = [None] * len(attention_names)
            for g_idx, group in enumerate(kv_cache_groups):
                if isinstance(group.kv_cache_spec, MambaSpec):
                    self._mamba_group_indices.append(g_idx)
                    continue
                for layer_name in group.layer_names:
                    idx = ordinal[layer_name]
                    mapping[idx] = g_idx
            missing = [i for i, g in enumerate(mapping) if g is None]
            if missing:
                raise ValueError(
                    f"No KVCacheGroupSpec covers attention ordinals {missing} "
                    f"on hybrid model; every attention layer must appear "
                    "in some group's layer_names."
                )
            self._layer_to_group_idx = mapping  # type: ignore[assignment]

        self._qwen_prefix_cache = None
        if os.environ.get("QWEN36_PREFIX_CACHING", "0") == "1":
            self._initialize_qwen_prefix_cache(kv_cache_config)
        elif self._mamba_group_indices and self.cache_config.enable_prefix_caching:
            raise NotImplementedError(
                "TT hybrid prefix-cache specs are accounted, but prefix hits are "
                "disabled until the backend receives Mamba copy/free lifecycle events"
            )
        else:
            _log = globals().get("logger")
            if _log is None:
                raise RuntimeError(
                    "QWEN36_PREFIX_CACHING: no module logger, so the arm cannot "
                    "identify itself at runtime. Refusing to serve unidentifiable results."
                )
            if _log is not None:  # guaranteed by the raise above
                _log.info("QWEN36_PREFIX_CACHING not set: prefix caching disabled")

        self.kv_caches = self._allocate_kv_caches(kv_cache_config)
        self._kv_tier = None
        self._kv_tier_outputs: deque = deque()
        if _kvht.enabled():
            self._initialize_kv_host_tier(kv_cache_config)
        self._pd_export = None
        pd_mode = _pd_export_mode(os.environ.get(_pdx.ENV_VISUAL, "0") == "1", self._kv_tier is not None,
                                  _pdx.enabled())
        # _pd_visual_export: the B1 visual initializer and B1 hook only. A host-tier arm exports visual media
        # from its batched prefill (_pd_visual_batched), never from the B1 hook.
        self._pd_visual_export = pd_mode == "b1"
        self._pd_visual_batched = pd_mode == "batched"
        if pd_mode == "b1":
            self._initialize_pd_visual_export(kv_cache_config)
        elif pd_mode in ("batched", "plain"):
            self._initialize_pd_export()
            if pd_mode == "batched":
                logger.info(f"{_pdx.ENV_VISUAL} engaged: batched visual N-1 export on the host-tier exporter")

    @staticmethod
    def _kv_host_tier_config_ok(cfg) -> bool:
        kt = getattr(cfg, "kv_transfer_config", None)
        return (_kvht.enabled() and kt is not None and kt.kv_connector == _kvht.CONNECTOR
                and kt.kv_connector_module_path == _kvht.MODULE
                and (kt.kv_connector_extra_config or {}).get("spec_module_path") == _kvht.MODULE
                and getattr(cfg.cache_config, "kv_offloading_size", None) is None)

    def _initialize_kv_host_tier(self, kv_cache_config):
        """QWEN36_KV_HOST_TIER: the worker half of the TT host tier (kv_host_tier.py). Needs the S12 prefix arm: the
        GDN half of a host chunk is a PrefixCache checkpoint."""
        from vllm.distributed.kv_transfer import ensure_kv_transfer_initialized, get_kv_transfer_group

        if getattr(self, "_qwen_prefix_cache", None) is None or not getattr(self, "_qwen_prefix_s12", False):
            raise ValueError("QWEN36_KV_HOST_TIER needs QWEN36_PREFIX_CACHING=1 on the S12 arm (QWEN36_MTP_BATCH+ASYNC)")
        if not self._kv_host_tier_config_ok(self.vllm_config):
            raise ValueError("QWEN36_KV_HOST_TIER=1 needs --kv-transfer-config naming "
                             f"{_kvht.CONNECTOR} from {_kvht.MODULE}")
        # vLLM's ensure_kv_transfer_initialized broadcasts the engine id over the TP group, which the TT worker never
        # creates (one process drives the mesh; vLLM sees TP=1). Create the worker connector the same way, minus that.
        import vllm.distributed.kv_transfer.kv_transfer_state as _kts
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        if self.vllm_config.parallel_config.world_size != 1:
            raise ValueError("QWEN36_KV_HOST_TIER: one TT worker (vLLM world_size 1) only")
        if _kts._KV_CONNECTOR_AGENT is None:
            _kts._KV_CONNECTOR_AGENT = KVConnectorFactory.create_connector(
                config=self.vllm_config, role=KVConnectorRole.WORKER, kv_cache_config=kv_cache_config)
        # EngineCore asks every worker for connector handshake metadata once a scheduler connector exists; TTWorker
        # has no such method. The offloading connector exchanges none (vLLM's GPU worker returns None for it too).
        from vllm_tt_plugin import worker as _ttw

        if not hasattr(_ttw.TTWorker, "get_kv_connector_handshake_metadata"):
            _ttw.TTWorker.get_kv_connector_handshake_metadata = lambda _self: None
        conn = get_kv_transfer_group()
        if not isinstance(conn, _kvht.TTHostTierConnector):
            raise ValueError(f"QWEN36_KV_HOST_TIER: the KV connector is {type(conn).__name__}")
        conn.register_kv_caches(None)
        backend = _kvht.TierBackend(self.model, self._qwen_prefix_cache, kv_cache_config,
                                    self._qwen_attention_group, list(self._mamba_group_indices))
        _kvht.install(backend)
        res = backend.selftest()
        spec = conn.connector_worker.spec
        self._kv_tier = backend
        self._kv_tier_conn = conn
        self._kv_tier_after_forward = False
        # QWEN36_KV_TIER_STORE_DEFER (cold-prefix-s10 lever L4): a step's store jobs are queued in-step and run at the
        # start of the next engine step (before its consume / loads), i.e. after this step's tokens were published.
        self._kv_store_defer = os.environ.get("QWEN36_KV_TIER_STORE_DEFER", "0") == "1"
        self._kv_store_deferred = False
        if os.environ.get("QWEN36_PREFIX_CKPT_DEFER", "0") == "1" and not self._kv_store_defer:
            raise ValueError("QWEN36_PREFIX_CKPT_DEFER=1 with QWEN36_KV_HOST_TIER needs QWEN36_KV_TIER_STORE_DEFER=1 "
                             "(a GDN chunk store needs its checkpoint, which is read back at the next step)")
        if self._kv_store_defer:
            logger.info("QWEN36_KV_TIER_STORE_DEFER engaged: host-tier store jobs run at the start of the next engine "
                        "step, before its consume() and loads")
        logger.info(f"QWEN36_KV_HOST_TIER self-test exact: {res}")
        logger.info(
            f"QWEN36_KV_HOST_TIER engaged: host tier {spec.gib:g} GiB = {spec.num_blocks} chunks of "
            f"{_kvht.ATTN_KEY_BYTES} B (attention block, both cards), GDN chunks are PrefixCache checkpoints; "
            f"write-through prompt-only stores, LRU; device block {backend.block_bytes} B")
        if backend.staging_on:
            logger.info(f"QWEN36_KV_HOST_TIER staging ring engaged: {_kvht.STAGING_SETS} store sets + 1 load set of "
                        f"fixed host tensors; slots hold per-card byte copies")
        _kvht.enable_disk_cache(backend, self.vllm_config)

    def _initialize_pd_visual_export(self, config):
        """Stage B1 visual KV directly without installing the prefix host tier."""
        if (self._qwen_prefix_cache is not None or self._kv_tier is not None or self.num_devices != 2
                or self.scheduler_config.max_num_seqs != 1 or self.scheduler_config.async_scheduling
                or self.scheduler_config.max_num_batched_tokens < self.model_config.max_model_len
                or len(config.kv_cache_groups) != 1):
            raise ValueError(f"{_pdx.ENV_VISUAL} needs TP2 B1 synchronous prefill without a prefix or host tier")
        backend = _kvht.TierBackend(self.model, None, config, 0, [])
        if not backend.staging_on:
            raise ValueError(f"{_pdx.ENV_VISUAL} requires the staging ring")
        tt = self.model.model[0]
        name = self.vllm_config.model_config.served_model_name or self.vllm_config.model_config.model
        if isinstance(name, (list, tuple)):
            name = name[0]
        # B1 writes its final GDN state to slot zero. Use the model's state
        # snapshots directly; the wrapper's prefix methods require S12.
        self._pd_export = _pdx.Exporter(backend, tt, n_gdn_layers=sum(
            1 for layer in tt.layers if not layer.is_full_attention), model_name=str(name), runner=self)
        self._qwen_attention_group = 0
        result = self._pd_export.selftest()
        logger.info(f"{_pdx.ENV_VISUAL} engaged: B1 staging wire self-test {result}")

    def _initialize_pd_export(self):
        """QWEN36_PD_EXPORT (pd_export.py): stream export-marked requests' KV blocks (the host tier's staged bytes) and
        final GDN state to a P/D receiver. Needs the S12P host tier with its staging ring."""
        tier = getattr(self, "_kv_tier", None)
        if tier is None or not tier.staging_on:
            raise ValueError("QWEN36_PD_EXPORT needs QWEN36_KV_HOST_TIER=1 with QWEN36_KV_HOST_TIER_STAGING=1 (it "
                             "exports the tier's staged block bytes)")
        if _pdx.mustfail():
            logger.info("QWEN36_PD_EXPORT_MUSTFAIL engaged: KV frames card-swapped, GDN layers shifted by one")
        name = getattr(self.vllm_config.model_config, "served_model_name", None) or self.vllm_config.model_config.model
        if isinstance(name, (list, tuple)):
            name = name[0]
        exp = _pdx.Exporter(tier, self.model, n_gdn_layers=sum(1 for l in self.model.model[0].layers if not l.is_full_attention), model_name=str(name), runner=self)
        res = exp.selftest()
        logger.info(f"QWEN36_PD_EXPORT self-test exact: {res}")
        if _pdx.mtp_enabled():
            # QWEN36_PD_EXPORT_MTP (wire v1.1): the MTP draft layer's KV over the warmed prompt, for requests asking
            # for it (pd_export.mtp_kv). The warm span pass writes it; this stages it like a 17th attention layer.
            tt = self.model.model[0]
            mtp = getattr(tt, "_mtp_batch", None)
            warm = tt._mtp_warm() if hasattr(tt, "_mtp_warm") else None
            if mtp is None or getattr(mtp, "kv", None) is None:
                raise ValueError("QWEN36_PD_EXPORT_MTP needs QWEN36_MTP_BATCH with its MTP paged KV allocated")
            stager = _pdx.MTPStager(tt.mesh_device, mtp.kv, tier.nkv, tier.bs, tier.hd)
            exp.attach_mtp(stager, warm, getattr(tt, "ph_flush_deferred", None))
            mres = exp.selftest_mtp()
            logger.info(f"QWEN36_PD_EXPORT_MTP self-test exact: {mres}")
            logger.info(f"QWEN36_PD_EXPORT_MTP engaged: wire v1.{_pdx.WIRE_MINOR} MTP_KV frames, MTP KV {stager.nb} "
                        f"blocks {[str(d) for d in stager.dtypes]}, warm span k={warm.span} x N={warm.N} "
                        f"(prompts up to {warm.span * warm.N} tokens fully covered), last row = pd_export.next_token")
        self._pd_export = exp
        self._pd_ckpt_rows = _pdx.ckpt_rows_enabled()
        self._pd_ckpt_rows_stats = {"resolved_now": 0, "deferred": 0}
        if self._pd_ckpt_rows:
            if os.environ.get("QWEN36_PREFIX_CKPT_DEFER", "0") != "1":
                raise ValueError(f"{_pdx.ENV_CKPT_ROWS}=1 needs QWEN36_PREFIX_CKPT_DEFER=1 (it scopes that lever's "
                                 "in-step resolve to export-marked rows)")
            logger.info("QWEN36_PD_EXPORT_CKPT_ROWS engaged: staged GDN checkpoints are resolved in-step only for "
                        "export-marked rows; other rows keep the deferred readback at the next engine step")
        logger.info(f"QWEN36_PD_EXPORT engaged: wire format v{_pdx.WIRE_VERSION}, default target "
                    f"{exp.default_target or '(per request only)'}, KV {exp.k_fmt}/{exp.v_fmt} from the host-tier staging "
                    f"ring, GDN state bf16 at the final prefill step, xxh64 {_pdx._load_xxh()[0]}")
        if _pdx.fifo_enabled():
            logger.info("QWEN36_PD_EXPORT_FIFO engaged: concurrent exports go on the wire oldest first "
                        "(work-conserving; QWEN36_PD_EXPORT_FIFO=0 restores fair sharing)")

    def _kv_tier_begin(self, scheduler_output):
        """Bind this step's connector metadata and run what must precede the forward: preemption flushes and loads
        (blocks the scheduler just allocated for WAITING_FOR_REMOTE_KVS requests). The prefix cache's consume() of
        this step has already applied invalidations, so an adopted GDN checkpoint cannot be dropped by them."""
        conn = self._kv_tier_conn
        meta = scheduler_output.kv_connector_metadata
        if meta is None:
            raise RuntimeError("QWEN36_KV_HOST_TIER: scheduler output without connector metadata")
        conn.bind_connector_metadata(meta)
        if meta.load_jobs or meta.jobs_to_flush:
            # Finish earlier async decode steps before the host blocks on our own device reads/writes.
            self.async_decode.wait_for_all_pending_async_steps()
        conn.handle_preemptions(meta)
        conn.start_load_kv(None)
        self._kv_tier.run()

    def _kv_tier_stores(self):
        """Run this step's store jobs now (write-through of the chunks this step computed; prompt only)."""
        conn = self._kv_tier_conn
        meta = conn._connector_metadata
        if meta is not None and meta.store_jobs:
            conn.flush_stores_now()
            if getattr(self, "_kv_store_defer", False):
                self._kv_store_deferred = True  # QWEN36_KV_TIER_STORE_DEFER: _prefix_step_start runs them
                return
            self._kv_tier.run()

    def _kv_tier_end(self):
        """Collect finished jobs into this step's KVConnectorOutput and unbind the metadata."""
        from vllm.v1.outputs import KVConnectorOutput

        conn = self._kv_tier_conn
        if conn.connector_worker.worker.pending and not getattr(self, "_kv_store_deferred", False):
            self._kv_tier.run()
        _, recving = conn.connector_worker.get_finished(set())
        meta = conn.build_connector_worker_meta()
        conn.clear_connector_metadata()
        return KVConnectorOutput(finished_sending=set(), finished_recving=recving or set(),
                                 kv_connector_worker_meta=meta)

    @staticmethod
    def _attach_kco(out, kco):
        if kco is None or out is None:
            return out
        if isinstance(out, ModelRunnerOutput):
            if out is EMPTY_MODEL_RUNNER_OUTPUT:
                return replace(EMPTY_MODEL_RUNNER_OUTPUT, kv_connector_output=kco)
            out.kv_connector_output = kco
            return out
        impl = getattr(out, "_get_output_impl", None)
        if impl is None:
            raise RuntimeError(f"QWEN36_KV_HOST_TIER: cannot attach connector output to {type(out).__name__}")

        def _impl():
            o = impl()
            o.kv_connector_output = kco
            return o

        out._get_output_impl = _impl
        return out

    def _initialize_qwen_prefix_cache(self, kv_cache_config):
        from vllm.v1.core.sched.output import SchedulerOutput
        from vllm_tt_plugin.qwen36_prefix_cache import PrefixCache

        cfg = self.vllm_config
        # QWEN36_PREFIX_S12: the S12 prefix arm (batched MTP + async scheduling, all traces). Checkpoints are taken at
        # PREFILL chunk ends only (qwen36_prefix_cache.py), restores happen inside prefill_paged_slots before the traced
        # chunk replay (never in a decode step), and the snapshot readback runs after the prefill forward returned --
        # so async scheduling (decode steps never consult the prefix cache) and trace_mode=all are admitted there.
        s12 = (os.environ.get("QWEN36_MTP_BATCH", "0") == "1" and os.environ.get("QWEN36_MTP_ASYNC", "0") == "1")
        self._qwen_prefix_s12 = s12
        # EACH CONDITION NAMES ITSELF. This used to be one `or`-chain raising a single
        # sentence listing every requirement, which meant a boot refused for trace_mode and a
        # boot refused for mamba_cache_mode were indistinguishable in the log -- so
        # bench/ab/acceptance-negative-gates.sh could not tell whether the guard it injected
        # a fault for was the guard that fired, and its rule that every gate must terminate
        # for ITS OWN reason could not be enforced. The conditions are unchanged; only what
        # the refusal says about itself is new.
        unmet = [name for name, bad in (
            ("enable_prefix_caching=True", not self.cache_config.enable_prefix_caching),
            ("mamba_cache_mode='align'", self.cache_config.mamba_cache_mode != "align"),
            ("tensor_parallel_size=1", self.parallel_config.tensor_parallel_size != 1),
            ("pipeline_parallel_size=1", self.parallel_config.pipeline_parallel_size != 1),
            ("data_parallel_size=1", self.parallel_config.data_parallel_size != 1),
            ("tt_data_parallel_size=1", self.tt_data_parallel_size != 1),
            ("num_devices=2", self.num_devices != 2),
            ("no async_scheduling (or QWEN36_MTP_BATCH+QWEN36_MTP_ASYNC)",
             bool(self.scheduler_config.async_scheduling) and not s12),
            ("no async_decode_scheduling (or QWEN36_MTP_BATCH+QWEN36_MTP_ASYNC)",
             bool(self.async_decode_scheduling) and not s12),
            # trace_mode: 'none' OR 'decode_only'. The guard used to demand
            # 'none', which made the feature undeployable rather than merely
            # slow: trace replay is worth 3.74x on this model (64.19 ms traced
            # vs 240.20 untraced at B=8), and without it the prefix arm decodes
            # at 603.8 ms/token against production's ~58 ms. It lost the
            # deployment comparison by an order of magnitude while WINNING its
            # own TTFT arm -- see docs/GOAL-PREFIX-CACHING.md "The deployment
            # number".
            #
            # 'decode_only' is admitted because the restore and the trace do not
            # overlap, three ways over, all in this file:
            #   * trace_prefill_mode / enable_trace are `in ["all"]`, so
            #     decode_only leaves PREFILL eager -- and prefill is the only
            #     place a restore happens (prefix_cache_states is passed on the
            #     prefill call alone).
            #   * trace_decode_mode is `in ["all", "decode_only"]`, i.e. the
            #     entire 3.74x lives in the branch decode_only turns on.
            #   * prefix_cache_snapshot() runs AFTER the forward returns. It is a
            #     readback of state the replayed program updated in place, not a
            #     write into a captured buffer, so it does not violate the
            #     stable-buffer rule a trace imposes.
            # A restore never occurs inside a decode step: start > 0 only arises
            # on a prefill resume, so the one operation that writes into GDN
            # state tensors stays outside the traced region either way.
            #
            # This is an EXPERIMENT, not a proven configuration. 'all' stays
            # refused: that would trace prefill, where the restore lives.
            # Equivalence must be re-run on top of this -- a traced decode is a
            # different execution path, and this stack has already shown output
            # depends on batch composition and prefill segmentation.
            ("trace_mode in {none,decode_only} (or all under QWEN36_MTP_BATCH+QWEN36_MTP_ASYNC)",
             self.trace_mode not in (("none", "decode_only", "all") if s12 else ("none", "decode_only"))),
            # This tree's PrefixCache is the prefill-chunk-end one (S12 arm); the older synchronous arm lives in
            # patches/prefix-local with its own runner.
            ("QWEN36_MTP_BATCH=1 and QWEN36_MTP_ASYNC=1", not s12),
            ("no speculation", cfg.speculative_config is not None),
            ("no LoRA", getattr(cfg, "lora_config", None) is not None),
            # QWEN36_KV_HOST_TIER (kv_host_tier.py): exactly the TT host-tier OffloadingConnector, nothing else.
            ("no kv_transfer connector (or QWEN36_KV_HOST_TIER with its TTHostTierConnector)",
             getattr(cfg, "kv_transfer_config", None) is not None and not self._kv_host_tier_config_ok(cfg)),
            ("QWEN36_KV_HOST_TIER=1 needs its --kv-transfer-config",
             _kvht.enabled() and not self._kv_host_tier_config_ok(cfg)),
            ("no ec_transfer connector", getattr(cfg, "ec_transfer_config", None) is not None),
            ("no kv offloading", bool(getattr(self.cache_config, "kv_offloading_size", None))),
            ("QWEN_SDPA_BF8=1", os.environ.get("QWEN_SDPA_BF8", "0") != "1"),
        ) if bad]
        if unmet:
            raise ValueError(
                "Qwen prefix cache requires " + ", ".join(unmet)
                + " (sync TP=2/DP=1, bf8, align, trace_mode none|decode_only,"
                + " no speculation/offload/connectors)")
        if "invalidated_block_ids" not in SchedulerOutput.__dataclass_fields__:
            raise ValueError("Qwen prefix cache requires the vLLM block-invalidation patch")
        self.model.prefix_cache_initialize(cfg, kv_cache_config)
        groups = kv_cache_config.kv_cache_groups
        attention = [i for i, g in enumerate(groups) if isinstance(g.kv_cache_spec, AttentionSpec)]
        if len(attention) != 1 or len(groups[attention[0]].layer_names) != 16:
            raise ValueError("Qwen prefix cache requires one full-attention group with 16 layers")
        self._qwen_attention_group = attention[0]
        self._qwen_attention_block_size = groups[attention[0]].kv_cache_spec.block_size
        if self._qwen_attention_block_size <= 0 or 2048 % self._qwen_attention_block_size:
            raise ValueError("Qwen prefix eager buckets require attention pages dividing 2048")
        names = sorted((n for i in self._mamba_group_indices for n in groups[i].layer_names), key=_parse_layer_index)
        if len(names) != 48 or len(set(names)) != 48:
            raise ValueError("Qwen prefix cache requires 48 distinct GDN layer names")
        ordinals = {n: i for i, n in enumerate(names)}
        state_groups = {i: tuple(ordinals[n] for n in groups[i].layer_names) for i in self._mamba_group_indices}
        sizes = {groups[i].kv_cache_spec.block_size for i in state_groups}
        if len(sizes) != 1:
            raise ValueError("Qwen prefix cache requires identical GDN group block sizes")
        gdn_block_size = next(iter(sizes))
        # The budget is sized to the reachable worst case (qwen36_prefix_cache.snapshot_bound), so a full pool never
        # aborts the engine; an explicit smaller budget refuses here, at boot.
        from vllm_tt_plugin.qwen36_prefix_cache import resolve_budget
        max_live = int(self.scheduler_config.max_num_seqs)
        # QWEN36_GDN_ID_POOL=<N>: the scheduler's KVCacheManager (patches/prefix-s12) hands the GDN groups their own
        # ids [num_blocks, num_blocks + N); the device pool (kv_cache_config.num_blocks) stays all attention.
        gdn_pool = os.environ.get("QWEN36_GDN_ID_POOL", "").strip()
        gdn_pool = int(gdn_pool) if gdn_pool not in ("", "0") else None
        gdn_ids = None
        if gdn_pool is not None:
            # Live floor: per GDN group and running request, the running-state block + the previous one (align mode,
            # freed one step later) + one partial-hit CoW destination. Below it a full batch could never be admitted.
            floor = len(self._mamba_group_indices) * max_live * 3
            if gdn_pool < floor:
                raise ValueError(f"QWEN36_GDN_ID_POOL={gdn_pool} is below the live floor {floor} "
                                 f"(= {len(self._mamba_group_indices)} GDN groups x {max_live} seqs x 3)")
            gdn_ids = (int(kv_cache_config.num_blocks), int(kv_cache_config.num_blocks) + gdn_pool)
        from vllm_tt_plugin import prefix_onestep as _prefix_onestep
        _onestep = _prefix_onestep.enabled()
        if _onestep and os.environ.get("QWEN36_PREFIX_SCRATCH_RESUME", "0") != "1":
            raise ValueError("QWEN36_PREFIX_ONESTEP=1 needs QWEN36_PREFIX_SCRATCH_RESUME=1")
        max_snapshots, budget_mode = resolve_budget(
            os.environ.get("QWEN36_PREFIX_MAX_SNAPSHOTS"), kv_cache_config.num_blocks, max_live, gdn_pool)
        if gdn_ids is None:
            self._qwen_prefix_cache = PrefixCache(
                state_groups, gdn_block_size, kv_cache_config.num_blocks,
                max_snapshots=max_snapshots, max_live=max_live, host_tier=_kvht.enabled(), onestep=_onestep,
            )
        else:
            self._qwen_prefix_cache = PrefixCache(
                state_groups, gdn_block_size, gdn_ids[1],
                max_snapshots=max_snapshots, max_live=max_live, host_tier=_kvht.enabled(), gdn_ids=gdn_ids,
                onestep=_onestep,
            )
        import json
        accounting = {
            "num_blocks": kv_cache_config.num_blocks,
            "num_groups": len(groups),
            "attention_groups": len(attention),
            "attention_layers": len(groups[attention[0]].layer_names),
            "attention_block_size": self._qwen_attention_block_size,
            "gdn_groups": len(self._mamba_group_indices),
            "gdn_layers": len(names),
            "gdn_block_size": gdn_block_size,
            "total_layers": len(groups[attention[0]].layer_names) + len(names),
            "max_snapshots": max_snapshots,
            "max_snapshots_mode": budget_mode,
            "max_live": max_live,
            "has_foo_spec": any("foo" in getattr(g, "layer_names", []) for g in groups) or any(getattr(getattr(g, "kv_cache_spec", None), "layer_name", "") == "foo" for g in groups),
            "groups": [
                {
                    "group_idx": i,
                    "spec_type": type(g.kv_cache_spec).__name__,
                    "block_size": getattr(g.kv_cache_spec, "block_size", None),
                    "layer_names": list(g.layer_names),
                    "num_layers": len(g.layer_names),
                }
                for i, g in enumerate(groups)
            ],
        }
        if gdn_ids is not None:
            accounting["gdn_id_pool"] = gdn_pool
            accounting["gdn_ids"] = list(gdn_ids)
        _log = globals().get("logger")
        if _log is None:
            raise RuntimeError(
                "QWEN36_PREFIX_CACHING: no module logger, so the arm cannot identify "
                "itself at runtime. Refusing to serve unidentifiable results."
            )
        if _log is not None:  # guaranteed by the raise above
            _log.info(
                f"QWEN36_PREFIX_CACHING engaged: mode={self.cache_config.mamba_cache_mode}, "
                f"{accounting['attention_layers']} attention (bf8) + "
                f"{accounting['gdn_layers']} GDN (fp32/bf16), trace_mode={self.trace_mode}, "
                f"max_snapshots={max_snapshots}"
            )
            if s12:
                _log.info(
                    f"QWEN36_PREFIX_S12 runner engaged: prefill-chunk-end GDN checkpoints, attention block "
                    f"{self._qwen_attention_block_size}, async_scheduling={bool(self.scheduler_config.async_scheduling)}, "
                    f"trace_mode={self.trace_mode}, max_snapshots={max_snapshots}"
                )
            _log.info(f"QWEN36_PREFIX_ACCOUNTING: {json.dumps(accounting, sort_keys=True)}")
            if _onestep:
                _log.info("QWEN36_PREFIX_ONESTEP runner engaged: a final prefill chunk crossing its prompt's last "
                          "block boundary is checkpointed there inside the step (head, slot copy, readback, tail)")
            if gdn_ids is not None:
                _log.info(
                    f"QWEN36_GDN_ID_POOL worker engaged: attention ids [0,{gdn_ids[0]}) on device "
                    f"({kv_cache_config.num_blocks} KV blocks allocated, unchanged), gdn ids [{gdn_ids[0]},{gdn_ids[1]}) "
                    f"host-only; PrefixCache budget {max_snapshots} snapshots = {gdn_pool} gdn ids + {max_live} live, "
                    f"host worst case {(gdn_pool * max(len(v) for v in state_groups.values()) / 48 + max_live) * 75.75 / 1024:.1f} GiB")

    @staticmethod
    def _carries_multimodal_payload(multi_modal_kwargs):
        """True only when some row carries REAL visual data.

        MEASURED 2026-09-15: `if model_input.multi_modal_kwargs:` refused EVERY request on this
        model and killed the engine on the first prompt of the first cache-speed run. Qwen3.6 is
        registered multimodal, so _gather_multi_modal_inputs returns a per-row placeholder --
        {"pixel_values": [None, ...], "image_grid_thw": [None, ...]} -- for a text-only prompt.
        That dict is non-empty, so the truthiness test called plain text multimodal and prefix
        caching could never serve a single request. The emptiness test is the one
        qwen36_vllm._has_visual already documents for exactly this placeholder.
        """
        for rows in (multi_modal_kwargs or {}).values():
            for row in rows or ():
                if row is None:
                    continue
                items = row if isinstance(row, (list, tuple)) else (row,)
                if any(item is not None for item in items):
                    return True
        return False

    def _prepare_qwen_prefix(self, model_input):
        """Plan one step's GDN checkpoints (PREFILL steps only) and route the attention group's block table.

        S12 prefix arm: decode never consults the prefix cache (checkpoints are prefill-chunk-end only), so a decode
        step plans nothing and reads nothing back. A prefill row's chunk is [start, end) of a request with `total`
        tokens and a `prompt`-token prompt; a non-final chunk also carries the prompt token at `end` (the MTP warm
        span's last pair of the head step)."""
        cache = self._qwen_prefix_cache
        self._qwen_prefix_plans = []
        self._qwen_prefix_extra = None
        ids = model_input.row_req_ids
        if ids is None:
            raise RuntimeError("Qwen prefix cache requires explicit request rows")
        routed = replace(model_input, block_tables=model_input.block_tables_per_group[self._qwen_attention_group])
        if model_input.prompt_lens is None:
            return routed
        n = len(ids)
        starts = [int(x) for x in model_input.input_positions[:n]]
        ends = [int(x) for x in model_input.prompt_lens[:n]]
        if any(s % self._qwen_attention_block_size for s in starts):
            raise RuntimeError(
                f"Qwen prefix chunk must start at an attention page boundary: starts={starts}"
                f" are not all multiples of {self._qwen_attention_block_size} (the QWEN36_PREFIX_S12 scheduler patch "
                "floors every non-final chunk end to the block; a hit is block-aligned by construction)")
        ib = self.input_batch
        rows = [ib.req_id_to_index[r] for r in ids]
        totals = [int(ib.num_tokens[i]) for i in rows]
        prompts = [int(ib.num_prompt_tokens[i]) for i in rows]
        tables = {g: model_input.block_tables_per_group[g][:n].tolist() for g in cache.groups}
        if any(starts):
            _log = globals().get("logger")
            if _log is not None:
                _log.info("QWEN36_PREFIX_RESUME: starts=%s ends=%s totals=%s reqs=%s", starts, ends, totals, list(ids))
        plans = cache.prepare(ids, starts, ends, totals, prompts, tables)
        next_tokens = [int(ib.token_ids_cpu[i, e]) if not p.final else -1 for i, e, p in zip(rows, ends, plans)]
        self._qwen_prefix_plans = plans
        self._qwen_prefix_extra = {
            "prefix_hits": [p.hit for p in plans],
            "prefix_totals": totals,
            "prefix_finals": [p.final for p in plans],
            "prefix_next_tokens": next_tokens,
            "prefix_req_ids": list(ids),
        }
        if cache.onestep:
            # QWEN36_PREFIX_ONESTEP: the in-step checkpoint position per row (0 = none); only passed when on, so the
            # flag-off call is unchanged.
            self._qwen_prefix_extra["prefix_mids"] = [p.mid for p in plans]
        media = [bool(getattr(self.requests[r], "mm_features", None)) for r in ids]
        if any(media):
            # A media row is cold or continues from its own live state, never from a cached prefix: the cached
            # resume is text-only (1D RoPE, no vision rows). platform._install_media_input_processor_patch makes
            # vLLM skip prefix reads for media; a hit here means that guard failed, and the output would be wrong.
            hit = [r for r, m, p in zip(ids, media, plans) if m and p.hit]
            if hit:
                raise RuntimeError(f"media request(s) {hit} resumed from a cached prefix (skip_reading_prefix_cache lost)")
            # The model builds a media row's M-RoPE over the WHOLE prompt (a chunk may end inside an image).
            self._qwen_prefix_extra["media_prompt_ids"] = [
                list(self.requests[r].prompt_token_ids) if m else None for r, m in zip(ids, media)]
        return routed

    @staticmethod
    def _validate_kv_cache_groups(kv_cache_groups: list) -> None:
        if not kv_cache_groups:
            raise ValueError("kv_cache_config has no groups")
        for group in kv_cache_groups:
            # ``UniformTypeKVCacheSpecs`` wraps several same-type (e.g. all
            # FullAttentionSpec) layer specs that differ only in shape. vLLM
            # emits it when a hybrid model disables hybrid kv-cache groups and
            # exposes heterogeneous per-layer KV shapes (e.g. Gemma4 with
            # ``_HYBRID_KV_CACHE_GROUPS_ENABLED = False``: sliding layers 8x256,
            # full layers 1x512). We unwrap it to per-layer specs in
            # ``_build_per_layer_specs``, so accept it here too.
            # MambaSpec pages are state ownership/accounting entries and are
            # intentionally not passed to the TT paged-attention allocator.
            if not isinstance(
                group.kv_cache_spec, (AttentionSpec, MambaSpec, UniformTypeKVCacheSpecs)
            ):
                raise TypeError(
                    f"Expected AttentionSpec/MambaSpec/UniformTypeKVCacheSpecs for group "
                    f"{group.layer_names}, got {type(group.kv_cache_spec).__name__}"
                )

    def _kv_cache_shape(
        self, spec: AttentionSpec, num_blocks: int
    ) -> tuple[int, int, int, int]:
        """Per-buffer shape ``(num_blocks, num_kv_heads, block_size,
        head_size)`` from a group's attention spec.

        TP factor is folded in here because it is handled on the model
        side for TT (caches are replicated per submesh and each device
        carries ``num_kv_heads // tp`` heads internally).
        """
        num_devices = self.num_devices // self.tt_data_parallel_size
        num_kv_heads = spec.num_kv_heads // min(num_devices, spec.num_kv_heads)
        return (num_blocks, num_kv_heads, spec.block_size, spec.head_size)

    def _allocate_kv_caches(self, kv_cache_config: KVCacheConfig) -> Any:
        """Allocate KV cache tensors, falling back to legacy uniform API.

        Builds a ``per_layer_specs`` list of ``(shape, dtype)`` tuples — one
        entry per attention layer in model layer-index order. Hybrid models
        opt in to per-layer allocation by exposing
        ``allocate_kv_cache_per_layer(per_layer_specs)``; legacy models keep
        the older ``allocate_kv_cache(shape, dtype, num_layers)`` signature
        and we adapt to it here, asserting the per-layer specs are uniform.
        """
        num_layers = self.model_config.get_num_layers_by_block_type(
            self.parallel_config, "attention"
        )
        per_layer_specs = self._build_per_layer_specs(kv_cache_config, num_layers)

        if hasattr(self.model, "allocate_kv_cache_per_layer"):
            return self.model.allocate_kv_cache_per_layer(per_layer_specs)

        # Legacy ``allocate_kv_cache(shape, dtype, num_layers)`` API: every
        # layer must have the same shape/dtype. The third tuple element is
        # the tensor index, which is irrelevant for the legacy uniform
        # path (each layer gets its own buffer there).
        shape, dtype, _ = per_layer_specs[0]
        for entry_shape, entry_dtype, _ in per_layer_specs[1:]:
            if (entry_shape, entry_dtype) != (shape, dtype):
                raise NotImplementedError(
                    f"{type(self.model).__name__} only implements legacy "
                    "allocate_kv_cache; hybrid attention models must "
                    "override allocate_kv_cache_per_layer."
                )
        return self.model.allocate_kv_cache(shape, dtype, len(per_layer_specs))

    def _block_tables_per_layer(
        self, block_tables_per_group: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """Expand per-group block tables to per-layer using the cached mapping.

        Returns None for non-hybrid models (the mapping is only populated
        when the model class exposes ``get_kv_cache_spec``). The output is
        a list of ``num_layers`` tensors, where entry ``i`` is the block
        table for layer ``i``'s containing kv_cache_group — what hybrid
        bridges hand to the underlying TT model so attention layer ``i``
        can index its own paged pool (full vs. sliding-window) without
        knowing how vLLM ordered the groups.
        """
        if self._layer_to_group_idx is None:
            return None
        result = [block_tables_per_group[g] for g in self._layer_to_group_idx]
        # Pad to the warmup shape ``[max_batch, max_num_blocks_per_req]``.
        # The model side (``Transformer._page_tables_to_ttnn``) allocates
        # *persistent* ttnn device tensors at this shape during warmup so
        # captured traces can be replayed against stable device addresses;
        # ``ttnn.copy_host_to_device_tensor`` then asserts
        # ``host_shape == device_shape`` when the runtime per-layer block
        # tables push their content into those buffers. Padding rows with
        # zeros is harmless — the kernel only reads up to each layer's
        # active block count.
        max_batch = self.tt_max_batch_size
        target_shape = (max_batch, self.max_num_blocks_per_req)
        padded = []
        for bt in result:
            if bt is None:
                padded.append(None)
                continue
            if bt.shape == target_shape:
                padded.append(bt)
                continue
            full = torch.zeros(target_shape, dtype=bt.dtype)
            rows = min(bt.shape[0], target_shape[0])
            cols = min(bt.shape[1], target_shape[1])
            full[:rows, :cols] = bt[:rows, :cols]
            padded.append(full)
        return padded

    def _build_per_layer_specs(
        self, kv_cache_config: KVCacheConfig, num_layers: int
    ) -> list[tuple[tuple[int, int, int, int], Any, int]]:
        """Resolve ``KVCacheConfig`` → list of ``(shape, dtype, tensor_idx)``
        per layer in model layer-index order.

        ``tensor_idx`` identifies the unique DRAM buffer that each layer's
        KV cache lives in. Multiple layers from different
        ``KVCacheGroupSpec``\\ s can carry the same ``tensor_idx`` — this
        is upstream's tensor-sharing model: with a 5:1 sliding/full split,
        a full-attention layer and several sliding-window layers all share
        one buffer, and they index disjoint slots within it via per-group
        block tables (vLLM's ``BlockPool`` allocates disjoint block IDs
        across groups, so the shared tensor is sized for the worst-case
        full-attention demand and the sliding-window layers fit within
        their window's worth of slots).

        Single-group (uniform-attention) models keep the previous behavior:
        every layer gets a unique buffer and ``tensor_idx == layer_idx``.
        """
        kv_cache_groups = kv_cache_config.kv_cache_groups

        if len(kv_cache_groups) == 1:
            spec = kv_cache_groups[0].kv_cache_spec
            if isinstance(spec, AttentionSpec):
                shape = self._kv_cache_shape(spec, kv_cache_config.num_blocks)
                return [(shape, spec.dtype, i) for i in range(num_layers)]
            # ``UniformTypeKVCacheSpecs``: one group / one block table, but the
            # wrapped per-layer specs have heterogeneous shapes (e.g. Gemma4
            # with hybrid groups disabled: sliding 8x256 vs full 1x512). Every
            # layer indexes the same ``num_blocks`` block table but gets its own
            # DRAM buffer sized to its own spec, so ``tensor_idx == layer_idx``
            # (matching the uniform single-group convention above).
            assert isinstance(spec, UniformTypeKVCacheSpecs)
            per_layer: list[tuple[tuple[int, int, int, int], Any, int] | None] = [
                None
            ] * num_layers
            for layer_name, layer_spec in spec.kv_cache_specs.items():
                assert isinstance(layer_spec, AttentionSpec)
                idx = _parse_layer_index(layer_name)
                if not 0 <= idx < num_layers:
                    raise ValueError(
                        f"Layer index {idx} parsed from '{layer_name}' is out "
                        f"of range for {num_layers} attention layers"
                    )
                shape = self._kv_cache_shape(layer_spec, kv_cache_config.num_blocks)
                per_layer[idx] = (shape, layer_spec.dtype, idx)
            missing = [i for i, e in enumerate(per_layer) if e is None]
            if missing:
                raise ValueError(
                    f"UniformTypeKVCacheSpecs missing per-layer specs for "
                    f"layer indices {missing}"
                )
            return per_layer  # type: ignore[return-value]

        # Multi-group: walk ``kv_cache_tensors`` (one entry per unique DRAM
        # buffer) and assign every layer in ``shared_by`` the same
        # ``tensor_idx``. Shape/dtype come from the layer's own group spec.
        spec_by_layer_name: dict[str, AttentionSpec] = {}
        attention_names: list[str] = []
        for group in kv_cache_groups:
            if isinstance(group.kv_cache_spec, MambaSpec):
                continue
            if not isinstance(group.kv_cache_spec, AttentionSpec):
                raise TypeError(
                    "UniformTypeKVCacheSpecs is only valid on the single-group path"
                )
            for layer_name in group.layer_names:
                spec_by_layer_name[layer_name] = group.kv_cache_spec
                attention_names.append(layer_name)
        attention_names.sort(key=_parse_layer_index)
        ordinal = {name: i for i, name in enumerate(attention_names)}
        if len(attention_names) != num_layers:
            raise ValueError(
                f"Expected {num_layers} attention specs, got {len(attention_names)}"
            )

        per_layer: list[tuple[tuple[int, int, int, int], Any, int] | None] = [
            None
        ] * num_layers
        for tensor_idx, kv_cache_tensor in enumerate(kv_cache_config.kv_cache_tensors):
            for layer_name in kv_cache_tensor.shared_by:
                spec = spec_by_layer_name.get(layer_name)
                if spec is None:
                    # A unified physical tensor may also be shared by Mamba
                    # groups. Their state is not a TT attention allocation.
                    if any(
                        layer_name in kv_cache_groups[g].layer_names
                        for g in self._mamba_group_indices
                    ):
                        continue
                    raise ValueError(f"Unknown KVCacheTensor layer '{layer_name}'")
                idx = ordinal[layer_name]
                if not 0 <= idx < num_layers:
                    raise ValueError(
                        f"Attention ordinal {idx} for '{layer_name}' is "
                        f"out of range for {num_layers} attention layers"
                    )
                if per_layer[idx] is not None:
                    raise ValueError(
                        f"Layer index {idx} (from '{layer_name}') is named "
                        "by more than one KVCacheTensor.shared_by; each "
                        "layer must map to exactly one DRAM buffer"
                    )
                shape = self._kv_cache_shape(spec, kv_cache_config.num_blocks)
                per_layer[idx] = (shape, spec.dtype, tensor_idx)

        missing = [i for i, e in enumerate(per_layer) if e is None]
        if missing:
            raise ValueError(
                f"No KVCacheTensor covers layer indices {missing}; "
                "every attention layer must appear in some "
                "kv_cache_tensors[i].shared_by"
            )
        return per_layer  # type: ignore[return-value]

    def _release_model_request(self, req_id: str) -> None:
        """Release model-owned state while the slot mapping is still valid.

        State follows the request's ``_req_state_slot`` slot, not its batch
        row: prefill can park a request at a slot other than its row when the
        preferred row is held (``_alloc_prefill_state_slots``).
        """
        slot = self._req_state_slot.get(req_id)
        release = getattr(getattr(self, "model", None), "release_request", None)
        if slot is not None and callable(release):
            release(slot)

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        """Update the cached states and the persistent batch with the
        scheduler output.
        The updated states are used in `_prepare_model_inputs` to create the
        input tensors for the model.
        Based on _update_states for GPU/TPU backends.
        """
        persistent_batch_layout_changed = False

        # Remove finished requests from the cached states.
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
            # QWEN36_DEVICE_SAMPLE: the per-request seed map is pruned with the request (it held
            # the seed of every request that ever ran; the review flagged the leak).
            self._ds_req_seed.pop(req_id, None)
            self._ss_req_rule.pop(req_id, None)
            if getattr(self, "_pd_export", None) is not None:
                self._pd_export.finished(req_id)
            if getattr(self, "_hsw", None) is not None:
                self._hsw.forget(req_id)

        # Remove the finished requests from the persistent batch.
        # Upstream input processing gives resubmissions fresh internal IDs, but
        # keep the update order robust for an internal caller that bypasses it:
        # a finished and newly scheduled duplicate is treated as two requests,
        # clearing the old cached state before adding the new one.
        removed_req_indices: list[int] = []
        for req_id in scheduler_output.finished_req_ids:
            self._release_model_request(req_id)
            req_index = self.input_batch.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)
                persistent_batch_layout_changed = True

        # Free the cached encoder outputs.
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self.encoder_cache.pop(mm_hash, None)

        # Explicit preemption invalidates model-owned request state. Temporary
        # unscheduling does not: a request may simply be hidden for this step.
        for req_id in scheduler_output.preempted_req_ids or ():
            self._release_model_request(req_id)

        # Only after the model released by slot: the release calls above read
        # the request's slot from the ownership map before it is dropped.
        self._release_dead_state_slots(scheduler_output)

        # Remove the unscheduled requests from the persistent batch.
        # NOTE(woosuk): The unscheduled requests are either preempted requests
        # or running requests that are not scheduled in this step. We remove
        # them from the persistent batch but keep their cached states since
        # they will be scheduled again sometime in the future.
        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        unscheduled_req_ids = cached_req_ids - scheduled_req_ids
        # NOTE(woosuk): The persistent batch optimization assumes that
        # consecutive batches contain mostly the same requests. If batches
        # have low request overlap (e.g., alternating between two distinct
        # sets of requests), this optimization becomes very inefficient.
        for req_id in unscheduled_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            assert req_index is not None
            removed_req_indices.append(req_index)
            persistent_batch_layout_changed = True

        req_ids_to_add: list[str] = []
        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            # QWEN36_DEVICE_SAMPLE: a client seed that does not fit the int32 seed tensor is
            # folded to 31 bits here, before input_batch.add_request writes it.
            self._ds_fold_user_seed(new_req_data)
            self._ss_capture_rule(req_id, new_req_data)
            self.requests[req_id] = build_cached_request_state(new_req_data)
            req_ids_to_add.append(req_id)

        # Update the states of the running/resumed requests.
        req_data = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]
            resumed_from_preemption = req_id in req_data.resumed_req_ids

            # Update the cached states.
            apply_cached_req_state_update(
                req_state, num_computed_tokens, new_block_ids, resumed_from_preemption
            )

            req_index = self.input_batch.req_id_to_index.get(req_id)
            if req_index is None:
                # The request is not in the persistent batch.
                # The request was either preempted and resumed later, or was not
                # scheduled in the previous step and needs to be added again.
                req_ids_to_add.append(req_id)
                continue

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
            if new_block_ids is not None:
                self.input_batch.block_table.append_row(new_block_ids, req_index)

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        removed_req_indices = sorted(removed_req_indices, reverse=True)
        for req_id in req_ids_to_add:
            req_state = self.requests[req_id]
            # Fill the empty index, or append to the end.
            req_index = removed_req_indices.pop() if removed_req_indices else None
            self.input_batch.add_request(req_state, req_index)
            persistent_batch_layout_changed = True

        # Condense the batched states if there are empty indices.
        if removed_req_indices:
            self.input_batch.condense(removed_req_indices)
            persistent_batch_layout_changed = True
        # Mark decode layout changed if persistent batch changed. This is
        # sticky across steps and will be consumed by the next decode batch.
        if persistent_batch_layout_changed:
            self._decode_layout_changed_since_last_decode = True

        # Refresh logits processors with batch state changes
        self.input_batch.refresh_logitsprocs()

        # QWEN36_DEVICE_SAMPLE: give every unseeded request its own random seed, so two
        # identical unseeded prompts do not share the device sampler's noise.
        self._ds_assign_seeds()

    def _ds_assign_seeds(self) -> None:
        """QWEN36_DEVICE_SAMPLE: a per-request random 31-bit seed for the requests that have none.

        The device sampler's Gumbel noise is keyed by (the request's seed, the row's position), so
        a request with no seed must still get one: with seed 0 everywhere, two identical prompts
        have the same positions and therefore the same noise and the same tokens.  The seed is
        written into the persistent batch's seed tensor (the same field the plugin already reads
        for the device path), so it follows the request through condense() and reaches the
        sampler with the rest of the sampling params.  The seed of a request is kept across a
        preempt-and-resume (the map is keyed by the request id), so a resumed request does not
        change its noise mid-flight.

        THE SEED IS AN int32: the persistent batch's seed tensor is int32 (SEED_NONE_SENTINEL =
        -1), so the seed is FOLDED to 31 bits (fold_seed31) before the write.  The s-sample3 code
        drew a 63-bit seed, the write raised "value cannot be converted to type int32 without
        overflow" and the error was SWALLOWED: the seed stayed the sentinel, the metal layer read
        None and mapped it to 0, so every unseeded MTP row shared seed 0 (the bug the s-sample3
        review found).  The write is not swallowed any more: a failure is fatal.

        Inert unless the device sampler is on: the host sampler owns the seed otherwise."""
        if not getattr(self.model, "_tt_device_sampling_sampled_ok", False):
            return
        sp = getattr(self.input_batch, "sampling", None)
        seeds = getattr(sp, "seed", None) if sp is not None else None
        if seeds is None:
            return
        for req_id, req_index in self.input_batch.req_id_to_index.items():
            try:
                cur = int(seeds[req_index])
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(
                    f"QWEN36_DEVICE_SAMPLE: the persistent batch's seed tensor is not readable at "
                    f"row {req_index} (request {req_id}); refusing to sample on device with an "
                    f"unknown seed: {e}") from e
            if cur != SEED_NONE_SENTINEL:
                continue
            seed = self._ds_req_seed.get(req_id)
            if seed is None:
                seed = fold_seed31(random.getrandbits(63))
                self._ds_req_seed[req_id] = seed
            try:
                seeds[req_index] = seed
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(
                    f"QWEN36_DEVICE_SAMPLE: could not write the 31-bit seed {seed} for request "
                    f"{req_id} (row {req_index}) into the persistent batch's seed tensor; refusing "
                    f"to sample on device with an unwritten seed (an unwritten seed is the shared "
                    f"seed 0): {e}") from e

    def _ss_capture_rule(self, req_id: str, new_req_data) -> None:
        """QWEN36_MTP_SPEC_SAMPLE: remember this request's rule. Inert with the flag off."""
        if not getattr(self.model, "_tt_spec_sample_serve", False):
            return
        rule = request_spec_rule(getattr(new_req_data, "sampling_params", None))
        self._ss_req_rule[req_id] = default_spec_rule() if rule is None else int(rule)
        if not getattr(self, "_ss_rule_bannered", False):
            self._ss_rule_bannered = True
            logger.info(
                "QWEN36_MTP_SPEC_SAMPLE rule engaged: per request from vllm_xargs['tt_spec_rule'] "
                f"('exact' | 'compare'), else the arm's default {'exact' if default_spec_rule() else 'compare'}"
            )

    def _ss_with_rules(self, tt_sampling_params, row_req_ids):
        """QWEN36_MTP_SPEC_SAMPLE: the decode sampling params with the per-row rule attached
        (padding rows get the arm's default). Returns the input unchanged with the flag off."""
        if not getattr(self.model, "_tt_spec_sample_serve", False):
            return tt_sampling_params
        n = int(tt_sampling_params.temperature.shape[0])
        dflt = default_spec_rule()
        rules = [self._ss_req_rule.get(r, dflt) for r in row_req_ids[:n]]
        rules += [dflt] * (n - len(rules))
        base = {f.name: getattr(tt_sampling_params, f.name) for f in fields(TTSamplingParams)}
        return TTSpecSamplingParams(**base, spec_rule=torch.tensor(rules, dtype=torch.int32))

    def _ds_fold_user_seed(self, new_req_data) -> None:
        """QWEN36_DEVICE_SAMPLE: fold a user seed that does not fit the int32 seed tensor.

        The persistent batch keeps the seed in an int32 tensor, so a client seed >= 2^31 raises
        "value cannot be converted to type int32 without overflow" in input_batch.add_request
        (the request dies).  Fold it deterministically to 31 bits instead (the same fold the
        device path uses), so a 64-bit client seed is served.  Inert unless the device sampler is
        on: with the flag off the seed is exactly vLLM's."""
        if not getattr(self.model, "_tt_device_sampling_sampled_ok", False):
            return
        sp = getattr(new_req_data, "sampling_params", None)
        seed = getattr(sp, "seed", None)
        if seed is None:
            return
        folded = fold_seed31(int(seed))
        if folded != int(seed):
            sp.seed = folded

    def _gather_multi_modal_inputs(
        self, req_indices: list[int] | None = None
    ) -> dict[str, Any]:
        """Gather vLLM image/video tensors in persistent batch order.

        The Qwen wrapper accepts video pixels and grids under separate keys.
        Other TT models keep the existing image-only contract.
        """
        fields = {"image": ("pixel_values", "image_grid_thw")}
        config = self.model_config.hf_config
        if getattr(config, "model_type", None) == "qwen3_5":
            fields["video"] = ("pixel_values_videos", "video_grid_thw")
        columns = {name: [] for names in fields.values() for name in names}

        if req_indices is None:
            req_indices = list(range(self.input_batch.num_reqs))
        for batch_index in req_indices:
            req_id = self.input_batch.req_ids[batch_index]
            row = {name: [] for name in columns}
            modalities = set()
            for feature in self.requests[req_id].mm_features or ():
                if feature.modality not in fields:
                    raise NotImplementedError(f"Unsupported multimodal input: {feature.modality}")
                modalities.add(feature.modality)
                pixels, grid = fields[feature.modality]
                item = feature.data
                row[pixels].append(item[pixels].data if item is not None else None)
                row[grid].append(item[grid].data if item is not None and grid in item else None)
            if len(modalities) > 1:
                raise NotImplementedError("Qwen TT requests must use one visual modality")
            for name, values in row.items():
                columns[name].append(values or None)
        return columns

    def _sampling_params_for_padded_decode(
        self,
        sample_params,
        req_indices: list[int],
        pad_to: int,
    ) -> TTSamplingParams:
        """Build per-row sampling tensors padded to ``pad_to``.

        Decode inputs are padded to the wire capacity, so the sampling rows must
        be padded to match; the padding rows carry neutral defaults.
        """
        defaults = sample_params.create_default_tensors()

        def take(name: str) -> torch.Tensor:
            local = getattr(sample_params, name)[req_indices]
            if local.shape[0] >= pad_to:
                return local[:pad_to]
            pad_count = pad_to - local.shape[0]
            return torch.cat([local, defaults[name][:pad_count]])

        num_logprobs = take("num_logprobs")
        return TTSamplingParams(
            temperature=take("temperature"),
            top_k=take("top_k"),
            top_p=take("top_p"),
            presence_penalty=take("presence_penalty"),
            frequency_penalty=take("frequency_penalty"),
            repetition_penalty=take("repetition_penalty"),
            seed=take("seed"),
            num_logprobs=num_logprobs,
            enable_log_probs=num_logprobs >= 0,
        )

    # --- Per-request device state slots (see ``self._req_state_slot``) ---

    def _release_dead_state_slots(self, scheduler_output: SchedulerOutput) -> None:
        """Drop the slot claims of requests whose device state is no longer
        authoritative.

        The predicate is not "did the step schedule it": a RUNNING request the step
        left out (what every prefill step does to the whole decode batch) still owns
        live state and must keep its slot. Only two states release:

        - FINISHED: the request is gone.
        - PREEMPTED: ``Scheduler._preempt_request`` freed the KV blocks and reset
          ``num_computed_tokens``, so a resume re-prefills the prompt plus every
          generated token and writes the slot's final state itself. Nothing reads the
          old contents, and holding the slot only inflates ``held`` in
          ``_alloc_prefill_state_slots``, where a shortfall is fatal. The
          per-slot seed RNG does not need the hold either: the device seed is derived
          from the absolute decode position, not from slot residency.

        Both of ``_preempt_request``'s callers reach here: the scheduler's own
        running-loop, and the wholesale teardown in ``reset_prefix_cache`` when it
        is asked to reset running requests, whose preemptions surface because the
        scheduler keeps ``preempted_req_ids`` across the step boundary rather than
        rebuilding it per call.

        ``preempted_req_ids`` is typed optional, hence the ``or ()``.
        """
        for req_id in scheduler_output.finished_req_ids:
            self._req_state_slot.pop(req_id, None)
        for req_id in scheduler_output.preempted_req_ids or ():
            self._req_state_slot.pop(req_id, None)

    def _alloc_prefill_state_slots(self, row_req_ids: list[str]) -> list[int]:
        """Pick each prefilling request's state slot. A request that already owns one
        keeps it: a continuing chunk's state was written there, and only decode
        gathers move state, so re-placing it by row would hand its slot to another
        request (vllm-tt-plugin #283). A request without a slot gets its own row
        (where it decodes) when that is free, so the steady state moves nothing, and
        otherwise the first free slot.

        The served Qwen prefix path resumes a continuation from its host snapshot or
        the B=1 scratch, never from the slot, so for it this changes only which slot
        a continuing chunk writes (tests/test_state_slot_continuing_chunk.py).

        Exhaustion is unreachable: existing holders and new prefills both count
        against ``max_num_seqs``, which is ``n_slots``. Getting here means the map has
        stopped describing the device, and nothing on the host can recover it, so fail
        rather than guess and return plausible, wrong text.
        """
        n_slots = self.tt_per_lane_max_num_seqs
        if len(row_req_ids) > n_slots:
            raise RuntimeError(
                f"{len(row_req_ids)} prefill(s) exceed the {n_slots} device state "
                "slots; admission is the scheduler's job, not this function's"
            )
        prefilling = set(row_req_ids)
        owned = {
            req_id: slot
            for req_id, slot in self._req_state_slot.items()
            if req_id in prefilling or req_id in self.requests
        }
        held = set(owned.values())
        if len(held) != len(owned):
            raise RuntimeError(
                f"two requests own one device state slot: map={self._req_state_slot}"
            )
        slots: list[int] = []
        for row, req_id in enumerate(row_req_ids):
            if req_id in owned:
                slots.append(owned[req_id])
                continue
            if row not in held:
                slot = row
            else:
                free = [s for s in range(n_slots) if s not in held]
                if not free:
                    # A raise, not an assert: the message is the only way to tell a
                    # capacity shortfall from a leak in the ownership map, and ``-O``
                    # would drop an assert and leave an opaque IndexError below.
                    raise RuntimeError(
                        f"no free device state slot for {len(row_req_ids)} prefill(s): "
                        f"held={sorted(held)}, capacity={n_slots}, "
                        f"map={self._req_state_slot}"
                    )
                slot = free[0]
            held.add(slot)
            self._req_state_slot[req_id] = slot
            slots.append(slot)
        return slots

    def _decode_state_slot_remap(self, row_req_ids: list[str]) -> torch.Tensor | None:
        """Gather permutation taking each request's state to its decode row: row
        ``i`` reads slot ``remap[i]``. Always full slot width (no OOB gather); None
        means identity, so skip it. The resulting ownership map remains pending
        until ``decode_forward`` accepts the submission."""
        n_slots = self.tt_per_lane_max_num_seqs
        # More decode rows than slots means the batch cannot be described at all, so
        # truncating would just drop a request's state silently.
        if len(row_req_ids) > n_slots:
            raise RuntimeError(
                f"{len(row_req_ids)} decode row(s) exceed the {n_slots} device state "
                "slots"
            )
        want: list[int] = []
        for req_id in row_req_ids:
            slot = self._req_state_slot.get(req_id)
            # Every decoding request got a slot at prefill. Inventing one here is how
            # a second request ends up recorded at an owned slot.
            if slot is None:
                raise RuntimeError(
                    f"decoding request {req_id!r} has no device state slot: "
                    f"map={self._req_state_slot}"
                )
            want.append(slot)
        if len(set(want)) != len(want) or any(not 0 <= s < n_slots for s in want):
            # Refusing the remap is not the safe option: no gather goes out for the
            # WHOLE batch, so every off-row request reads another's state.
            duplicates = sorted({s for s in want if want.count(s) > 1})
            raise RuntimeError(
                f"TT decode state slots are not a permutation: want={want}, "
                f"duplicated={duplicates}, capacity={n_slots}, "
                f"map={self._req_state_slot}"
            )
        taken = set(want)
        remap = want + [s for s in range(n_slots) if s not in taken]
        # The gather moves every slot, not just the batch rows: ownership must follow.
        # Build the new map whole and swap it in, so no read sees it half-written.
        by_slot: dict[int, list[str]] = {}
        for req_id, slot in self._req_state_slot.items():
            by_slot.setdefault(slot, []).append(req_id)
        moved = dict(self._req_state_slot)
        for row, slot in enumerate(remap):
            for req_id in by_slot.get(slot, ()):
                moved[req_id] = row
        self._pending_state_slot_settle = moved
        if all(remap[i] == i for i in range(n_slots)):
            self._pending_state_slot_settle = None
            return None
        return torch.tensor(remap, dtype=torch.int32)

    def note_decode_state_slots_settled(self) -> None:
        """Commit a remap only after the model accepted the decode."""
        if self._pending_state_slot_settle is not None:
            self._req_state_slot = self._pending_state_slot_settle
            self._pending_state_slot_settle = None

    def note_decode_layout_consumed(self) -> None:
        """Retire the sticky layout transition after an accepted decode."""
        self._decode_layout_changed_since_last_decode = False

    @staticmethod
    def _build_host_generators(
        input_batch: InputBatch,
        req_indices: list[int],
        intermediate_prefill_mask: torch.Tensor | None,
    ) -> dict[int, torch.Generator]:
        """Re-key generators (batch row -> Generator) to this build's rows.

        The host sampler draws once per generator it is handed, so each request
        must appear exactly once per step: this build's generators are advanced
        here, and lane builds pass only their own ``req_indices`` so a generator
        advances once per step rather than once per lane.

        An intermediate-prefill row's token is discarded, so it gets a clone
        and its request's real RNG state is left untouched.
        """
        intermediate_rows = (
            set(intermediate_prefill_mask.nonzero().view(-1).tolist())
            if intermediate_prefill_mask is not None
            else set()
        )
        generators: dict[int, torch.Generator] = {}
        rows_to_advance: list[int] = []
        for local_row, batch_row in enumerate(req_indices):
            generator = input_batch.sampling.generators.get(batch_row)
            if generator is None:
                continue
            if local_row in intermediate_rows:
                generators[local_row] = clone_torch_generator(generator)
            else:
                generators[local_row] = generator
                rows_to_advance.append(batch_row)
        # Technically this advances the generator before it is copied, but it's
        # ok because this happens consistently.
        input_batch.advance_generators(rows_to_advance)
        return generators

    def _prepare_model_inputs(
        self,
        scheduler_output: SchedulerOutput,
        grammar_output: GrammarOutput | None,
    ) -> TTModelInput:
        """Build a ``TTModelInput`` for one prefill or decode step.

        Reads the current persistent ``self.input_batch`` and assembles the
        padded, fixed-shape tensors a TT model needs (constant shapes are
        required for ttnn tracing). This is the front-packed input builder for
        single-process execution and standard multi-process DP; each rank
        operates on its whole local
        ``input_batch``. Single-process lane mode does not use this builder --
        it builds its merged device input directly from ``TTLaneInputBatch``.

        Args:
            scheduler_output: Scheduler decisions for this step. Used to detect
                prefill vs. decode and (for grammar) which requests carry
                structured-output bitmasks.
            grammar_output: Structured-output bitmasks for this step, or
                ``None`` when no request uses guided decoding.

        Returns:
            A ``TTModelInput`` with tokens, positions, block tables, sampling
            params and host-only metadata, padded to the appropriate wire
            capacity. ``unpadded_batch_size`` records the real (pre-pad)
            request count.
        """
        assert scheduler_output.total_num_scheduled_tokens > 0
        input_batch = self.input_batch
        batch_num_reqs = input_batch.num_reqs
        assert batch_num_reqs > 0

        # The whole local batch.
        req_indices = list(range(batch_num_reqs))
        num_reqs = len(req_indices)

        # Pad decode to the per-rank wire capacity, which outside lane mode is
        # the whole engine capacity.
        decode_pad_to = self.tt_per_lane_max_num_seqs

        # Models that declare ``tt_supported_decode_batch_sizes`` (e.g. Gemma4)
        # may pad only to the nearest supported size >= num_reqs, so B=1 is not
        # forced through a B=max graph.
        #
        # A model must declare only the buckets it has actually captured a decode
        # trace for on this instance: padding to a bucket with no captured trace
        # leaves the device in an undefined state. There is deliberately no
        # separate "warmed" list to fall back from -- a bucket that is not warmed
        # is not supported.
        decode_buckets = getattr(
            getattr(self, "model", None), "tt_supported_decode_batch_sizes", None
        )
        if decode_buckets:
            decode_pad_to = next(
                (
                    int(b)
                    for b in sorted(int(x) for x in decode_buckets)
                    if int(b) >= num_reqs and int(b) <= self.tt_per_lane_max_num_seqs
                ),
                self.tt_per_lane_max_num_seqs,
            )

        # Second dim of each block table is (ceil(max_model_len / block_size)).
        # Slice/pad to ``self.max_num_blocks_per_req``: slicing handles
        # over-wide tables when the total KV-cache limit is tighter than
        # ``ceil(max_model_len / block_size)``, and padding handles
        # under-wide ones from hybrid kv-cache groups whose native
        # block-table widths differ after upstream page-size unification.
        target_width = self.max_num_blocks_per_req
        block_tables_per_group = input_batch.block_tables_for_rows(
            req_indices, target_width
        )

        # Group-0 view kept on TTModelInput.block_tables for back-compat with
        # the single-tensor consumers (decode_forward page_table arg). Hybrid
        # models additionally consume ``block_tables_per_group`` via the
        # ``page_tables_per_group`` kwarg in submit_prefill / submit_decode; the
        # legacy generator_vllm wrappers strip it on the way through and raise
        # loudly if the list has more than one entry.
        block_tables = block_tables_per_group[0]

        # NOTE: We assume that all sequences in the group are all prompts or
        # all decodes.
        cached_reqs = scheduler_output.scheduled_cached_reqs
        num_scheduled = scheduler_output.num_scheduled_tokens

        def _is_still_prefilling(req_id: str) -> bool:
            # Any uncomputed PROMPT token is prefill work, including a final
            # chunk of exactly one token: prompt work must dispatch through
            # the prefill path, which owns chunk bookkeeping (e.g. the
            # intermediate-prefill mask and vision rope state). Past the
            # prompt, a steady-state step legitimately has exactly one output
            # width outstanding (the sampled token for AR, one whole canvas
            # for block models); only MORE than that means uncomputed history
            # (preemption-resume replay). A plain ``computed < total``
            # comparison dispatched every post-first block step as prompt
            # work, re-encoding the entire session per canvas: quadratic
            # prefill and decode never ran.
            row = input_batch.req_id_to_index[req_id]
            # ``num_computed_tokens`` is the scheduler's pre-step snapshot.
            num_computed = input_batch.num_computed_tokens_cpu[row]
            lag_book = getattr(self, "_mtp_lag", None)
            if lag_book is not None:
                # QWEN36_MTP_ASYNC: the snapshot predates the last speculative step's output, whose
                # accepted drafts the runner has already appended (mtp_async.still_prefilling).
                from vllm_tt_plugin.mtp_async import still_prefilling

                return still_prefilling(
                    int(num_computed),
                    int(input_batch.num_prompt_tokens[row]),
                    int(input_batch.num_tokens[row]),
                    self._output_tokens_per_step,
                    lag_book.lag(req_id),
                )
            return (
                num_computed < input_batch.num_prompt_tokens[row]
                or num_computed + self._output_tokens_per_step
                < input_batch.num_tokens[row]
            )

        # A "prefill" step can contain:
        # - brand new requests (scheduled_new_reqs), and/or
        # - resumed-from-preemption requests (scheduled_cached_reqs with
        #   resumed_req_ids set) that need to replay tokens to rebuild KV,
        #   and/or
        # - chunked-prefill continuations: cached requests that have not
        #   computed all their prompt tokens yet.
        has_chunked_continuation = any(
            _is_still_prefilling(req_id)
            for req_id in cached_reqs.req_ids
            if req_id not in cached_reqs.resumed_req_ids
        )
        is_prompt = (
            len(scheduler_output.scheduled_new_reqs) > 0
            or bool(cached_reqs.resumed_req_ids)
            or has_chunked_continuation
        )
        sample_params = input_batch.sampling
        intermediate_prefill_mask: torch.Tensor | None = None
        if is_prompt:
            # num_computed_tokens for each request is the input position
            # (=computed previously and cached)
            input_positions = input_batch.num_computed_tokens_cpu[req_indices]
            # The generator slices ``tokens[start_pos:prompt_lens]``, so
            # ``prompt_lens`` is the end position of the chunk scheduled this
            # step, not the sequence length:
            # - Full prefill: start_pos=0, chunk=prompt_len => prompt_len.
            # - APC hit: start_pos=cached, chunk=prompt_len-cached => prompt_len.
            # - Resumed from preemption: the chunk spans the generated output
            #   tokens too, so the full sequence is replayed to rebuild KV.
            # - Chunked continuation: start_pos=computed, chunk=budget =>
            #   computed + budget, i.e. this chunk's end.
            chunk_lens = np.array(
                [num_scheduled[input_batch.req_ids[i]] for i in req_indices],
                dtype=np.int64,
            )
            prompt_lens = input_positions + chunk_lens
            intermediate_prefill_mask = torch.from_numpy(
                prompt_lens < input_batch.num_tokens[req_indices]
            )
            max_prefill_tokens = int(prompt_lens.max())
            input_tokens = input_batch.token_ids_cpu_tensor[
                req_indices, :max_prefill_tokens
            ]
            decode_layout_changed = False
        else:
            positions_np = input_batch.num_tokens[req_indices] - 1
            input_positions = torch.from_numpy(positions_np)
            input_tokens = input_batch.token_ids_cpu_tensor[
                req_indices, positions_np
            ].view(-1, 1)
            prompt_lens = None
            # Record whether the padded decode layout changed since the previous
            # decode. The controller translates this lifecycle fact into either
            # explicit contract commands or the legacy ``reset_batch`` keyword.
            decode_layout_changed = self._decode_layout_changed_since_last_decode

            # TODO: Remove once TT models can support arbitrary batch sizes.
            # Pad decode to the lane/rank wire capacity.
            if input_tokens.shape[0] < decode_pad_to:
                batch_pad = decode_pad_to - input_tokens.shape[0]
                input_tokens = torch.cat(
                    [input_tokens, torch.zeros(batch_pad, 1, dtype=torch.int32)]
                )
                # Pad positions with -1 to indicate no position
                input_positions = torch.cat(
                    [input_positions, torch.ones(batch_pad, dtype=torch.int32) * -1]
                )
                # Pad each per-group block table to the same wire capacity so
                # the device sees a fixed shape regardless of how many users
                # are active. Keep ``block_tables`` aliased to the (now padded)
                # group-0 view, matching the alias set up where
                # ``block_tables_per_group`` is built.
                block_tables_per_group = [
                    torch.cat(
                        [bt, torch.zeros(batch_pad, bt.shape[1], dtype=bt.dtype)],
                        dim=0,
                    )
                    for bt in block_tables_per_group
                ]
                block_tables = block_tables_per_group[0]
                # Sampling parameters are intentionally NOT padded here. The
                # per-row wire tensors are built below by
                # ``_sampling_params_for_padded_decode``, which takes this
                # build's ``req_indices`` rows and right-pads with fresh
                # defaults. The persistent ``input_batch.sampling`` tail is
                # never read, so there is nothing to default in place.

        row_req_ids = [input_batch.req_ids[i] for i in req_indices]

        tt_sampling_params = slice_tt_sampling_params(sample_params, req_indices)
        if not is_prompt and input_tokens.shape[0] > len(req_indices):
            # Decode inputs are padded to the rank batch size; pad the sampling
            # params to match, right-filling padding rows with neutral defaults.
            tt_sampling_params = self._sampling_params_for_padded_decode(
                sample_params, req_indices, input_tokens.shape[0]
            )
        if not is_prompt:
            tt_sampling_params = self._ss_with_rules(tt_sampling_params, row_req_ids)

        if self.model_config.is_multimodal_model and is_prompt:
            multi_modal_kwargs = self._gather_multi_modal_inputs(
                req_indices=req_indices
            )
        else:
            multi_modal_kwargs = {}

        # If we're not using structured outputs, grammar_bitmask is None.
        bitmask = grammar_output.grammar_bitmask if grammar_output is not None else None
        has_structured = has_structured_outputs(
            self.requests, scheduler_output, bitmask
        )
        if bitmask is not None:
            # Using torch tensor instead of numpy array for consistency
            # because we need it as tensor for gather.
            bitmask = torch.from_numpy(bitmask)
            # unpadded for prefill, padded for decode
            batch_length = input_tokens.shape[0]
            # `structured_output_request_ids` comes from GrammarOutput as a list
            # of request IDs (bitmask rows are in this order). TT does not support
            # speculative decoding in this path, so we assume a single bitmask row
            # per request.
            structured_output_request_ids = (
                grammar_output.structured_output_request_ids
                if grammar_output is not None
                else []
            )
            bitmask = reorder_grammar_bitmask_for_tt_batch(
                bitmask=bitmask,
                structured_output_request_ids=structured_output_request_ids,
                row_req_ids=row_req_ids,
                batch_length=batch_length,
            )

        perform_device_sampling = self.check_perform_device_sampling(
            is_decode=not is_prompt,
            has_structured_outputs=has_structured,
        )
        if intermediate_prefill_mask is not None and intermediate_prefill_mask.any():
            # Device sampling advances device RNG state for every row it reads,
            # which an intermediate chunk must not do. Host sampling can hand
            # those rows a generator clone instead.
            perform_device_sampling = False

        # Populate prompt_tokens and output_tokens if penalties are needed
        # (decode only).
        prompt_tokens = None
        output_tokens = None
        if (not input_batch.no_penalties) and not is_prompt:
            # Restrict to this build's requests. For lane builds ``req_indices``
            # selects one lane's rows out of the merged batch; passing them
            # keeps penalty history attributed to the right requests instead of
            # the merged batch's leading rows. Non-lane builds pass
            # ``range(num_reqs)``, so this is a no-op there.
            prompt_tokens = input_batch.make_prompt_token_ids_tensor(req_indices)
            output_tokens = input_batch.make_output_token_ids_tensor(req_indices)

            # Pad to the persistent batch capacity. A lane build carries only
            # its own lane's rows, so padding to the global capacity there would
            # over-send.
            if (
                self.tt_data_parallel_size == 1
                and prompt_tokens.shape[0] < input_batch.max_num_reqs
            ):
                batch_pad = input_batch.max_num_reqs - prompt_tokens.shape[0]
                prompt_tokens = torch.cat(
                    [
                        prompt_tokens,
                        torch.full(
                            (batch_pad, prompt_tokens.shape[1]), -1, dtype=torch.int32
                        ),
                    ]
                )
                output_tokens = torch.cat(
                    [
                        output_tokens,
                        torch.full(
                            (batch_pad, output_tokens.shape[1]), -1, dtype=torch.int32
                        ),
                    ]
                )

        # Build host-only sampling params from input_batch. The host sampler
        # interprets every per-request key/index as a row in the batch it is
        # handed, so each of these must be reindexed to this build's rows
        # (lane-local 0..num_reqs-1). ``req_indices`` is ``range(num_reqs)`` for
        # non-lane builds, so the remaps below are the identity there and only
        # do real work for lane builds.
        allowed_token_ids_mask = None
        if (
            not input_batch.no_allowed_token_ids
            and input_batch.sampling.allowed_token_ids_mask is not None
        ):
            # Gather already reindexes to lane-local rows.
            allowed_token_ids_mask = input_batch.sampling.allowed_token_ids_mask[
                req_indices
            ].clone()

        # Re-key the bad-words dict (req_index -> token id lists) to lane-local
        # rows. ``condense`` keeps the source keys aligned with active rows.
        src_bad_words = input_batch.sampling.bad_words_token_ids
        bad_words_token_ids = {
            local: src_bad_words[g]
            for local, g in enumerate(req_indices)
            if g in src_bad_words
        }

        # Builtin/custom logits processors hold per-row state over the whole
        # local batch, so the host sampler reuses them as-is.
        logitsprocs = input_batch.sampling.logitsprocs

        generators: dict[int, torch.Generator] = {}
        if not perform_device_sampling:
            generators = self._build_host_generators(
                input_batch, req_indices, intermediate_prefill_mask
            )
            # NOTE: Our sampling paths are different between host and device.
            # Whether a request is sampled on device or host
            # depends also on other requests in the batch.
            # This means sampling is not perfectly deterministic
            # whenever device sampling is enabled.

        block_tables_per_group = [bt.contiguous() for bt in block_tables_per_group]
        block_tables = block_tables_per_group[0]
        # State follows the request, not the row (``self._req_state_slot``), which
        # subsumes the batch's condense-move remap.
        input_batch.reset_slot_remap()
        prefill_empty_slots = None
        slot_remap = None
        if is_prompt:
            prefill_empty_slots = self._alloc_prefill_state_slots(row_req_ids)
        else:
            # Advances the ownership map to the post-gather layout, so the returned
            # remap has to reach the device: dropping it would leave the map claiming
            # a move that never happened.
            slot_remap = self._decode_state_slot_remap(row_req_ids)
            if getattr(self, "_mtp_batch", False):
                # QWEN36_MTP_BATCH_TRACE: decode row i serves row_req_ids[i] (post-remap layout, the
                # model's slot space). The model ignores it unless the trace is on.
                set_ids = getattr(getattr(self, "model", None), "set_mtp_row_req_ids", None)
                if callable(set_ids):
                    set_ids(list(row_req_ids))

        return TTModelInput(
            input_tokens=input_tokens,
            input_positions=input_positions,
            prompt_lens=prompt_lens,
            block_tables=block_tables,
            block_tables_per_group=block_tables_per_group,
            block_tables_per_layer=self._block_tables_per_layer(block_tables_per_group),
            unpadded_batch_size=num_reqs,
            row_req_ids=row_req_ids,
            tt_sampling_params=tt_sampling_params,
            multi_modal_kwargs=multi_modal_kwargs,
            perform_device_sampling=perform_device_sampling,
            grammar_bitmask=[bitmask],  # wrap to match DP case
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            decode_layout_changed=decode_layout_changed,
            slot_remap=slot_remap,
            # Host-only sampling params - wrapped in lists for DP compatibility
            allowed_token_ids_mask_list=[allowed_token_ids_mask],
            bad_words_token_ids_list=[bad_words_token_ids],
            max_num_logprobs=[input_batch.max_num_logprobs],
            logitsprocs_list=[logitsprocs],
            generators_list=[generators],
            # Destination state slot per row. Without it a stateful model falls
            # back to ``range(N)`` and a prefill overwrites a decoding request's
            # state. Stateless models ignore it.
            prefill_empty_slots=prefill_empty_slots,
            intermediate_prefill_mask=intermediate_prefill_mask,
        )

    def build_model_input(
        self,
        scheduler_output: SchedulerOutput,
        grammar_output: GrammarOutput | None,
    ) -> TTModelInput | None:
        """
        Update internal state with the scheduler output and build
        TTModelInput without executing the model.
        Returns None if there is no scheduled work in this step.

        For data parallel, this function is called by each DP rank to build
        TTModelInput from it's own scheduler output.
        """
        # Update scheduler-owned state before accepting any older async result.
        # Reject late results for request IDs already reported finished. The
        # result that finished the request was accepted earlier. Ordinary
        # preemption or resume keeps a completed token valid for replay. Only a
        # forced prefix-cache reset marks an in-flight result for discard.
        self._update_states(scheduler_output)
        if (
            self.async_decode.decode_input_update_contract_version() < 1
            and self._decode_layout_changed_since_last_decode
        ):
            # Preserve the legacy path's drain point: version-0 adapters still
            # own reload policy and receive reset_batch after batch mutation.
            self.async_decode.wait_for_all_pending_async_steps()
        self.async_decode.apply_ready_completed_decode_steps(
            suppress_output_req_ids=self.async_decode.suppressed_output_req_ids(
                scheduler_output
            ),
            forced_reset_discard_counts=get_tt_forced_reset_discard_counts(
                scheduler_output
            ),
        )
        if not scheduler_output.total_num_scheduled_tokens:
            return None

        # Prepare model inputs only
        model_input = self._prepare_model_inputs(scheduler_output, grammar_output)
        return model_input

    # All lane-specific input/output shaping lives in ``TTLaneInputBatch``
    # (``apply_step_plan`` / ``build_model_input`` / ``extract_output``) and the
    # merge/redistribute in ``TTLaneCoordinator``; this orchestration only wires
    # the device submission, async decode, and deferred state application -- the
    # genuinely runner/model-owned parts.

    @torch.no_grad()
    def _execute_lane_step(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        """Run the device forward for one merged lane-DP step.

        Invoked by ``execute_model`` when the lane scheduler attached a step
        plan. Returns ``None`` after enqueuing the lane sampler (the grammar
        bitmask is applied later in ``sample_tokens``); returns
        ``EMPTY_MODEL_RUNNER_OUTPUT`` only when there is nothing scheduled.
        """
        plan = get_tt_step_plan(scheduler_output)
        assert plan is not None, "lane step requires a scheduler-attached plan"

        # Lane-DP lays requests out at sparse stable slots. Request-specific
        # RoPE (mrope/vision models) instead assumes front-packed request rows,
        # so the two are incompatible until the RoPE delta mapping is made
        # slot-aware. No lane-DP model needs it.
        if self.request_specific_rope:
            raise NotImplementedError(
                "lane-DP does not support request-specific RoPE "
                "(mrope/vision models) yet"
            )

        lane_batch = self.lane_batch
        steady_decode_candidate = (
            self.async_decode.can_attempt_steady_lane_decode_from_scheduler(
                scheduler_output,
                decode_layout_changed=plan.decode_layout_changed,
            )
        )
        if self.async_decode.must_drain_pending_async_steps(
            steady_decode_candidate, scheduler_output
        ):
            self.async_decode.wait_for_all_pending_async_steps()

        layout_changed = lane_batch.apply_step_plan(
            scheduler_output, plan, self.requests, self.encoder_cache
        )
        assert layout_changed == plan.decode_layout_changed, (
            "lane scheduler and runner disagreed about decode layout change: "
            f"plan={plan.decode_layout_changed}, applied={layout_changed}"
        )
        if layout_changed:
            self._decode_layout_changed_since_last_decode = True
            if self.async_decode.decode_input_update_contract_version() < 1:
                self.async_decode.wait_for_all_pending_async_steps()
        self.async_decode.apply_ready_completed_decode_steps(
            suppress_output_req_ids=self.async_decode.suppressed_output_req_ids(
                scheduler_output
            ),
            forced_reset_discard_counts=get_tt_forced_reset_discard_counts(
                scheduler_output
            ),
        )

        if not scheduler_output.total_num_scheduled_tokens:
            return EMPTY_MODEL_RUNNER_OUTPUT
        scheduled_rows = list(plan.scheduled_rows)
        if not scheduled_rows:
            # Tokens were scheduled but no slot mapped to them; the engine still
            # calls sample_tokens, so enqueue an empty result to keep the
            # forward/sample calls balanced.
            self._pending_samples.append(lambda _grammar: EMPTY_MODEL_RUNNER_OUTPUT)
            return None

        # Grammar is applied at sample time, so the forward builds without it.
        model_input = lane_batch.build_model_input(self, scheduler_output, None, plan)
        if plan.is_decode:
            # ``slot_grammar_bitmask`` reorders against the full decode capacity.
            lane_total = plan.capacity
            if self.async_decode_scheduling:
                req_ids = [self.lane_batch.req_ids[row] for row in scheduled_rows]
                context = self.async_decode.capture_submitted_step_context(req_ids)
                wrapper = self.async_decode.submit_async_lane_decode(
                    model_input, context, scheduled_rows
                )
                self._pending_samples.append(
                    partial(
                        self._finish_async_decode,
                        wrapper=wrapper,
                        model_input=model_input,
                        lane_total=lane_total,
                    )
                )
                return None
            submission = self.async_decode.submit_decode(
                model_input, read_from_device=True, async_read=False
            )
            finalized = self.async_decode.finalize_decode(submission)
            assert finalized is not None
            tt_out = finalized.tt_out
            tt_log_probs = finalized.tt_log_probs
            is_decode = True
        else:
            # Prefill reorders against the per-lane request capacity.
            lane_total = lane_batch.max_num_reqs
            tt_out = self.submit_prefill(model_input, model_input.unpadded_batch_size)
            tt_log_probs = None
            assert isinstance(
                model_input.tt_sampling_params.enable_log_probs, torch.Tensor
            )
            if (
                model_input.perform_device_sampling
                and model_input.tt_sampling_params.enable_log_probs.any()
            ):
                assert isinstance(tt_out, tuple) and len(tt_out) == 2
                tt_out, tt_log_probs = tt_out
            elif isinstance(tt_out, tuple):
                tt_out, _ = tt_out
            is_decode = False

        # Forward done; defer the lane sampling tail to ``sample_tokens``. The
        # step runs synchronously, so the lane batch layout is stable between
        # this enqueue and the deferred sample.
        self._pending_samples.append(
            partial(
                self._finish_lane_sync,
                tt_out=tt_out,
                tt_log_probs=tt_log_probs,
                model_input=model_input,
                scheduled_rows=scheduled_rows,
                is_decode=is_decode,
                lane_total=lane_total,
            )
        )
        return None

    def _finish_lane_sync(
        self,
        grammar_output: GrammarOutput | None,
        *,
        tt_out: Any,
        tt_log_probs: Any,
        model_input: TTModelInput,
        scheduled_rows: list[int],
        is_decode: bool,
        lane_total: int,
    ) -> ModelRunnerOutput:
        """Sample and build the runner output for a deferred lane forward."""
        model_input = self._apply_grammar_to_input(
            model_input, grammar_output, lane_total=lane_total
        )
        sampled, logprobs = self.lane_batch.extract_output(
            self, tt_out, tt_log_probs, model_input, scheduled_rows, is_decode=is_decode
        )
        # ``scheduled_rows`` are persistent slots; their req_ids in row order are
        # the canonical merged output order.
        req_ids = [self.lane_batch.req_ids[row] for row in scheduled_rows]

        if not is_decode and model_input.prompt_lens is not None:
            lane_batch = self.lane_batch
            prompt_lens = np.asarray(model_input.prompt_lens)
            num_tokens = np.array(
                [lane_batch.num_tokens[row] for row in scheduled_rows],
                dtype=np.int64,
            )
            intermediate_mask = prompt_lens < num_tokens
            if intermediate_mask.any():
                return self._build_chunked_prefill_output(
                    req_ids=req_ids,
                    sampled_token_ids=sampled,
                    logprobs=logprobs,
                    intermediate_mask=intermediate_mask,
                    defer_state_apply=TTModelRunner._uses_async_scheduler(self),
                )

        if TTModelRunner._uses_async_scheduler(self):
            return self.defer_state_apply_and_build_runner_output(
                sampled, logprobs, req_ids=req_ids
            )
        return self.apply_and_build_runner_output(sampled, logprobs, req_ids=req_ids)

    @torch.no_grad()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        """Run this rank's front-packed or lane-DP device forward.

        Returns ``None`` after enqueuing a pending sampler; the engine computes
        the grammar bitmask while the forward runs and then calls
        ``sample_tokens``. Returns ``EMPTY_MODEL_RUNNER_OUTPUT`` only when
        nothing was scheduled (no sampler is enqueued). Standard multi-process
        DP reaches this entrypoint once per rank, each over its own mesh.
        """
        _stall_arm()
        try:
            return self._execute_model_stall_guarded(scheduler_output)
        finally:
            _stall_disarm()

    def _prefix_step_start(self):
        """QWEN36_PREFIX_CKPT_DEFER / QWEN36_KV_TIER_STORE_DEFER: the previous step's staged GDN checkpoints are read
        back and completed, then its queued host-tier stores run -- before this step's consume() (invalidations),
        prepare() (hits) and tier loads, the same order the in-step path had."""
        pend = getattr(self, "_ckpt_deferred", None)
        store = getattr(self, "_kv_store_deferred", False)
        if pend is None and not store:
            return
        t0 = time.monotonic()
        t1 = t0
        if pend is not None:
            self._ckpt_deferred = None
            plans, snapshots, mids = pend
            snapshots = self.model.prefix_ckpt_resolve(snapshots)
            if mids:
                keys = list(mids)
                mids = dict(zip(keys, self.model.prefix_ckpt_resolve([mids[k] for k in keys])))
            self._qwen_prefix_cache.complete(plans, snapshots, mids=mids)
            t1 = time.monotonic()
        if store:
            self._kv_store_deferred = False
            self._kv_tier.run()
        if _PREFILL_HOST_TIMING:
            logger.info(f"QWEN36_PREFIX_STEP_START deferred: ckpt_ms={(t1 - t0) * 1e3:.2f} "
                        f"ckpt_slots={0 if pend is None else sum(_is_staged(x) for x in pend[1]) + sum(_is_staged(x) for x in (pend[2] or {}).values())} "
                        f"store_ms={(time.monotonic() - t1) * 1e3:.2f}")

    def _execute_model_stall_guarded(self, scheduler_output):
        if _PREFILL_HOST_TIMING:
            self._pht_prelude = {"entry_mono": time.monotonic()}
        self._prefix_step_start()
        if _PREFILL_HOST_TIMING:
            self._pht_prelude["prefix_ready_mono"] = time.monotonic()
        if getattr(self, "_qwen_prefix_cache", None) is not None:
            self._qwen_prefix_plans = []
            self._qwen_prefix_cache.consume(scheduler_output)
            if get_tt_step_plan(scheduler_output) is not None:
                raise RuntimeError("Qwen prefix cache does not support lane scheduling")
        if getattr(self, "_kv_tier", None) is not None:
            return self._execute_model_kv_tier(scheduler_output)
        return self._execute_model_inner(scheduler_output)

    def _execute_model_kv_tier(self, scheduler_output):
        """QWEN36_KV_HOST_TIER: loads before the forward; this step's stores right after a prefill forward (inside
        _forward_with_model_input, once the step's GDN checkpoints exist), else after the step."""
        self._kv_tier_begin(scheduler_output)
        # A prefill forward flushes this step's stores itself, right after its GDN checkpoints are taken (the stores
        # of a GDN chunk need them). Anything still pending afterwards (a decode or empty step) is flushed below:
        # those jobs are of chunks computed in earlier steps.
        self._kv_tier_after_forward = True
        out = self._execute_model_inner(scheduler_output)
        if self._kv_tier_after_forward:
            self._kv_tier_stores()
            self._kv_tier_after_forward = False
        kco = self._kv_tier_end()
        if out is None:
            self._kv_tier_outputs.append(kco)
            return None
        return self._attach_kco(out, kco)

    def _execute_model_inner(self, scheduler_output):

        # Single-process lane-DP: the lane scheduler attaches a per-step plan to
        # the scheduler output. When present, the step runs over the merged lane
        # batch (``TTLaneInputBatch`` owns all the lane-specific input/output
        # shaping); the generic path below stays lane-agnostic.
        if get_tt_step_plan(scheduler_output) is not None:
            return self._execute_lane_step(scheduler_output)

        # Decide whether the next build can remain one step host-stale before
        # mutating the persistent batch. On a transition, finalize pending work
        # now but defer applying it until ``build_model_input`` has processed
        # lifecycle events and the forced-reset discard boundary.
        steady_decode_candidate = (
            self.async_decode.can_attempt_steady_decode_from_scheduler(scheduler_output)
        )
        if self.async_decode.must_drain_pending_async_steps(
            steady_decode_candidate, scheduler_output
        ):
            self.async_decode.wait_for_all_pending_async_steps()

        # QWEN36_PREFILL_HOST_TIMING (diagnostic, host clocks only): runner-side marks of a prefill step on
        # CLOCK_MONOTONIC, the clock bench/serving-bench.py stamps its streams with on the same host.
        _pht_t0 = time.monotonic() if _PREFILL_HOST_TIMING else None
        # Grammar is applied at sample time, so the forward builds without it.
        model_input = self.build_model_input(scheduler_output, None)
        if model_input is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        if getattr(self, "_qwen_prefix_cache", None) is not None:
            model_input = self._prepare_qwen_prefix(model_input)

        is_decode = model_input.prompt_lens is None
        if _pht_t0 is not None and not is_decode:
            self._pht_prelude["rids"] = list(model_input.row_req_ids or [])
        if getattr(self, "_mtp_lag", None) is not None and not is_decode:
            # QWEN36_MTP_ASYNC: this step's output replaces the lag book (prefill emits no extras).
            self._mtp_lag.clear()
        if self.async_decode_scheduling and is_decode and not getattr(self, "_mtp_async", False):
            steady_decode_fast_path = self.async_decode.can_use_steady_decode_fast_path(
                model_input
            )
            wrapper = self.async_decode.submit_async_decode(
                model_input,
                steady_decode_fast_path=steady_decode_fast_path,
            )
            self._pending_samples.append(
                partial(
                    self._finish_async_decode,
                    wrapper=wrapper,
                    model_input=model_input,
                    lane_total=None,
                )
            )
            return None

        # Synchronous path (prefill, or decode without async scheduling): run
        # the forward now and defer sampling to ``sample_tokens``.
        _pht_t1 = time.monotonic() if _pht_t0 is not None else None
        fwd = self._forward_with_model_input(model_input)
        if _pht_t0 is not None and not is_decode:
            self._pht_prefill = (_pht_t0, _pht_t1, time.monotonic(), [] if model_input.prompt_lens is None else [int(x) for x in model_input.prompt_lens])
        self._pending_samples.append(partial(self._finish_front_packed_sync, fwd=fwd))
        return None

    def _reorder_grammar_bitmask(
        self,
        grammar_output: GrammarOutput | None,
        model_input: TTModelInput,
        *,
        lane_total: int | None,
    ) -> torch.Tensor | None:
        """Reorder a scheduler grammar bitmask into TT batch layout, or ``None``."""
        if grammar_output is None or grammar_output.grammar_bitmask is None:
            return None

        if lane_total is not None:
            return self.lane_batch.slot_grammar_bitmask(grammar_output, lane_total)

        assert model_input.row_req_ids is not None

        bitmask = torch.from_numpy(grammar_output.grammar_bitmask)
        return reorder_grammar_bitmask_for_tt_batch(
            bitmask=bitmask,
            structured_output_request_ids=grammar_output.structured_output_request_ids,
            row_req_ids=model_input.row_req_ids,
            batch_length=model_input.input_tokens.shape[0],
        )

    def _apply_grammar_to_input(
        self,
        model_input: TTModelInput,
        grammar_output: GrammarOutput | None,
        *,
        lane_total: int | None,
    ) -> TTModelInput:
        """Return ``model_input`` with the sample-time grammar bitmask attached."""
        bitmask = self._reorder_grammar_bitmask(
            grammar_output, model_input, lane_total=lane_total
        )
        if bitmask is None:
            return model_input
        return replace(model_input, grammar_bitmask=[bitmask])

    def _finish_async_decode(
        self,
        grammar_output: GrammarOutput | None,
        *,
        wrapper: AsyncTTModelRunnerOutput,
        model_input: TTModelInput,
        lane_total: int | None,
    ) -> AsyncTTModelRunnerOutput:
        """Attach the sample-time grammar bitmask to a deferred async decode.

        The reorder happens here on the engine thread (layout still matches the
        forward); the wrapper applies the bitmask when its read completes.
        """
        bitmask = self._reorder_grammar_bitmask(
            grammar_output, model_input, lane_total=lane_total
        )
        if bitmask is not None:
            wrapper.set_grammar_bitmask(bitmask)
        return wrapper

    def _finish_front_packed_sync(
        self, grammar_output: GrammarOutput | None, *, fwd: _SyncForward | None
    ) -> ModelRunnerOutput:
        """Sample and build output for a deferred front-packed forward."""
        _pht = getattr(self, "_pht_prefill", None) if fwd is not None and not fwd.is_decode else None
        if _pht is not None:
            self._pht_prefill = None
            _pht_s0 = time.monotonic()
            _pht_parts = {}
            self._pht_sample_parts = _pht_parts
            try:
                out = self._finish_front_packed_sync_body(grammar_output, fwd=fwd)
            finally:
                # Never retain a prefill timer across a decode or a failed sample.
                self._pht_sample_parts = None
            t0, t1, t2, lens = _pht
            t4 = time.monotonic()
            logger.info(
                "QWEN36_PREFILL_HOST_TIMING runner: exec0_mono=%.6f out_mono=%.6f build_ms=%.2f fwd_ms=%.2f "
                "to_sample_ms=%.2f sample_ms=%.2f users=%d lens=%s split=%s prelude=%s",
                t0, t4, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (_pht_s0 - t2) * 1e3, (t4 - _pht_s0) * 1e3,
                len(lens), [int(x) for x in lens],
                {k: round(v, 2) for k, v in (getattr(self, "_pht_fwd_split", None) or {}).items()},
                getattr(self, "_pht_prelude", None),
            )
            logger.info(
                "QWEN36_PREFILL_SAMPLE_TIMING runner: exec0_mono=%.6f out_mono=%.6f "
                "total_ms=%.2f get_output_ms=%.2f host_sampler_ms=%.2f host_sampler_calls=%d",
                t0, t4, (t4 - _pht_s0) * 1e3, _pht_parts.get("get_output_ms", 0.0),
                _pht_parts.get("host_sampler_ms", 0.0), _pht_parts.get("host_sampler_calls", 0),
            )
            self._pht_fwd_split = None
            return out
        return self._finish_front_packed_sync_body(grammar_output, fwd=fwd)

    def _finish_front_packed_sync_body(
        self, grammar_output: GrammarOutput | None, *, fwd: _SyncForward | None
    ) -> ModelRunnerOutput:
        if fwd is None:
            return self.apply_and_build_runner_output(
                torch.tensor([], dtype=torch.int32), None
            )
        fwd = replace(
            fwd,
            model_input=self._apply_grammar_to_input(
                fwd.model_input, grammar_output, lane_total=None
            ),
        )
        sampled_token_ids_per_dp, logprobs_per_dp = self._sample_sync_forward(fwd)
        sampled_token_ids = sampled_token_ids_per_dp[0]
        logprobs_tensors = logprobs_per_dp[0] if logprobs_per_dp else None
        logprobs = logprobs_tensors.tolists() if logprobs_tensors else None

        row_req_ids = fwd.model_input.row_req_ids

        assert row_req_ids is not None

        is_prefill = not fwd.is_decode and fwd.model_input.prompt_lens is not None

        if is_prefill:
            intermediate_mask = fwd.model_input.intermediate_prefill_mask

            assert intermediate_mask is not None
            if intermediate_mask.any():
                return self._build_chunked_prefill_output(
                    req_ids=row_req_ids,
                    sampled_token_ids=sampled_token_ids,
                    logprobs=logprobs,
                    intermediate_mask=intermediate_mask.numpy(),
                    defer_state_apply=TTModelRunner._uses_async_scheduler(self),
                )

        if fwd.is_decode and getattr(self, "_mtp_batch", False):
            take = getattr(self.model, "take_mtp_extra_tokens", None)
            extras = take() if callable(take) else None
            if extras is not None:
                return self._apply_and_build_mtp_output(sampled_token_ids, extras, logprobs)
            if getattr(self, "_mtp_lag", None) is not None:
                self._mtp_lag.clear()  # a plain decode step: one token per row, nothing unreported

        if TTModelRunner._uses_async_scheduler(self):
            return self.defer_state_apply_and_build_runner_output(
                sampled_token_ids,
                logprobs,
                req_ids=(
                    row_req_ids
                    if is_prefill
                    else list(self.input_batch.req_ids[: self.input_batch.num_reqs])
                ),
            )
        return self.apply_and_build_runner_output(
            sampled_token_ids,
            logprobs,
            # Only a prefill build can filter rows. Decode rows are the front-packed
            # batch rows, so it keeps the vectorized state write.
            req_ids=row_req_ids if is_prefill else None,
        )

    def _apply_and_build_mtp_output(
        self,
        sampled_token_ids: torch.Tensor,
        extras: list,
        logprobs: LogprobsLists | None,
    ) -> ModelRunnerOutput:
        """QWEN36_MTP_BATCH: row i emits its sampled (verify row 0) token followed by extras[i],
        the accepted drafts. Mirrors the non-captured path of _apply_sampled_tokens_to_state and
        _build_runner_output with a ragged width; the patched scheduler advances
        num_computed_tokens by the extra count (platform.install_mtp_batch_scheduler_patch)."""
        if logprobs is not None:
            raise RuntimeError("QWEN36_MTP_BATCH speculative step carried logprobs (device argmax only)")
        num_reqs = self.input_batch.num_reqs
        sampled = _coerce_output_block(sampled_token_ids, num_reqs, 1).numpy()
        max_model_len = self.model_config.max_model_len
        req_ids = list(self.input_batch.req_ids[:num_reqs])
        blocks: list[list[int]] = []
        for i in range(num_reqs):
            blk = [int(sampled[i][0])] + [int(t) for t in extras[i]]
            start = int(self.input_batch.num_tokens[i])
            end = min(start + len(blk), max_model_len)
            blk = blk[: max(0, end - start)]
            if blk:
                self.input_batch.token_ids_cpu[i, start : start + len(blk)] = blk
                output_token_ids = self.input_batch.req_output_token_ids[i]
                assert output_token_ids is not None
                output_token_ids.extend(blk)
            self.input_batch.num_tokens[i] = start + len(blk)
            blocks.append(blk)
        if getattr(self, "_mtp_lag", None) is not None:
            # QWEN36_MTP_ASYNC: the next step's scheduler output is built before this one is processed.
            self._mtp_lag.record({rid: len(b) - 1 for rid, b in zip(req_ids, blocks) if len(b) > 1})
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: idx for idx, req_id in enumerate(req_ids)},
            sampled_token_ids=blocks,
            logprobs=None,
            prompt_logprobs_dict=dict.fromkeys(req_ids, None),
            pooler_output=[],
        )

    def _build_chunked_prefill_output(
        self,
        req_ids: list[str],
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None,
        intermediate_mask: np.ndarray,
        req_id_to_index: dict[str, int] | None = None,
        defer_state_apply: bool = False,
    ) -> ModelRunnerOutput:
        """Build a prefill output with intermediate rows suppressed.

        A request mid-prompt gets ``[]`` so the engine advances its computed
        tokens without appending output. Only final rows emit a token and reach
        runner state.
        """
        assert self._output_tokens_per_step == 1, (
            "Chunked-prefill output suppression assumes one sampled token per "
            "request; block-output models must disable chunked prefill"
        )
        emit_mask = np.asarray(
            [not bool(intermediate_mask[i]) for i in range(len(req_ids))],
            dtype=bool,
        )
        final_idx_np = np.where(emit_mask)[0]
        final_tokens = None
        final_req_ids: list[str] = []
        if final_idx_np.shape[0] > 0:
            final_idx_tensor = torch.from_numpy(final_idx_np.astype(np.int64))
            final_tokens = sampled_token_ids[final_idx_tensor]
            final_req_ids = [req_ids[int(i)] for i in final_idx_np]
            if not defer_state_apply:
                self._apply_sampled_tokens_to_state(final_tokens, req_ids=final_req_ids)

        num_reqs = len(req_ids)
        sampled_token_ids_np = sampled_token_ids.view(num_reqs).numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)
        sampled_token_id_lists = [
            [int(sampled_token_ids_np[i])] if emit_mask[i] else []
            for i in range(num_reqs)
        ]

        runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=(
                dict(req_id_to_index)
                if req_id_to_index is not None
                else {req_id: idx for idx, req_id in enumerate(req_ids)}
            ),
            sampled_token_ids=sampled_token_id_lists,
            logprobs=logprobs,
            prompt_logprobs_dict=dict.fromkeys(req_ids, None),
            pooler_output=[],
        )
        if defer_state_apply and final_tokens is not None:
            self._enqueue_deferred_state_apply(
                final_tokens, final_req_ids, runner_output
            )
        return runner_output

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput | None:
        """Sample the forward deferred by a preceding ``execute_model``.

        Pops the oldest pending forward (FIFO, matching the engine's
        oldest-first finalization), applies the now-ready grammar bitmask, and
        produces its output (or an async wrapper for overlapped decode). The
        engine calls this exactly once per ``execute_model`` that returned
        ``None``.

        If the preceding ``execute_model`` failed it enqueued no pending
        forward, so return ``None`` instead of raising ``IndexError`` on an
        empty deque. The engine treats ``None`` here as "the original
        execute_model failed" and re-raises that real exception (see
        ``EngineCore``'s ``if model_output is None`` path), so the true cause
        surfaces instead of being masked by the empty-popleft error.
        """
        if not self._pending_samples:
            return None
        finish = self._pending_samples.popleft()
        _stall_arm()
        try:
            out = finish(grammar_output)
        finally:
            _stall_disarm()
        if getattr(self, "_kv_tier", None) is not None:
            out = self._attach_kco(out, self._kv_tier_outputs.popleft())
        return out

    def _hsw_refuse(self, check: str, topk_max: int = 0, detail: str = "") -> bool:
        """QWEN36_HOST_SAMPLE_WHY: report a decode step's refusal of device sampling (host_sample_why.py),
        then refuse (False). One attribute test when the flag is off."""
        hsw = getattr(self, "_hsw", None)
        if hsw is not None:
            try:
                ib = self.input_batch
                n = int(ib.num_reqs)
                rows = []
                for rid in ib.req_ids[:n]:
                    st = self.requests.get(rid) if rid is not None else None
                    rows.append((rid, getattr(st, "sampling_params", None)))
                hsw.note(check, rows, topk_max=int(topk_max or 0), detail=detail)
            except Exception as e:  # noqa: BLE001 - a diagnostic must never fail the step
                logger.warning("QWEN36_HOST_SAMPLE_WHY: could not report check=%s: %r", check, e)
        return False

    def check_perform_device_sampling(
        self, is_decode: bool, has_structured_outputs: bool
    ) -> bool:
        want_device_sampling = self.sample_on_device_mode == "all" or (
            self.sample_on_device_mode == "decode_only" and is_decode
        )
        if not want_device_sampling:
            return False

        # Greedy-only device samplers (Qwen3.6 on the 1x2 mesh: a per-shard argmax,
        # QWEN36_DEVICE_ARGMAX) can only take a step in which EVERY resident row is
        # greedy. The decision is batch-wide, so one temperature>0 row sends the
        # whole step to host sampling -- the win is lost for that step, never the
        # result.
        if getattr(self.model, "_tt_device_sampling_greedy_only", False) and not self.input_batch.all_greedy:
            return self._hsw_refuse("greedy-only")

        # QWEN36_DEVICE_SAMPLE: the device SAMPLER (a Gumbel-max pick over the TP-sharded
        # vocab) implements the TEMPERATURE, top_k (top_k <= the candidate count) and top_p
        # (a sorted cumulative cut inside the candidates).  The PENALTIES are not applied on
        # device, so a step that asks for them must fall back to the host sampler (which
        # does implement them) -- otherwise the served token would ignore the request's
        # own penalty settings.
        #
        # The decision is PER ROW, not "every row must equal the default": a GREEDY row
        # (temperature == 0) is served by the device sampler exactly (the per-row select
        # flag keeps the greedy ids, byte-identical to today's greedy), whatever its
        # top_k / top_p hold; a SAMPLED row needs the sampler to implement its own top_k /
        # top_p.  Comparing every row against create_default_tensors() (top_k=1) sent
        # every live step to the host sampler, because the live GREEDY rows store top_k=vocab
        # and Qwen's default SAMPLED rows store top_k=20 / top_p=0.95 -- that is the 10x
        # agentic-bench slowdown this lever removes.
        if getattr(self.model, "_tt_device_sampling_sampled_ok", False):
            sp = self.input_batch.sampling
            temp = getattr(sp, "temperature", None)
            top_k = getattr(sp, "top_k", None)
            top_p = getattr(sp, "top_p", None)
            if temp is None or top_k is None or top_p is None:
                return self._hsw_refuse("sampling-tensors")
            try:
                n = int(self.input_batch.num_reqs)
            except Exception:  # noqa: BLE001 - no row count -> be conservative
                return self._hsw_refuse("num-reqs")
            if n <= 0:
                return self._hsw_refuse("num-reqs", detail=f"n={n}")
            temps = temp[:n]
            greedy = temps == 0
            kmax = int(getattr(self.model, "_tt_device_sampling_k", 0) or 0)
            if kmax <= 0:
                return self._hsw_refuse("device-k", detail=f"k={kmax}")
            sampled = ~greedy
            if bool(sampled.any()):
                tk = top_k[:n][sampled]
                tp = top_p[:n][sampled]
                ts = temps[sampled]
                # top_k: <= 0 means no truncation; else 1..the largest top_k the device sampler
                # can apply EXACTLY.  The candidate set is the union of the two shards' per-shard
                # top-K, so it contains the GLOBAL top-k only when k <= the per-shard K (above that
                # the global top-k could put more than K tokens in one shard and that shard's list
                # would miss some of them, so the cut would be over the wrong set).  A row above
                # the bound falls back to the host sampler, which implements top_k exactly.
                tmax = int(getattr(self.model, "_tt_device_sampling_topk_max", 0) or 0)
                if tmax <= 0:
                    return self._hsw_refuse("device-k", detail=f"topk_max={tmax}")
                if not bool(((tk <= 0) | ((tk >= 1) & (tk <= tmax))).all()):
                    return self._hsw_refuse("top_k", topk_max=tmax)
                # top_p: (0, 1]
                if not bool(((tp > 0.0) & (tp <= 1.0)).all()):
                    return self._hsw_refuse("top_p")
                # the temperature: (0, 100] (the device path's cap; a greedy row is T == 0 and is
                # served exactly by the per-row select)
                if not bool(((ts > 0.0) & (ts <= 100.0) & torch.isfinite(ts)).all()):
                    return self._hsw_refuse("temperature")
            # the penalties are not implemented on device: they must be at their defaults
            try:
                defaults = sp.create_default_tensors()
            except Exception:  # noqa: BLE001 - no defaults -> be conservative
                return self._hsw_refuse("penalty", detail="defaults-unreadable")
            for name in ("presence_penalty", "frequency_penalty", "repetition_penalty"):
                vals = getattr(sp, name, None)
                dflt = defaults.get(name)
                if vals is None or dflt is None:
                    continue
                if vals.shape != dflt.shape:
                    return self._hsw_refuse("penalty", detail=f"{name}-shape")
                if not bool((vals[:n] == dflt[:n]).all()):
                    return self._hsw_refuse("penalty")

        # Calculate number of devices per DP rank
        num_devices = self.num_devices // self.tt_data_parallel_size

        # Always host-only sampling params: min_p, bad_words, logit_bias,
        # allowed_token_ids, min_tokens require host sampling.
        input_batch = self.input_batch
        has_always_host_only_sampling_params = (
            not input_batch.no_allowed_token_ids  # allowed_token_ids set
            or input_batch.sampling.bad_words_token_ids  # bad_words set
            or input_batch.sampling.has_active_logitsprocs()  # min_p, logit_bias,
            # min_tokens
            or bool(self.model_config.logits_processors)  # custom logitsprocs
        )
        if has_always_host_only_sampling_params:
            return self._hsw_refuse(
                "host-only-params",
                detail="custom-logitsprocs" if self.model_config.logits_processors else "",
            )

        # Structured outputs are not supported on device yet
        # https://github.com/tenstorrent/vllm/issues/277
        if has_structured_outputs:
            return self._hsw_refuse("structured-output")

        # Logprobs on device require multi-device setups (num_devices in {8,32}).
        # On single device, all logprobs require host sampling.
        # https://github.com/tenstorrent/tt-metal/issues/34077
        #
        # Top-K logprobs (max_lp > 0) are only supported on device by models
        # that set use_topk_logprobs=True (e.g. gpt-oss-120b), which return
        # top-32 logprobs as a (logprobs, indices) tuple. Other models only
        # return the sampled token's logprob, so max_lp > 0 falls back to
        # host sampling to compute full top-N from logits.
        max_lp = input_batch.max_num_logprobs
        if max_lp is not None:
            if num_devices not in (8, 32):
                return self._hsw_refuse("logprobs", detail=f"num_devices={num_devices}")
            if max_lp > 0 and not self.supports_topk_logprobs:
                return self._hsw_refuse("logprobs", detail=f"top_logprobs={max_lp}")

        return True

    def submit_prefill(
        self,
        model_input: TTModelInput,
        batch_size_per_dp: list[int],
    ) -> Any:
        """Submit a prefill step and return the raw TT output.

        Launches TT prefill and returns the raw TT output used by the
        synchronous extraction path.
        """
        kwargs = {
            "tokens": model_input.input_tokens,
            "page_table": model_input.block_tables,
            "kv_cache": self.kv_caches,
            "enable_trace": self.trace_mode in ["all"],
            "prompt_lens": model_input.prompt_lens,
            "start_pos": model_input.input_positions,
        }
        if getattr(self, "_qwen_prefix_cache", None) is not None:
            if getattr(self, "_qwen_prefix_extra", None) is None:
                raise RuntimeError("Qwen prefix prefill step without a prefix plan")
            kwargs.update(self._qwen_prefix_extra)
            kwargs["prefix_cache_states"] = [p.state for p in self._qwen_prefix_plans]
            kwargs["start_pos"] = [int(x) for x in model_input.input_positions]
            kwargs["prompt_lens"] = [int(x) for x in model_input.prompt_lens]
        # Hybrid attention models route per-layer block tables; the
        # runner already expanded ``block_tables_per_group`` into a
        # per-layer list at submission time when the kv_cache_config has
        # multiple groups. Legacy/uniform models leave it as ``None``
        # and never see the kwarg.
        if model_input.block_tables_per_layer is not None:
            kwargs["page_tables_per_layer"] = model_input.block_tables_per_layer
        kwargs.update(model_input.multi_modal_kwargs)
        if model_input.perform_device_sampling:
            sampling_params = model_input.tt_sampling_params
            sampling_param_dict = {
                field.name: (
                    getattr(sampling_params, field.name).tolist()
                    if getattr(sampling_params, field.name) is not None
                    else None
                )
                for field in fields(sampling_params)
            }
            sampling_param_dict["seed"] = [
                None if s == SEED_NONE_SENTINEL else s
                for s in sampling_param_dict["seed"]
            ]
            kwargs["sampling_params"] = type(sampling_params)(**sampling_param_dict)
        # The slots go to the model whenever the build supplied them: a stateful
        # model's ``range(N)`` default clobbers live state, DP=1 included.
        empty_slots = model_input.prefill_empty_slots
        if empty_slots is None and len(batch_size_per_dp) > 1:
            # TODO: the model should only require DP ranks, but passing
            # "global" user ids instead for backwards compatibility.
            stride = self.tt_per_lane_max_num_seqs
            empty_slots = []
            for dp_rank, sz in enumerate(batch_size_per_dp):
                for i in range(int(sz)):
                    empty_slots.append(dp_rank * stride + i)
        if empty_slots is not None:
            kwargs["empty_slots"] = list(empty_slots)

        if self.request_specific_rope:
            tt_out, rope_deltas = self.model.prefill_forward(**kwargs)
            # Store rope_deltas for each prefilled request
            rope_req_ids = (model_input.row_req_ids if getattr(self, "_qwen_prefix_cache", None) is not None
                            else self.input_batch.req_ids)
            for i, req_id in enumerate(rope_req_ids):
                self.requests[req_id].mrope_position_delta = rope_deltas[i].item()
            self.async_decode.note_prefill_submitted()
            return tt_out
        tt_out = self.model.prefill_forward(**kwargs)
        self.async_decode.note_prefill_submitted()
        return tt_out

    def _forward_with_model_input(
        self,
        model_input: TTModelInput,
    ) -> _SyncForward | None:
        """Run the synchronous device forward for a prebuilt model input.

        Submits prefill or decode and finalizes the device read, but does not
        sample. Returns the materialized forward state, or ``None`` when the
        batch is empty (no rows to sample).
        """
        is_decode = model_input.prompt_lens is None

        batch_size_per_dp = model_input.unpadded_batch_size
        if not isinstance(batch_size_per_dp, list):
            batch_size_per_dp = [batch_size_per_dp]
        if not any(bs > 0 for bs in batch_size_per_dp):
            return None

        sampling_params = model_input.tt_sampling_params
        perform_device_sampling = model_input.perform_device_sampling
        tt_log_probs = None

        # Execute model
        _pht_split = {} if (_PREFILL_HOST_TIMING and not is_decode) else None
        _pht_a = time.monotonic() if _pht_split is not None else 0.0
        if not is_decode:
            tt_out = self.submit_prefill(model_input, batch_size_per_dp)
            if _pht_split is not None:
                _pht_split["submit_ms"] = (time.monotonic() - _pht_a) * 1e3
            # Prefill returns the raw model output: an optional
            # ``(tokens/logits, logprobs)`` tuple when device sampling ran.
            # Unpack it here. The decode branch below is already unpacked by
            # ``finalize_decode``, so re-running this would double-unpack and
            # assert on an already-extracted tensor.
            assert isinstance(sampling_params.enable_log_probs, torch.Tensor)
            if perform_device_sampling and sampling_params.enable_log_probs.any():
                assert isinstance(tt_out, tuple) and len(tt_out) == 2
                tt_out, tt_log_probs = tt_out
            elif isinstance(tt_out, tuple):
                tt_out, _ = tt_out
        else:
            submission = self.async_decode.submit_decode(
                model_input, read_from_device=False, async_read=False
            )
            finalized = self.async_decode.finalize_decode(submission)
            assert finalized is not None
            # ``finalize_decode`` already unpacked ``(tt_out, tt_log_probs)``.
            tt_out = finalized.tt_out
            tt_log_probs = finalized.tt_log_probs
            batch_size_per_dp = submission.batch_size_per_dp
            sampling_params = submission.sampling_params
            perform_device_sampling = submission.perform_device_sampling

        if getattr(self, "_qwen_prefix_cache", None) is not None and not is_decode:
            # QWEN36_PREFIX_S12: prefill steps only (decode plans nothing). The prefill forward has returned: each
            # row's B=1 scratch was slot-copied into its decode slot, which is what prefix_cache_snapshot reads.
            slots = model_input.prefill_empty_slots
            if slots is None or len(slots) != len(self._qwen_prefix_plans):
                raise RuntimeError("missing request-owned GDN output slots")
            # READ BACK ONLY THE SLOTS WHOSE CHECKPOINT CAN EVER BE RESUMED FROM.
            # `plan.checkpoint` is set by PrefixCache.prepare for a step ending on a
            # block boundary (or a request's first step, which must seed `live`).
            # Every other decode token used to pay a full 48-layer device->host GDN
            # readback whose result prepare() would reject -- 60.2% of engine-core wall
            # measured by py-spy on 2026-09-16. The order is preserved so complete()
            # can zip these snapshots back onto its filtered plan list.
            wanted = [slot for slot, plan in zip(slots, self._qwen_prefix_plans)
                      if plan.checkpoint]
            _pht_b = time.monotonic()
            snapshots = self.model.prefix_cache_snapshot(wanted)
            if _pht_split is not None:
                _pht_split["snap_ms"] = (time.monotonic() - _pht_b) * 1e3
                _pht_split["snap_slots"] = len(wanted)
            _pht_complete = time.monotonic() if _pht_split is not None else 0.0
            mids = None
            if self._qwen_prefix_cache.onestep:
                mids = self.model.prefix_take_mid_snapshots()  # QWEN36_PREFIX_ONESTEP: taken inside the forward
            pdx = getattr(self, "_pd_export", None)
            if pdx is not None and any(_is_staged(x) for x in snapshots):
                # QWEN36_PD_EXPORT x QWEN36_PREFIX_CKPT_DEFER: after_prefill below ships this step's final GDN
                # checkpoint to the receiver now, so an export process resolves its staged checkpoints in-step (the
                # defer then only covers the ONESTEP mid snapshots).
                if self._pd_ckpt_rows:
                    # QWEN36_PD_EXPORT_CKPT_ROWS: only the export-marked rows' checkpoints are needed now; the other
                    # rows keep the deferred readback (resolved + completed by _prefix_step_start next step).
                    exp_slots = pdx.export_row_slots(self, model_input, list(slots))
                    idx = [k for k, s in enumerate(wanted) if s in exp_slots and _is_staged(snapshots[k])]
                    if idx:
                        res = self.model.prefix_ckpt_resolve([snapshots[k] for k in idx])
                        snapshots = list(snapshots)
                        for k, v in zip(idx, res):
                            snapshots[k] = v
                    self._pd_ckpt_rows_stats["resolved_now"] += len(idx)
                    self._pd_ckpt_rows_stats["deferred"] += sum(1 for x in snapshots if _is_staged(x))
                    _n = self._pd_ckpt_rows_stats["steps"] = self._pd_ckpt_rows_stats.get("steps", 0) + 1
                    if _n in (1, 10, 100) or _n % 1000 == 0:
                        logger.info(f"{_pdx.ENV_CKPT_ROWS} stats: steps={_n} {self._pd_ckpt_rows_stats}")
                else:
                    snapshots = self.model.prefix_ckpt_resolve(snapshots)
            snaps_by_slot = dict(zip(wanted, snapshots)) if pdx is not None else None
            if any(_is_staged(x) for x in snapshots) or any(_is_staged(x) for x in (mids or {}).values()):
                # QWEN36_PREFIX_CKPT_DEFER: staged on device; _prefix_step_start reads + completes them next step.
                if getattr(self, "_ckpt_deferred", None) is not None:
                    raise RuntimeError("QWEN36_PREFIX_CKPT_DEFER: a second prefill forward in one step would drop the "
                                       "pending staged checkpoints")
                self._ckpt_deferred = (list(self._qwen_prefix_plans), snapshots, mids)
            else:
                self._qwen_prefix_cache.complete(self._qwen_prefix_plans, snapshots, mids=mids)
            if _pht_split is not None:
                _pht_split["snapshot_finish_ms"] = (time.monotonic() - _pht_complete) * 1e3
            if getattr(self, "_kv_tier", None) is not None and getattr(self, "_kv_tier_after_forward", False):
                # QWEN36_KV_HOST_TIER: write-through of the chunks this prefill computed, now that their GDN
                # checkpoints exist and before the next step's consume() can invalidate a block.
                if pdx is not None:
                    self._kv_tier.staged_attn.clear()  # only blocks staged AFTER this forward are current
                _pht_c = time.monotonic()
                self._kv_tier_stores()
                self._kv_tier_after_forward = False
                if _pht_split is not None:
                    _pht_split["tier_ms"] = (time.monotonic() - _pht_c) * 1e3
            if pdx is not None:
                # QWEN36_PD_EXPORT: hand this step's finished blocks (and, at a final step, the live GDN state) of
                # export-marked rows to their sender threads.
                _pht_export = time.monotonic() if _pht_split is not None else 0.0
                pdx.after_prefill(self, model_input, list(slots), self._qwen_prefix_plans, snaps_by_slot)
                if _pht_split is not None:
                    _pht_split["export_ms"] = (time.monotonic() - _pht_export) * 1e3
        if getattr(self, "_pd_visual_export", False) and self._kv_tier is None and not is_decode:
            # Visual B1 never resumes a prefix; one complete forward puts its
            # state in slot zero. Exporter ships only requests marked pd_export.
            self._pd_export.after_prefill(self, model_input, [0], None, {})
        if _pht_split is not None:
            self._pht_fwd_split = _pht_split

        return _SyncForward(
            tt_out=tt_out,
            tt_log_probs=tt_log_probs,
            sampling_params=sampling_params,
            model_input=model_input,
            batch_size_per_dp=batch_size_per_dp,
            perform_device_sampling=perform_device_sampling,
            is_decode=is_decode,
        )

    def _sample_sync_forward(
        self, fwd: _SyncForward
    ) -> tuple[list[torch.Tensor], list[LogprobsTensors | None]]:
        """Sample a forward produced by ``_forward_with_model_input``."""
        _pht_parts = getattr(self, "_pht_sample_parts", None)
        _pht_start = time.monotonic() if _pht_parts is not None else None
        out = self._get_output_tokens(
            tt_out=fwd.tt_out,
            tt_log_probs=fwd.tt_log_probs,
            sampling_params=fwd.sampling_params,
            model_input=fwd.model_input,
            batch_size_per_dp=fwd.batch_size_per_dp,
            perform_device_sampling=fwd.perform_device_sampling,
            is_decode=fwd.is_decode,
        )
        if _pht_start is not None:
            _pht_parts["get_output_ms"] = (time.monotonic() - _pht_start) * 1e3
        return out

    def _get_output_tokens(
        self,
        tt_out: torch.Tensor,
        tt_log_probs: torch.Tensor | None,
        sampling_params: TTSamplingParams,
        model_input: TTModelInput,
        batch_size_per_dp: list[int],
        perform_device_sampling: bool,
        is_decode: bool,
    ) -> tuple[list[torch.Tensor], list[LogprobsTensors | None]]:
        """Return sampled tokens per DP rank using concatenated model
        outputs, plus optional logprobs per DP rank.

        If perform_device_sampling is True, tokens are already sampled on
        device. Otherwise, sample on host using host_sampler.

        Args:
            tt_out: Model output (logits or tokens depending on sampling mode)
            tt_log_probs: Optional logprobs from device sampling

        Returns:
            Tuple of (sampled_token_ids_per_dp, logprobs_per_dp).
            Each element in logprobs_per_dp is None if logprobs were not
            requested for that DP rank.
        """
        sampled_token_ids_per_dp: list[torch.Tensor] = []
        logprobs_per_dp: list[LogprobsTensors | None] = []

        start = 0
        for dp_rank, sz in enumerate(batch_size_per_dp):
            if sz <= 0:
                sampled_token_ids_per_dp.append(
                    torch.empty((0, self._output_tokens_per_step), dtype=torch.int32)
                )
                logprobs_per_dp.append(None)
                if is_decode:
                    # Fixed stride segments per DP rank for decode
                    start += self.tt_per_lane_max_num_seqs
                continue

            # Active requests are packed at the front of each rank's segment,
            # so this rank's rows are the contiguous ``[start, start + sz)``
            # range.
            rows = torch.arange(start, start + sz, dtype=torch.long)

            def _take(tensor: torch.Tensor, _rows: torch.Tensor = rows) -> torch.Tensor:
                return tensor[_rows]

            if not perform_device_sampling and self._is_block_output_model:
                raise ValueError(
                    "Block-output step fell back to host sampling; "
                    "host sampling cannot construct a multi-token canvas"
                )

            if (
                not is_decode
                and model_input.intermediate_prefill_mask is not None
                and bool(model_input.intermediate_prefill_mask[rows].all())
            ):
                # Every row is mid-prompt; there is nothing to sample and the
                # placeholders are dropped when the output is built.
                assert self._output_tokens_per_step == 1, (
                    "Intermediate-prefill suppression assumes one sampled token "
                    "per request"
                )
                next_token_ids = torch.zeros(sz, dtype=torch.int32)
                logprobs_per_dp.append(None)
            elif not perform_device_sampling:
                logits = tt_out[rows, -1, :]

                grammar_bitmask = model_input.grammar_bitmask[dp_rank]

                if grammar_bitmask is not None:
                    # match shape of logits, which are now unpadded on batch dim
                    grammar_bitmask = grammar_bitmask[:sz, :]
                    self.apply_grammar_bitmask(logits, grammar_bitmask)

                # Extract sampling params for this DP rank from concatenated
                # tensors.
                assert isinstance(sampling_params.temperature, torch.Tensor)
                assert isinstance(sampling_params.top_k, torch.Tensor)
                assert isinstance(sampling_params.top_p, torch.Tensor)
                assert isinstance(sampling_params.presence_penalty, torch.Tensor)
                assert isinstance(sampling_params.frequency_penalty, torch.Tensor)
                assert isinstance(sampling_params.repetition_penalty, torch.Tensor)
                assert isinstance(sampling_params.seed, torch.Tensor)
                temperature = _take(sampling_params.temperature)
                top_k = _take(sampling_params.top_k)
                top_p = _take(sampling_params.top_p)
                presence_penalty = _take(sampling_params.presence_penalty)
                frequency_penalty = _take(sampling_params.frequency_penalty)
                repetition_penalty = _take(sampling_params.repetition_penalty)

                # Determine if all greedy (temperature == 0.0) or all random
                all_greedy = (temperature == 0.0).all().item()
                all_random = (temperature != 0.0).all().item()

                generators = model_input.generators_list[dp_rank]

                # Determine if penalties are needed
                no_penalties = (
                    (presence_penalty == 0.0).all().item()
                    and (frequency_penalty == 0.0).all().item()
                    and (repetition_penalty == 1.0).all().item()
                )

                # Output history as list[list[int]] (filter TT -1 padding).
                output_token_ids: list[list[int]] = []
                if is_decode and model_input.output_tokens is not None:
                    output_tokens = _take(model_input.output_tokens)
                    for i in range(sz):
                        output_tokens_i = output_tokens[i].tolist()
                        output_token_ids.append(
                            [tok for tok in output_tokens_i if tok != -1]
                        )
                else:
                    output_token_ids = [[] for _ in range(sz)]

                # Prompt tokens for penalties: must be int64 and padded with a
                # valid index (vocab_size), not TT's -1 sentinel.
                prompt_token_ids: torch.Tensor | None = None
                if not no_penalties:
                    if is_decode and model_input.prompt_tokens is not None:
                        prompt_token_ids = _take(model_input.prompt_tokens).to(
                            torch.int64
                        )
                        prompt_token_ids = prompt_token_ids.masked_fill(
                            prompt_token_ids == -1, self.vocab_size
                        )
                    elif not is_decode:
                        prompt_token_ids = model_input.input_tokens[
                            start : start + sz
                        ].to(torch.int64)
                        assert model_input.prompt_lens is not None
                        prompt_lens_t = torch.as_tensor(
                            model_input.prompt_lens[start : start + sz],
                            dtype=torch.int64,
                        )
                        positions = torch.arange(
                            prompt_token_ids.shape[1],
                        ).unsqueeze(0)
                        pad_mask = positions >= prompt_lens_t.unsqueeze(1)
                        prompt_token_ids = prompt_token_ids.masked_fill(
                            pad_mask, self.vocab_size
                        )

                # Get host-only sampling params from model_input
                # (per-rank lists).
                # These are populated for both DP and non-DP cases.
                rank_max_num_logprobs = model_input.max_num_logprobs[dp_rank]
                allowed_token_ids_mask = model_input.allowed_token_ids_mask_list[  # noqa: E501
                    dp_rank
                ]
                if allowed_token_ids_mask is not None:
                    # Slice to actual batch size for this rank
                    allowed_token_ids_mask = allowed_token_ids_mask[:sz]

                bad_words_token_ids = model_input.bad_words_token_ids_list[dp_rank]

                logitsprocs = model_input.logitsprocs_list[dp_rank]
                if logitsprocs is None:
                    logitsprocs = LogitsProcessors()

                # Create SamplingMetadata for this DP rank
                sampling_metadata = SamplingMetadata(
                    temperature=temperature if not all_greedy else None,
                    all_greedy=all_greedy,
                    all_random=all_random,
                    top_p=top_p,
                    top_k=top_k,
                    generators=generators,
                    max_num_logprobs=rank_max_num_logprobs,
                    no_penalties=no_penalties,
                    prompt_token_ids=prompt_token_ids,
                    frequency_penalties=frequency_penalty,
                    presence_penalties=presence_penalty,
                    repetition_penalties=repetition_penalty,
                    output_token_ids=output_token_ids,
                    allowed_token_ids_mask=allowed_token_ids_mask,
                    bad_words_token_ids=bad_words_token_ids,
                    logitsprocs=logitsprocs,
                )

                _pht_parts = getattr(self, "_pht_sample_parts", None) if not is_decode else None
                _pht_start = time.monotonic() if _pht_parts is not None else None
                sampler_output = self.host_sampler(
                    logits=logits,
                    sampling_metadata=sampling_metadata,
                )
                if _pht_start is not None:
                    _pht_parts["host_sampler_ms"] = _pht_parts.get("host_sampler_ms", 0.0) + (
                        time.monotonic() - _pht_start) * 1e3
                    _pht_parts["host_sampler_calls"] = _pht_parts.get("host_sampler_calls", 0) + 1
                next_token_ids = sampler_output.sampled_token_ids
                # Capture logprobs for this DP rank
                logprobs_per_dp.append(sampler_output.logprobs_tensors)
            else:  # sample on device
                assert model_input.grammar_bitmask[dp_rank] is None, (
                    "grammar bitmask is set but device sampling can't apply it"
                )

                next_token_ids = _take(tt_out).reshape(sz, -1)
                if next_token_ids.shape[1] != self._output_tokens_per_step:
                    raise ValueError(
                        "Model output width violates output_tokens_per_step: "
                        f"{next_token_ids.shape[1]} != "
                        f"{self._output_tokens_per_step}"
                    )
                rank_max_num_logprobs = model_input.max_num_logprobs[dp_rank]
                # Extract logprobs if available from device sampling
                # Always tensors - turned into lists only when passing to model
                assert isinstance(sampling_params.enable_log_probs, torch.Tensor)
                rank_enable_lp = _take(sampling_params.enable_log_probs)
                if rank_enable_lp.any():
                    # Sanity check for if we correctly detect
                    # when logprobs are supported.
                    if next_token_ids.shape[1] != 1:
                        raise ValueError(
                            "Device logprobs support one output token per step; "
                            "block-output requests must reject logprobs"
                        )
                    if tt_log_probs is None:
                        raise ValueError(
                            "Model did not return device logprobs for a request "
                            "that enabled them"
                        )
                    logprobs_per_dp.append(
                        build_device_logprobs(
                            tt_log_probs=tt_log_probs,
                            sampled_token_ids=next_token_ids.reshape(sz),
                            rows=rows,
                            max_num_logprobs=rank_max_num_logprobs or 0,
                        )
                    )
                else:
                    logprobs_per_dp.append(None)

            sampled_token_ids_per_dp.append(next_token_ids.reshape(sz, -1))

            if is_decode:
                # Fixed stride segments per DP rank for decode
                start += self.tt_per_lane_max_num_seqs
            else:
                # Prefill packed contiguously
                start += sz

        return sampled_token_ids_per_dp, logprobs_per_dp

    def apply_grammar_bitmask(
        self, logits: torch.Tensor, grammar_bitmask: torch.Tensor
    ) -> None:
        """Apply structured output grammar constraints to logits in-place"""
        # The grammar bitmask is compressed as packed int32 values
        # where each bit represents one token. We need to unpack it
        # like the TPU model runner does.
        # Ones in the compressed bitmask represent tokens that are allowed.

        # TODO this is likely a quite inefficient way of doing it on host.

        # grammar_bitmask: (batch_size, bitmask_size)
        # logits: (batch_size, vocab_size)
        unpacked_bitmask = (
            torch.bitwise_right_shift(
                grammar_bitmask[:, :, None],
                self.structured_output_arange[None, None, :],
            )
            & 1
        ) == 0
        unpacked_bitmask = unpacked_bitmask.reshape(grammar_bitmask.shape[0], -1)[
            :, : logits.shape[-1]
        ]
        logits.masked_fill_(unpacked_bitmask, -float("inf"))

    def _build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
        req_id_to_index: dict[str, int] | None = None,
    ) -> ModelRunnerOutput:
        num_reqs = len(req_ids) if req_ids is not None else self.input_batch.num_reqs
        output_req_ids = (
            list(req_ids)
            if req_ids is not None
            else list(self.input_batch.req_ids[:num_reqs])
        )
        output_req_id_to_index = (
            dict(req_id_to_index)
            if req_id_to_index is not None
            else {req_id: idx for idx, req_id in enumerate(output_req_ids)}
        )
        sampled_token_ids = _coerce_output_block(
            sampled_token_ids, num_reqs, self._output_tokens_per_step
        )

        sampled_token_ids_np = sampled_token_ids.numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)

        prompt_logprobs_dict: dict[str, LogprobsTensors | None] = dict.fromkeys(
            (output_req_ids[i] for i in range(num_reqs)), None
        )
        sampled_token_id_lists = [
            [int(token_id) for token_id in row] for row in sampled_token_ids_np.tolist()
        ]

        return ModelRunnerOutput(
            req_ids=output_req_ids,
            req_id_to_index=output_req_id_to_index,
            sampled_token_ids=sampled_token_id_lists,
            logprobs=logprobs,
            prompt_logprobs_dict=prompt_logprobs_dict,
            pooler_output=[],
        )

    def _apply_sampled_tokens_to_state(
        self,
        sampled_token_ids: torch.Tensor,
        req_ids: list[str] | None = None,
        skip_req_ids: set[str] | None = None,
    ) -> None:
        # When applying a deferred async step, the write row is resolved live
        # from ``req_id_to_index`` (below), not from the row captured at submit
        # time: lane mode pins each request to a stable slot for its lifetime,
        # while the scheduler lifecycle skip set rejects stale results before a
        # live row is resolved. ``req_id_to_index`` is therefore the source of
        # truth for the target row.
        use_captured_req_ids = req_ids is not None
        num_reqs = len(req_ids) if req_ids is not None else self.input_batch.num_reqs
        sampled_token_ids = _coerce_output_block(
            sampled_token_ids, num_reqs, self._output_tokens_per_step
        )
        num_out_tokens = self._output_tokens_per_step

        sampled_token_ids_np = sampled_token_ids.numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)

        max_model_len = self.model_config.max_model_len

        if not use_captured_req_ids:
            rows = np.arange(num_reqs)
            start_idxs = self.input_batch.num_tokens[rows]
            end_idxs = start_idxs + num_out_tokens
            max_end = int(end_idxs.max()) if num_reqs > 0 else 0
            if max_end > max_model_len:
                if num_out_tokens == 1:
                    raise ValueError(
                        "Sampled token IDs exceed the max model length. "
                        f"Total number of tokens: {max_end} > max_model_len: "
                        f"{max_model_len}"
                    )
                # A block canvas is physical: a bypassed request admitted with
                # a zero-canvas budget still gets one full canvas back. Keep
                # only the slice that fits; the scheduler's stop check then
                # finishes the request length-capped through the normal output
                # path instead of this raise killing the engine.
                logger.warning(
                    "Block canvas exceeds max_model_len=%d for request(s) %s; "
                    "keeping only the slice that fits",
                    max_model_len,
                    ", ".join(
                        self.input_batch.req_ids[i]
                        for i in range(num_reqs)
                        if int(end_idxs[i]) > max_model_len
                    ),
                )
                end_idxs = np.maximum(np.minimum(end_idxs, max_model_len), start_idxs)

            for req_idx in range(num_reqs):
                start_idx = int(start_idxs[req_idx])
                end_idx = int(end_idxs[req_idx])
                block = sampled_token_ids_np[req_idx][: end_idx - start_idx]
                self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = block
                output_token_ids = self.input_batch.req_output_token_ids[req_idx]
                assert output_token_ids is not None
                output_token_ids.extend(int(token_id) for token_id in block)
            self.input_batch.num_tokens[rows] = end_idxs
            return

        assert req_ids is not None
        captured_req_ids = req_ids
        if num_out_tokens == 1:
            # Autoregressive overflow means scheduler accounting corrupted;
            # validate every live row before mutating any of them, so the
            # raise never leaves a partially applied batch. Block canvases
            # are clipped below instead of raising.
            for req_idx, req_id in enumerate(captured_req_ids):
                if skip_req_ids is not None and req_id in skip_req_ids:
                    continue
                req_state = self.requests.get(req_id)
                assert req_state is not None, (
                    "captured request missing from runner state while applying "
                    f"sampled tokens: req_id={req_id!r}"
                )
                current_row = self.input_batch.req_id_to_index.get(req_id)
                if current_row is not None:
                    end_idx = (
                        int(self.input_batch.num_tokens[current_row]) + num_out_tokens
                    )
                    if end_idx > max_model_len:
                        raise ValueError(
                            "Sampled token IDs exceed the max model length. "
                            f"Total number of tokens: {end_idx} > max_model_len: "
                            f"{max_model_len}"
                        )

        for req_idx, req_id in enumerate(captured_req_ids):
            if skip_req_ids is not None and req_id in skip_req_ids:
                continue
            req_state = self.requests.get(req_id)
            assert req_state is not None, (
                "captured request missing from runner state while applying sampled "
                f"tokens: req_id={req_id!r}"
            )
            current_row = self.input_batch.req_id_to_index.get(req_id)
            if current_row is not None:
                start_idx = int(self.input_batch.num_tokens[current_row])
                end_idx = start_idx + num_out_tokens
                if end_idx > max_model_len:
                    logger.warning(
                        "Block canvas exceeds max_model_len=%d for request %s; "
                        "keeping only the slice that fits",
                        max_model_len,
                        req_id,
                    )
                    end_idx = max(start_idx, max_model_len)
                block = sampled_token_ids_np[req_idx][: end_idx - start_idx]
                self.input_batch.token_ids_cpu[current_row, start_idx:end_idx] = block
                self.input_batch.num_tokens[current_row] = end_idx
            else:
                block = sampled_token_ids_np[req_idx]

            req_state.output_token_ids.extend(int(token_id) for token_id in block)

    def apply_and_build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
        req_id_to_index: dict[str, int] | None = None,
    ):
        """Apply sampled tokens to runner state and build `ModelRunnerOutput`.

        Updates persistent runner state from sampled tokens and returns the
        `ModelRunnerOutput` consumed by the rest of vLLM.
        """
        self._apply_sampled_tokens_to_state(
            sampled_token_ids=sampled_token_ids,
            req_ids=req_ids,
        )
        return self._build_runner_output(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            req_ids=req_ids,
            req_id_to_index=req_id_to_index,
        )

    def _enqueue_deferred_state_apply(
        self,
        sampled_token_ids: torch.Tensor,
        req_ids: list[str],
        runner_output: ModelRunnerOutput,
    ) -> None:
        """Queue sampled host state until scheduler lifecycle is known.

        Final prefills are sampled synchronously, but under AsyncScheduler their
        published output is still protected by a placeholder. Queue them beside
        completed async decodes so a forced prefix reset can leave the published
        row intact for discard accounting without first appending its stale
        token to runner state.
        """
        now = time.perf_counter_ns()
        self.async_decode.enqueue_completed_decode_step(
            CompletedDecodeStep(
                sampled_token_ids=sampled_token_ids,
                logprobs=None,
                context=SubmittedStepContext(
                    req_ids=list(req_ids),
                    req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
                    submit_time_ns=now,
                ),
                completion_time_ns=now,
                runner_output=runner_output,
            )
        )

    def defer_state_apply_and_build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
        req_id_to_index: dict[str, int] | None = None,
    ) -> ModelRunnerOutput:
        assert req_ids is not None, "deferred synchronous output needs request IDs"
        runner_output = self._build_runner_output(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            req_ids=req_ids,
            req_id_to_index=req_id_to_index,
        )
        self._enqueue_deferred_state_apply(sampled_token_ids, req_ids, runner_output)
        return runner_output

    def warmup_model(self) -> None:
        # Two-phase warmup: compile first, then capture traces.
        #
        # Phase 1 compiles all op variants (prefill + decode) into the
        # program cache WITHOUT capturing any traces.  Phase 2 then
        # captures traces with every op already compiled, so no new
        # kernel-cache allocations occur that could corrupt trace memory.
        #
        # Assumptions / limitations:
        #   1. Traced and non-traced code paths must use the same ops.
        #      If a model uses different operators when enable_trace=False
        #      vs True, Phase 1 will not compile the ops that Phase 2
        #      traces, and new compilations during trace capture will
        #      allocate corruptible buffers.
        #   2. Prefill warmup must cover all supported sequence lengths.
        #      If a new sequence length appears during inference, its
        #      first compilation will allocate new kernel cache entries
        #      (including reshape caches) that can corrupt active traces.
        #
        # See: https://github.com/tenstorrent/tt-metal/commit/5043de3df5
        trace_prefill_mode = self.trace_mode in ["all"]
        trace_decode_mode = self.trace_mode in ["all", "decode_only"]
        # PREFILL CHUNK TRACE ON THE PREFIX ARM, opt-in and independent of trace_mode.
        #
        # The prefix arm boots at trace_mode=decode_only (trace_mode=all is refused by
        # _initialize_qwen_prefix_cache and stays refused), so warmup_model_prefill was never
        # called with enable_trace=True and the chunk trace was never parked. The consequence was
        # not merely "no trace": warmup_model_prefill returns immediately when enable_trace is
        # False, so the masked-bucket PROGRAMS were never warmed either, and the arm's first
        # prefill compiled them at request time with the decode trace already parked.
        #
        # MEASURED 2026-09-17 (bench/runs/prefill-cold-pyspy-{production,prefix}-*.jsonl):
        # production 3,014 tok/s cold, 73.9% blocked in a native call; the prefix arm 1,493 tok/s,
        # 61.8% ttnn op dispatch + 18.0% host tensor marshalling. The missing trace is the gap.
        #
        # WHY THIS IS NOT trace_mode=all. 'all' also flips the generic enable_trace kwarg the
        # prefill_dispatch path reads, and the prefix guard refuses it because tracing prefill is
        # where a GDN RESTORE would land inside a captured region. This flag turns on exactly one
        # thing: capture_prefill_trace_chunked at warmup. The restore (_restore_gdn_scratch, and
        # the conv-carry copy) runs in prefill_prefix_slots BEFORE the first execute_trace, into
        # the same persistent B=1 scratch whose addresses the capture baked -- writes into a
        # trace's stable buffers between replays, which is what production's
        # _reset_gdn_state_for_new_sequence already does on every request.
        if getattr(self, "_qwen_prefix_cache", None) is not None:
            if os.environ.get("QWEN36_PREFIX_PREFILL_TRACE", "0") == "1":
                trace_prefill_mode = True
                _log = globals().get("logger")
                if _log is None:
                    raise RuntimeError(
                        "QWEN36_PREFIX_PREFILL_TRACE: no module logger, so the arm cannot "
                        "identify itself at runtime. Refusing to serve unidentifiable results."
                    )
                _log.info(
                    "QWEN36_PREFIX_PREFILL_TRACE engaged: capturing the chunk-prefill trace at "
                    "trace_mode=%s; prefix resumes replay it from their own chunk boundary",
                    self.trace_mode,
                )
        sample_on_device_mode = getattr(TTPlatform, "sample_on_device_mode", None)
        assert sample_on_device_mode in (None, "all", "decode_only")
        prefill_kwargs = dict(
            kv_cache=self.kv_caches,
            can_sample_on_device=sample_on_device_mode == "all",
        )
        decode_kwargs = dict(
            kv_cache=self.kv_caches,
            max_batch_size=self.tt_max_batch_size,
            num_blocks=self.max_num_blocks_per_req,
            can_sample_on_device=sample_on_device_mode in ("all", "decode_only"),
        )

        # Phase 1: compile all code paths (no trace capture)
        self.model.warmup_model_prefill(enable_trace=False, **prefill_kwargs)
        self.model.warmup_model_decode(enable_trace=False, **decode_kwargs)

        # Reset prefill warmup flag so Phase 2 re-runs with tracing
        if hasattr(self.model, "already_warmed_up_prefill"):
            self.model.already_warmed_up_prefill = False

        # Phase 2: capture traces (all ops already compiled)
        if trace_prefill_mode:
            self.model.warmup_model_prefill(enable_trace=True, **prefill_kwargs)
        if trace_decode_mode:
            self.model.warmup_model_decode(enable_trace=True, **decode_kwargs)
