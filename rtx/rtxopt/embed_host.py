"""RTXOPT_EMBED_HOST=1: the target's input embedding table lives in pinned host RAM, read by the GPU over PCIe (UVA).

Lever embed-host (RTX decode VRAM trim). The untied input embedding of ThinkingCap-Qwen3.8-27B (vocab 248,320 x hidden
5120, bf16) is a VocabParallelEmbedding: each TP=4 rank holds 62,080 rows = 606 MiB of VRAM, while a decode step looks
up <= 32 ids (B <= 8 x (1+K=3)). This lever copies the rank's shard into pinned host memory once at load, points the
Parameter at a CUDA (UVA, zero-copy) view of that host memory, and frees the 606 MiB of VRAM before vLLM profiles
memory, so the KV pool grows by ~66k tokens (2.9 GiB -> 325,785 tokens on dva, i.e. ~112k tokens/GiB).

Design: UVA zero-copy, not a host gather + H2D. Evidence (vLLM 0.32.0 on decode host; `O/` = rtxopt/overlay-sl/vllm, the
modules RTXOPT_SEQLEN_BOUNDS loads in place of the installed ones):
  1. Where embeddings are computed. The deployed engine is the V2 runner (vllm/v1/worker/gpu/model_runner.py, overlay
     O/v1/worker/gpu/model_runner.py). It already takes the inputs_embeds path: O/.../model_runner.py:290-291
     `uses_inputs_embeds = supports_mm_inputs or enable_prompt_embeds`, and supports_mm_inputs is True here although
     --language-model-only sets every modality limit to 0: vllm/config/vllm.py:2740-2775 (_resolve_mm_embedding_inputs)
     sets enable_mm_embeds=True on any KV consumer (our kv_both MultiConnector), and vllm/config/model.py:941-949 then
     returns True ("embedding-only"); the dva serve log shows it (encoder_budget.py:97 "enable_mm_embeds is True;
     modalities handled as embedding-only", encoder_runner.py:121 on every worker). So each step
     O/.../model_runner.py:1976-2009 calls model_state.prepare_inputs_embeds (O/.../model_states/default.py:100-133)
     -> encoder_runner.get_inputs_embeds (vllm/v1/worker/gpu/mm/encoder_runner.py:297-308) = model.embed_input_ids(GPU
     input_ids) copied into the persistent `inputs_embeds` buffer (encoder_runner.py:57-59, max_num_tokens x 5120)
     OUTSIDE the captured graph, and the FULL/PIECEWISE graphs run on that buffer (capture: cudagraph_utils.py:680-686
     with prepare_dummy_inputs, default.py:161-164). The "compute inputs_embeds outside the graph" runner path asked
     for therefore exists and is already in use; what remains is where the table is read from.
     A HOST gather is the wrong tool: the step's input_ids are produced on the GPU (the drafted tokens are written by
     the speculator's Triton kernels straight into input_buffers.input_ids, O/.../target_dependent_ar/speculator.py
     ~790-990), and the V2 runner schedules asynchronously, so the CPU does not know the ids of the step it is
     launching. A host gather would need a D2H copy + sync of the ids every forward (target verify and each draft
     step), serialising CPU launch behind the previous step. With UVA the GPU's own gather kernel reads the <= 32 rows
     from host memory: no sync, no runner change, valid inside CUDA graphs (a fixed device address), identical for
     prefill chunks (2048 ids: ~5 MB per rank over PCIe, ~0.3-1.5 ms against a ~0.3 s chunk).
     vLLM uses exactly this mechanism itself: vllm/utils/torch_utils.py:920-941 get_accelerator_view_from_cpu_tensor
     (torch.ops._C.get_cuda_view_from_cpu_tensor), the V2 runner's own UvaBuffer (vllm/v1/worker/gpu/buffer_utils.py:
     29-38) and two upstream embedding tables kept on the host this way
     (vllm/models/qwen4_exp/common/ngram_embedding.py:444, vllm/models/deepseek_v41/common/engram.py:870).
     No vLLM file is patched (no overlay); the hook runs after GPUModelRunner.load_model.
  2. Vocab-parallel: the shard stays a shard. VocabParallelEmbedding.forward (vllm/model_executor/layers/
     vocab_parallel_embedding.py:522-563) runs ops.vocab_parallel_embedding (the fused mask+gather kernel,
     use_fused_embedding = tp > 1 and CUDA and UnquantizedEmbeddingMethod, :351-356) on `self.weight` and then
     all-reduces; only the storage behind `self.weight` changes, so the masked-lookup + all-reduce semantics (and every
     bit of the output) are unchanged. Host RAM: 606 MiB of pinned memory per rank (the PyTorch caching host allocator
     may round the block up to 1 GiB; 4 GiB worst case of 71+ GiB free). A full table per process would let a rank
     skip the embedding all-reduce ([n, 5120] bf16, ~320 KB at 32 ids), but needs 4 x 2.4 GiB pinned and a new forward;
     not done (follow-up if the all-reduce shows in a profile).
  3. The MTP drafter shares the module. Qwen3_5MTP builds its own embed_tokens (vllm/model_executor/models/
     qwen3_5_mtp.py:84-87) but declares no `has_own_embed_tokens`, so load_eagle_model (vllm/v1/worker/gpu/spec_decode/
     eagle/utils.py:97, called by mtp/speculator.py:20) -> maybe_share_target_embed (:42-74, _should_share :15-31)
     replaces it with the target's module. The draft therefore reads the same Parameter and is covered by the same
     swap; its embed runs eagerly or inside its captured graphs (O/.../target_dependent_ar/speculator.py:403-416 calls
     model.embed_input_ids into its own persistent inputs_embeds since supports_mm_inputs is True,
     O/.../spec_decode/speculator.py:266-268), both fine with a UVA address. install() asserts the sharing and raises
     if a future vLLM gives the drafter its own copy.
  4. The KV connector (tools/pd-split/connector: tt_handoff_connector.py, state_import.py, private_cpu_offload.py)
     never touches embeddings (grep: no embed reference outside a test config); it writes KV blocks and GDN state.
  5. The KV budget is measured after load: gpu_worker.determine_available_memory (vllm/v1/worker/gpu_worker.py:679-742)
     takes non_kv_cache_memory from mem_get_info (vllm/utils/mem_utils.py:309-321, total_consumed = free at worker
     init - free after the profile run), so VRAM freed in the load_model hook goes to the pool (same as
     RTXOPT_LMHEAD_Q8). The Parameter keeps shape, dtype and device (cuda): the data is a UVA view, not a stub.
  6. Self-test at load (fail closed): (a) the host copy equals the GPU shard bit for bit (chunked torch.equal of every
     row, the GPU reading the UVA view, so the mapping itself is checked); (b) the layer's own forward (fused kernel +
     all-reduce) on a seeded batch of ids (same on every rank: random ids plus every shard's first/last id and the
     vocab ends) is bit-identical before and after the swap; (c) the GPU actually freed >= half the shard. Any failure
     raises inside the worker, so the engine does not start (never a silent fallback).

Cost per decode step (estimate, not measured): the fused gather reads a rank's share of the ids (~1/4) from host
memory: verify 32 ids + draft step 0 32 ids + 2 draft steps x 8 ids ~ 20 rows/rank/step = 200 KB. Zero-copy PCIe reads
are latency-bound at this size: ~5-25 us per lookup (gen4 x16 .. gen3 x4), ~4 lookups/step -> ~20-100 us/step vs
~40-60 ms decode steps at B8 (<= ~0.2% TG). Each lookup still has its all-reduce (unchanged).

Banner (one per TP rank): `RTXOPT_EMBED_HOST engaged (pid N) rank=R rows=62080 shard_mb=606 freed_mb=.. pinned_mb=..
draft=shared selftest=ok probe_ids=..`.

Pure-torch helpers (probe_ids, host_copy, rows_equal, check_embed, masked_shard_lookup, offload_weight, install with
injected deps) run on CPU: tests/test_embed_host_cpu.py.
"""
import gc
import os
import sys

import torch

FLAG = "RTXOPT_EMBED_HOST"


def enabled(env=None):
    """'1' or 'full' -> True, '' / '0' -> False, anything else raises (checked inside the worker)."""
    v = (os.environ if env is None else env).get(FLAG, "").strip().lower()
    if v in ("", "0"):
        return False
    if v in ("1", "full"):
        return True
    raise ValueError(f"{FLAG}={v!r}: expected 1, full, or 0")


def is_full_mode(env=None):
    return (os.environ if env is None else env).get(FLAG, "").strip().lower() == "full"


def probe_ids(vocab, per_partition, tp, m=256, seed=1234):
    """Seeded self-test ids, identical on every rank (they feed a collective): the vocab ends, the first and last id
    of every rank's shard [r*per, (r+1)*per) clipped to the vocab, then seeded random ids up to m. int64, CPU."""
    edge = {0, vocab - 1}
    for r in range(tp):
        lo, hi = r * per_partition, min(vocab, (r + 1) * per_partition)
        if lo < vocab:
            edge.update((lo, hi - 1))
    ids = sorted(i for i in edge if 0 <= i < vocab)
    g = torch.Generator().manual_seed(seed)
    n_rand = max(0, m - len(ids))
    rnd = torch.randint(0, vocab, (n_rand,), generator=g, dtype=torch.int64)
    return torch.cat([torch.tensor(ids, dtype=torch.int64), rnd])


def host_copy(w, pin=True, chunk_rows=4096):
    """A CPU copy of the 2-D weight `w` (pinned when pin), copied in row chunks (bounded transients)."""
    cpu = torch.empty(tuple(w.shape), dtype=w.dtype, device="cpu", pin_memory=pin)
    for a in range(0, w.shape[0], chunk_rows):
        b = min(w.shape[0], a + chunk_rows)
        cpu[a:b].copy_(w[a:b])
    if w.is_cuda:
        torch.cuda.synchronize(w.device)
    return cpu


def rows_equal(a, b, chunk_rows=4096):
    """Bitwise compare of two same-shape 2-D tensors chunk by chunk (b's chunk moved to a's device). Returns the first
    row of the first mismatching chunk, or -1. Compares raw bits (int16 view for bf16), so -0.0 vs 0.0 and NaN
    payloads count as different."""
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return 0
    view = torch.int16 if a.element_size() == 2 else (torch.int32 if a.element_size() == 4 else None)
    for s in range(0, a.shape[0], chunk_rows):
        e = min(a.shape[0], s + chunk_rows)
        x, y = a[s:e], b[s:e].to(a.device)
        if view is not None:
            x, y = x.view(view), y.view(view)
        if not torch.equal(x, y):
            bad = (x != y).reshape(e - s, -1).any(dim=1).nonzero()
            return s + int(bad[0].item()) if bad.numel() else s
    return -1


def check_embed(ref, got, what="embedding"):
    """Raise unless got is bit-identical to ref (shape, dtype, bits). Returns the number of rows checked."""
    if tuple(ref.shape) != tuple(got.shape) or ref.dtype != got.dtype:
        raise RuntimeError(f"{FLAG} self-test ({what}): got {got.dtype} {tuple(got.shape)}, "
                           f"expected {ref.dtype} {tuple(ref.shape)}")
    bad = rows_equal(ref.reshape(ref.shape[0], -1), got.reshape(got.shape[0], -1).to(ref.device))
    if bad >= 0:
        raise RuntimeError(f"{FLAG} self-test ({what}): row {bad} differs from the GPU embedding")
    return ref.shape[0]


def masked_shard_lookup(ids, shard, start, end):
    """Reference for one rank's vocab-parallel partial (what the fused kernel computes): rows of `shard` for ids in
    [start, end), zero rows elsewhere. Summing the partials of all ranks gives the full embedding (the all-reduce)."""
    out = torch.zeros(ids.shape[0], shard.shape[1], dtype=shard.dtype, device=shard.device)
    own = (ids >= start) & (ids < end)
    if bool(own.any()):
        out[own] = shard.index_select(0, (ids[own] - start).to(shard.device))
    return out


def offload_weight(param, to_view, pin=True):
    """Copy param's 2-D data to (pinned) host memory, verify the device view of it bit for bit, then point the
    Parameter at the view. Returns (cpu, view); the caller keeps `cpu` alive. Raises on a copy/view mismatch."""
    old = param.data
    cpu = host_copy(old, pin=pin)
    view = to_view(cpu)
    if tuple(view.shape) != tuple(old.shape) or view.dtype != old.dtype or view.device != old.device:
        raise RuntimeError(f"{FLAG}: host view is {view.dtype} {tuple(view.shape)} on {view.device}, expected "
                           f"{old.dtype} {tuple(old.shape)} on {old.device}")
    bad = rows_equal(old, view)
    if bad >= 0:
        raise RuntimeError(f"{FLAG}: host copy differs from the device shard at row {bad}")
    param.data = view
    del old
    return cpu, view


def _default_deps():
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.layers.vocab_parallel_embedding import (ParallelLMHead, UnquantizedEmbeddingMethod,
                                                                     VocabParallelEmbedding)
    from vllm.utils.platform_utils import is_uva_available
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    def free_bytes(dev):
        gc.collect()
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        return torch.cuda.mem_get_info(dev)[0]

    return {"Embedding": VocabParallelEmbedding, "LMHead": ParallelLMHead, "Unquantized": UnquantizedEmbeddingMethod,
            "uva": is_uva_available(), "to_view": get_accelerator_view_from_cpu_tensor, "pin": True,
            "free_bytes": free_bytes, "rank": get_tensor_model_parallel_rank, "require_cuda": True}


def _banner(extra):
    print(f"{FLAG} engaged (pid {os.getpid()}) {extra}", file=sys.stderr, flush=True)


def install(runner, deps=None):
    """Move the target's (and the shared draft's) input embedding shard to pinned host memory. Raises on anything
    unexpected. Returns the banner fields (dict)."""
    d = deps or _default_deps()
    if not d["uva"]:
        raise RuntimeError(f"{FLAG}: UVA (pinned host memory) is not available on this platform")
    cfg = runner.model_config.hf_text_config
    if getattr(cfg, "tie_word_embeddings", True):
        raise ValueError(f"{FLAG}: tie_word_embeddings is not false; the lm_head would read the table over PCIe")
    model = runner.model
    lang = model.get_language_model() if hasattr(model, "get_language_model") else model
    inner = getattr(lang, "model", None)
    emb = getattr(inner, "embed_tokens", None)
    if not isinstance(emb, d["Embedding"]) or isinstance(emb, d["LMHead"]):
        raise ValueError(f"{FLAG}: no VocabParallelEmbedding at {type(lang).__name__}.model.embed_tokens "
                         f"(found {type(emb).__name__})")
    if type(emb.quant_method) is not d["Unquantized"]:
        raise ValueError(f"{FLAG}: embed_tokens quant_method is {type(emb.quant_method).__name__}, not unquantized")
    w = emb.weight
    if w.dim() != 2 or w.dtype != torch.bfloat16 or (d["require_cuda"] and not w.is_cuda):
        raise ValueError(f"{FLAG}: embed_tokens weight {w.dtype} {tuple(w.shape)} on {w.device}")
    lm = getattr(lang, "lm_head", None) or getattr(model, "lm_head", None)
    lmw = getattr(lm, "weight", None)
    if lmw is not None and lmw.data_ptr() == w.data_ptr():
        raise ValueError(f"{FLAG}: lm_head shares the embedding storage (tied); refusing")
    spec = getattr(runner, "speculator", None)
    draft = getattr(spec, "model", None) if spec is not None else None
    draft_state = "none"
    if draft is not None:
        d_emb = getattr(getattr(draft, "model", None), "embed_tokens", None)
        if d_emb is emb:
            draft_state = "shared"
        elif d_emb is not None and getattr(d_emb, "weight", None) is not None and d_emb.weight.data_ptr() == w.data_ptr():
            draft_state = "shared-storage"
        elif d_emb is not None:
            raise ValueError(f"{FLAG}: the draft model has its own embed_tokens ({type(d_emb).__name__}); "
                             "only the target-shared case is supported")

    tp = getattr(emb, "tp_size", 1)
    per = getattr(emb, "num_embeddings_per_partition", w.shape[0])
    vocab = getattr(emb, "org_vocab_size", None) or getattr(emb, "num_embeddings", w.shape[0] * tp)
    ids = probe_ids(vocab, per, tp).to(w.device)
    with torch.inference_mode():
        ref = emb(ids).clone()
    shard_mb = w.numel() * w.element_size() / 2**20

    free0 = d["free_bytes"](w.device)
    full_mode = is_full_mode() and tp > 1
    if full_mode:
        si = getattr(emb, "shard_indices", None)
        if si is not None and (getattr(si, "num_org_vocab_padding", 0) != 0
                               or getattr(si, "added_vocab_end_index", 0) != getattr(si, "added_vocab_start_index", 0)):
            raise RuntimeError(f"{FLAG}=full: vocab padding/added_vocab unsupported ({si})")
        from vllm.distributed import tensor_model_parallel_all_gather
        old = w.data
        per_r, hidden = old.shape
        full_cpu = torch.empty((tp * per_r, hidden), dtype=old.dtype, device="cpu", pin_memory=d["pin"])
        chunk_rows = 2048
        for a in range(0, per_r, chunk_rows):
            b = min(per_r, a + chunk_rows)
            c = b - a
            gathered = tensor_model_parallel_all_gather(old[a:b].contiguous(), dim=0)
            for r in range(tp):
                full_cpu[r * per_r + a:r * per_r + b].copy_(gathered[r * c:(r + 1) * c])
            del gathered
        if old.is_cuda:
            torch.cuda.synchronize(old.device)
        view = d["to_view"](full_cpu)
        w.data = view
        del old
        emb.tp_size = 1
        emb.reduce_results = False
        emb.use_fused_embedding = False
        cpu = full_cpu
    else:
        cpu, view = offload_weight(w, d["to_view"], pin=d["pin"])
    emb._rtxopt_embed_host = cpu  # keeps the pinned storage alive for the life of the module
    freed_mb = (d["free_bytes"](w.device) - free0) / 2**20
    with torch.inference_mode():
        got = emb(ids)
    n = check_embed(ref, got, "full host table no-AR" if full_mode else "layer forward before/after")
    if draft_state != "none" and draft.model.embed_tokens.weight.data_ptr() != view.data_ptr():
        raise RuntimeError(f"{FLAG}: the draft embedding does not read the host view after the swap")
    if d["require_cuda"] and freed_mb < 0.5 * shard_mb:
        raise RuntimeError(f"{FLAG}: only {freed_mb:.0f} MiB freed of a {shard_mb:.0f} MiB shard: the device storage "
                           "is still referenced (or the allocator kept the segment)")
    pinned_mb = cpu.numel() * cpu.element_size() / 2**20
    fields = {"rank": d["rank"](), "mode": "full" if full_mode else "shard", "rows": w.shape[0],
              "shard_mb": round(shard_mb), "freed_mb": round(freed_mb),
              "pinned_mb": round(pinned_mb), "draft": draft_state, "selftest": "ok", "probe_ids": n}
    _banner(" ".join(f"{k}={v}" for k, v in fields.items()))
    return fields


def patch_runner(mod):
    """sitecustomize hook on vllm.v1.worker.gpu.model_runner: install() after GPUModelRunner.load_model (the speculator
    is loaded inside it), i.e. before determine_available_memory profiles the KV pool."""
    enabled()  # a bad value raises here, inside the worker
    cls = mod.GPUModelRunner
    if getattr(cls, "_rtxopt_embed_host", False):
        return
    orig = cls.load_model

    def load_model(self, *a, **kw):
        orig(self, *a, **kw)
        if enabled():
            install(self)

    cls.load_model = load_model
    cls._rtxopt_embed_host = True
