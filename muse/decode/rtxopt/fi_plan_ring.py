"""RTXOPT_FI_PLAN_RING=N: lift the pinned plan-buffer budget of the vllm#57352 backport (overlay-sl FlashInfer builder).

Found (rtx-decode-lane, pd-path-breakdown B8 4k rank-0 trace, 2026-11-08): the host spends 20.4 ms per 34 ms verify
step in ONE cudaEventSynchronize, at overlay-sl flashinfer.py `_PinnedPlanWorkspaces.acquire` (`ring[i][1]
.synchronize()`): plan() stages through a ring of pinned host buffers per wrapper, and a ring may only grow while the
global budget MAX_EXTRA_BUFFERS (8) lasts. With one decode wrapper per CUDA-graph size plus the verify / draft / prefill
wrappers, the budget runs out, and a wrapper planned again before its last upload ran (the draft passes of the same
step) waits for the GPU to drain the whole verify forward. The CPU then builds the remaining metadata while the GPU
idles: 4.4 ms of exposed idle per B8 step (12.9%), 0.75 ms at B4 32k.

This lever only sets `_PinnedPlanWorkspaces.MAX_EXTRA_BUFFERS = N` (each extra buffer is one 8 MiB pinned host buffer
per wrapper slot, per worker; N=64 costs <= 512 MiB of pinned RAM per worker). Bit-exact: the ring still never reuses
a buffer whose upload has not run; it only stops waiting for one. Counts the waits that remain:
  RTXOPT_FI_PLAN_RING stats (pid N) acquires=.. grown=.. waits=..   (first wait, then at most every 60 s)
Banner per worker: `RTXOPT_FI_PLAN_RING=<N> engaged (pid N)`. Fails closed (raises in the worker) if the FlashInfer
module is not the #57352 overlay (no _PinnedPlanWorkspaces) or N is not an integer >= 8.
"""
import os
import sys
import time

FLAG = "RTXOPT_FI_PLAN_RING"
_ST = {"acquires": 0, "grown": 0, "waits": 0}
_LOG = {"last": None}


def _stats():
    now = time.monotonic()
    if _LOG["last"] is None or now - _LOG["last"] >= 60:
        _LOG["last"] = now
        print(f"{FLAG} stats (pid {os.getpid()}) " + " ".join(f"{k}={v}" for k, v in _ST.items()), file=sys.stderr,
              flush=True)


def patch_flashinfer(mod):
    raw = os.environ.get(FLAG, "").strip()
    try:
        n = int(raw)
    except ValueError:
        raise RuntimeError(f"{FLAG}={raw!r}: expected an integer >= 8")
    if n < 8:
        raise RuntimeError(f"{FLAG}={n}: expected >= 8 (the stock budget)")
    cls = getattr(mod, "_PinnedPlanWorkspaces", None)
    if cls is None:
        raise RuntimeError(f"{FLAG}: {mod.__name__} has no _PinnedPlanWorkspaces (not the vllm#57352 overlay)")
    if getattr(cls, "_rtxopt_ring", False):
        return
    cls.MAX_EXTRA_BUFFERS = n
    orig = cls.acquire

    def acquire(self, wrapper, pinned):
        ring = self._rings.get(wrapper)
        i = self._next.get(wrapper, 0)
        busy = ring is not None and not ring[i][1].query()
        before = self._num_extra
        out = orig(self, wrapper, pinned)
        _ST["acquires"] += 1
        if self._num_extra > before:
            _ST["grown"] += 1
        elif busy:
            _ST["waits"] += 1
            _stats()
        return out

    cls.acquire = acquire
    cls._rtxopt_ring = True
    print(f"{FLAG}={n} engaged (pid {os.getpid()}) module={mod.__name__}", file=sys.stderr, flush=True)
