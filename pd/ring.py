"""Preallocated receive arena for handoff frames.

One shared mapping (an anonymous memfd, so it is in no filesystem: not /dev/shm, not removed by logind's RemoveIPC)
is prefaulted at start and optionally page-locked for CUDA (``cudaHostRegister``), so a frame is received straight into
memory the GPU can DMA from. ``alloc`` blocks while no free extent fits, which stops the receiving thread from reading
its socket, so TCP flow control pushes back on the sender (backpressure).

Allocation is first-fit over an address-ordered free list; ``free`` coalesces with both neighbours. Until 2026-11-08
this was a ring that reclaimed space only from its oldest region forward: one long-lived region (an orphaned complete
handoff nobody imports, or the first frame of a handoff still arriving) pinned every region freed after it, and once
the head lapped round to it every receive blocked with nearly the whole arena free (decode host 2026-11-08: "arena full,
alloc of 1114112 B waited 120.5 s" in a 24 GiB arena, router fallbacks at TTFT 144-165 s). Now a live region only
holds its own bytes.

``reclaim``: optional callable(n) -> bool that the owner (the receiver) sets to free something (evict the oldest
complete, unclaimed handoff) when no extent fits; alloc retries after it returns True and blocks only when it returns
False. It is called without the arena lock held.
"""

from __future__ import annotations

import bisect
import mmap
import os
import threading
import time


class ArenaFull(TimeoutError):
    pass


class Arena:
    def __init__(self, size: int, *, name: str = "pd-handoff", pin_cuda: bool = False, prefault: bool = True,
                 align: int = 4096, reclaim=None):
        if size <= 0:
            raise ValueError("arena size must be positive")
        self.size = size
        self.align = align
        self.fd = os.memfd_create(name, os.MFD_CLOEXEC)
        os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.buf = memoryview(self.mm)
        if prefault:  # touch every page once so receives never page-fault
            z = bytes(1 << 20)
            for o in range(0, size, 1 << 20):
                n = min(1 << 20, size - o)
                self.buf[o:o + n] = z[:n]
        self.pinned = False
        if pin_cuda:
            self.pinned = pin_with_cuda(self.buf)
        self.reclaim = reclaim
        self._cv = threading.Condition()
        self._reclaim_lock = threading.Lock()  # serialises reclaim hook calls (alloc)
        self._free_off: list[int] = [0]  # free extents, address-ordered, never adjacent (always coalesced)
        self._free_len: list[int] = [size]
        self._live: dict[int, int] = {}  # offset -> size
        self._used = 0
        self.closed = False

    # --------------------------------------------------------------------------------------------------------
    def _fit(self, n: int) -> int | None:
        """Index of the lowest-addressed free extent of at least n bytes."""
        for i, ln in enumerate(self._free_len):
            if ln >= n:
                return i
        return None

    def _take(self, i: int, n: int) -> int:
        off = self._free_off[i]
        if self._free_len[i] == n:
            del self._free_off[i]
            del self._free_len[i]
        else:
            self._free_off[i] += n
            self._free_len[i] -= n
        self._live[off] = n
        self._used += n
        return off

    def alloc(self, n: int, timeout: float | None = None) -> int:
        """Offset of a free, ``align``-aligned region of n bytes. Blocks while no free extent fits (backpressure)."""
        n = max(self.align, -(-n // self.align) * self.align)
        if n > self.size:
            raise ValueError(f"frame of {n} B does not fit an arena of {self.size} B")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._cv:
                if self.closed:
                    raise ArenaFull("arena closed")
                i = self._fit(n)
                if i is not None:
                    return self._take(i, n)
            reclaim = self.reclaim
            if reclaim is not None:
                # one reclaimer at a time, and only if nothing fits by now: N receive threads blocked on the same
                # frame size must not evict N handoffs when one eviction (by another thread) already made room
                with self._reclaim_lock:
                    with self._cv:
                        fits = self._fit(n) is not None
                    if fits or reclaim(n):
                        continue
            with self._cv:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    raise ArenaFull(f"no {n} B free within {timeout}s")
                # with a reclaim hook, wake at least every second: a handoff may become evictable by age alone
                step = left if reclaim is None else (1.0 if left is None else min(left, 1.0))
                self._cv.wait_for(lambda: self.closed or self._fit(n) is not None, step)

    def free(self, off: int) -> None:
        with self._cv:
            n = self._live.pop(off)  # KeyError on a double free or a foreign offset
            self._used -= n
            fo, fl = self._free_off, self._free_len
            i = bisect.bisect_left(fo, off)
            if i > 0 and fo[i - 1] + fl[i - 1] > off or i < len(fo) and off + n > fo[i]:
                raise AssertionError(f"arena corrupt: freed [{off}, {off + n}) overlaps a free extent")
            if i > 0 and fo[i - 1] + fl[i - 1] == off:  # merge with the extent before
                i -= 1
                fl[i] += n
            else:
                fo.insert(i, off)
                fl.insert(i, n)
            if i + 1 < len(fo) and fo[i] + fl[i] == fo[i + 1]:  # and with the one after
                fl[i] += fl[i + 1]
                del fo[i + 1]
                del fl[i + 1]
            self._cv.notify_all()

    def used(self) -> int:
        with self._cv:
            return self._used

    def free_bytes(self) -> int:
        with self._cv:
            return self.size - self._used

    def largest_free(self) -> int:
        with self._cv:
            return max(self._free_len, default=0)

    def extents(self) -> int:
        with self._cv:
            return len(self._free_off)

    def snapshot(self, max_extents: int = 64) -> dict:
        """One consistent read for monitoring: used bytes, free-extent count, largest free extent and the first
        max_extents free extents as [offset, len] in address order (O(extents) under the lock, no allocation path)."""
        with self._cv:
            fo, fl = self._free_off, self._free_len
            return {"size": self.size, "used": self._used, "extents": len(fo), "largest_free": max(fl, default=0),
                    "free": [[o, n] for o, n in zip(fo[:max_extents], fl[:max_extents])]}

    def view(self, off: int, n: int) -> memoryview:
        return self.buf[off:off + n]

    def close(self) -> None:
        with self._cv:
            self.closed = True
            self._cv.notify_all()


def pin_with_cuda(buf: memoryview) -> bool:
    """cudaHostRegister the mapping (portable + mapped). False if torch/CUDA is unavailable."""
    try:
        import ctypes

        import torch

        if not torch.cuda.is_available():
            return False
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        err = torch.cuda.cudart().cudaHostRegister(addr, buf.nbytes, 1)  # cudaHostRegisterPortable
        return int(err) == 0
    except Exception:
        return False
