"""TTFT cost model for the P/D router (docs/PD-SPLIT-DESIGN.md §8.4, §8.7). Estimates only, never a measurement.

Two paths for a request of N prompt tokens whose first ``held`` tokens the RTX engine already holds:

  rtx  the RTX engine prefills the uncached span N - held itself (chunked prefill), at the measured svc-final PP
       (2,102 tok/s at 4k, 1,958 at 32k; §8.7), interpolated in log(context).
  tt   TT prefills tokens [max(prefix, tt_held), N-1) at ~7k tok/s, streaming one 2048-token block at a time; the
       1 GbE wire (117 MB/s, §8.4) carries KV for [prefix, N-1) at 26,624 B/token (TT-native bfp8 K + bfp4 V), then
       the GDN state (79.4 MB) after the last block, then the MTP tail (v1 exports none). prefix = held floored to
       2048. Then the connector import (UNVERIFIED: no measured number at 27B geometry; default 0) and one RTX step
       for token N.

Calibration check: with the MTP tail on, this reproduces the §8.4 table (2k 1.6 s, 4k 2.1 s, 8k 3.0 s, 32k 8.6 s
TT; 1.0 / 1.9 / 4.0 / 16.9 s RTX).
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import tt_prefix  # noqa: E402,F401  (re-exported)

TT_BLOCK = 2048


@dataclass
class CostParams:
    link_mbs: float = 117.0  # 1 GbE measured, §8.4 (MB = 1e6 B)
    kv_bytes_per_token: int = 26_624  # 16 attn layers x 2 cards x 2 kv heads x 256 x (bfp8 K + bfp4 V)
    gdn_state_bytes: float = 79.4e6
    mtp_tail_bytes: float = 0.0  # v1 export: mtp_tail null; §8.4 table used 21 MB
    tt_pp_tok_s: float = 7_000.0
    tt_request_overhead_s: float = 0.0  # HTTP + scheduling on TT (not measured)
    import_s: float = 0.0  # connector H2D + unpack (UNVERIFIED at 27B)
    rtx_step_s: float = 0.03  # one RTX forward for token N (B1 TG ~111 tok/s with MTP, ~0.03 s per verify step)
    rtx_pp_points: tuple = ((4096, 2102.0), (32768, 1958.0))  # svc-final B1, §8.7

    def to_dict(self) -> dict:
        return asdict(self)


def rtx_pp(ctx: int, p: CostParams) -> float:
    (c0, v0), (c1, v1) = p.rtx_pp_points
    if ctx <= c0:
        return v0
    if ctx >= c1:
        return v1
    f = (math.log(ctx) - math.log(c0)) / (math.log(c1) - math.log(c0))
    return v0 + f * (v1 - v0)


def rtx_prefill_s(n_prompt: int, held: int, p: CostParams) -> float:
    span = max(0, n_prompt - held)
    return span / rtx_pp(n_prompt, p)


def rtx_ttft(n_prompt: int, held: int, p: CostParams) -> float:
    return rtx_prefill_s(n_prompt, held, p) + p.rtx_step_s




def tt_pipeline(n_prompt: int, held: int, p: CostParams, tt_held: int = 0, t0: float = 0.0,
                tt_free: float = 0.0, wire_free: float = 0.0) -> dict:
    """Per-block pipeline of the TT path. Returns the phase end times (absolute, starting at t0) and byte counts.

    tt_free / wire_free are the times the TT engine and the link become free (queueing in the replay).
    """
    n = n_prompt - 1  # the N-1 rule: TT prefills N-1 tokens, the RTX computes token N
    prefix = min(tt_prefix(held), (n // TT_BLOCK) * TT_BLOCK)
    compute_from = max(prefix, min(tt_held, n))
    t_tt = max(t0 + p.tt_request_overhead_s, tt_free)
    wire = max(t0, wire_free)
    bw = p.link_mbs * 1e6
    nbytes = 0.0
    b = prefix // TT_BLOCK
    while b * TT_BLOCK < n:
        lo, hi = b * TT_BLOCK, min((b + 1) * TT_BLOCK, n)
        c_lo = max(lo, compute_from)
        if hi > c_lo:
            t_tt += (hi - c_lo) / p.tt_pp_tok_s
        kv = (hi - lo) * p.kv_bytes_per_token  # rows past n are not counted (the last block is partial)
        wire = max(wire, t_tt) + kv / bw
        nbytes += kv
        b += 1
    prefill_end = t_tt
    tail = p.gdn_state_bytes + p.mtp_tail_bytes
    wire = max(wire, prefill_end) + tail / bw
    nbytes += tail
    ready = wire + p.import_s
    return {"prefix_tokens": prefix, "n_tokens": n, "tt_compute_tokens": max(0, n - compute_from),
            "wire_bytes": nbytes, "tt_start": max(t0 + p.tt_request_overhead_s, tt_free), "prefill_end": prefill_end,
            "wire_end": wire, "ready": ready, "first_token": ready + p.rtx_step_s}


def tt_ttft(n_prompt: int, held: int, p: CostParams, tt_held: int = 0) -> float:
    return tt_pipeline(n_prompt, held, p, tt_held)["first_token"]


def predict(n_prompt: int, held: int, p: CostParams, tt_held: int = 0) -> dict:
    return {"rtx_ttft_s": round(rtx_ttft(n_prompt, held, p), 3),
            "tt_ttft_s": round(tt_ttft(n_prompt, held, p, tt_held), 3)}
