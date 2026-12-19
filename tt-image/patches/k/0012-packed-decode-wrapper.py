"""Add the packed decode entry point to ttnn_delta_rule_ops.py — K milestone 2's
missing Python half.

WHY THIS FILE EXISTS. The external project's wire-k2.sh and wire-k3.sh both open
with `cp ~/kwork/ttnn_delta_rule_ops.py ~/wrap-K/`, and that file is not in their
repository (audited 2026-09-05, EXTERNAL-LEDGER.md). Everything else K needs is
public: the op trees, patch_packed.py, every wire script. This one file is the
whole blocker for K2, K3, K4 and K5 — rows 1-3 of the ranked headroom table.

So we write it. The C++ side is theirs (patch_packed.py, verified applying and
linking on our tree); this is only the Python entry that reaches it, mirroring
_decode_gated_delta_rule_fused which #53587 already gives us.

Idempotent: refuses if already applied.
"""
import io
import os
import sys

PATH = os.environ.get(
    "WRAPPER",
    "/opt/tt-metal-src/models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py",
)

ADDITION = '''

_packed_decode_op_cache = None
_PACKED_DECODE_OP_MISSING = object()
_packed_decode_engaged_logged = False


def _packed_decode_op():
    """Resolve ttnn.transformer.decode_gated_delta_rule_packed once (cached).

    Same contract as _fused_decode_op: returns None after a one-time warning when
    the binding is absent, so the caller falls back rather than raising. tp.py's
    gate also checks hasattr, so a missing binding fails CLOSED -- which is why
    the A/B asserts on the engagement line rather than on the flag being set."""
    global _packed_decode_op_cache
    if _packed_decode_op_cache is None:
        _packed_decode_op_cache = getattr(
            getattr(ttnn, "transformer", None), "decode_gated_delta_rule_packed", None
        )
        if _packed_decode_op_cache is None:
            _packed_decode_op_cache = _PACKED_DECODE_OP_MISSING
            warnings.warn(
                "QWEN_GDN_PACKED_QKV is set but ttnn.transformer.decode_gated_delta_rule_packed"
                " is not available in this ttnn build; falling back to the sliced path.",
                stacklevel=2,
            )
    return None if _packed_decode_op_cache is _PACKED_DECODE_OP_MISSING else _packed_decode_op_cache


def recurrent_gated_delta_rule_decode_packed_ttnn(
    qkv,
    beta,
    g,
    Nk,
    Nv,
    Dk,
    Dv,
    scale=None,
    initial_state=None,
    device=None,
    high_precision=False,
    inplace_state=False,
    return_row_major=False,
):
    """T=1 decode from a PACKED [1, B, C] q|k|v tile tensor (K milestone 2).

    The conv+gates kernel already produces q, k and v contiguous in one tensor,
    channels head-major. The packed op's reader gathers head (b, h)'s rows
    straight out of that layout and takes q/k from GQA source head h // rf, so
    the model's three slices, three reshapes and two repeat_interleaves all
    disappear -- 13 ops per GDN layer, on 48 layers.

    Returns (o, state), matching the unpacked entry.

    return_row_major skips the TILE relayout on o. The op writes o ROW_MAJOR
    (its exclusive-page write shape) and the stock decode graph feeds o into
    rms_norm, which needs TILE -- so the relayout is on by default. Milestone 3
    turns it off, because the norm+gate kernel consumes ROW_MAJOR directly and
    the relayout would be work done only to be undone.
    """
    op = _packed_decode_op()
    if op is None:
        return None

    global _packed_decode_engaged_logged
    if not _packed_decode_engaged_logged:
        _packed_decode_engaged_logged = True
        # One-shot engagement evidence, same discipline as lever A: proves the
        # env opt-in resolved the binding AND that this call site routed through
        # it. A control arm must never print this.
        print(
            "QWEN_GDN_PACKED_QKV engaged: ttnn.transformer.decode_gated_delta_rule_packed"
            f" (B={qkv.shape[1]} Nk={Nk} Nv={Nv} Dk={Dk} Dv={Dv}"
            f" inplace_state={inplace_state} row_major_out={return_row_major})",
            flush=True,
        )

    # high_precision mirrors the unpacked path: fp32 through the step avoids
    # bf16 decay quantisation error accumulating over a long decode. qkv is one
    # tensor here rather than three, so it is one cast rather than three.
    if high_precision:
        qkv = ttnn.typecast(qkv, ttnn.float32)
        beta = ttnn.typecast(beta, ttnn.float32)
        g = ttnn.typecast(g, ttnn.float32)
        if initial_state is not None and initial_state.dtype != ttnn.float32:
            initial_state = ttnn.typecast(initial_state, ttnn.float32)

    o, h = op(
        qkv=qkv,
        beta=beta,
        g=g,
        num_k_heads=Nk,
        num_v_heads=Nv,
        head_k=Dk,
        head_v=Dv,
        scale=scale if scale is not None else Dk**-0.5,
        initial_state=initial_state,
        inplace_state=inplace_state,
        # DRAM for the same reason the unpacked path uses it: the new state is
        # [B,H,K,V] and does not fit L1 at batch. See SATURATION-AND-SRAM.md --
        # partial L1 residency is a separate, later lever.
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if not return_row_major:
        o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)
    return o, h
'''


def main():
    s = io.open(PATH, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    if "recurrent_gated_delta_rule_decode_packed_ttnn" in s:
        print("already applied")
        return 0
    # Anchor on the unpacked entry so we land after it rather than at EOF: the
    # file may grow other tails, and appending blind would silently stop being
    # "after the thing this mirrors".
    anchor = "def recurrent_gated_delta_rule_decode_ttnn("
    if anchor not in s:
        print("FATAL: anchor missing -- the wrapper this mirrors is not in this file", file=sys.stderr)
        return 1
    for need in ("import warnings", "_fused_decode_op_cache"):
        if need not in s:
            print(f"FATAL: expected {need!r} in the file; #53587 graft missing?", file=sys.stderr)
            return 1
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(s.rstrip("\n") + "\n" + ADDITION)
    print("packed decode wrapper appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
