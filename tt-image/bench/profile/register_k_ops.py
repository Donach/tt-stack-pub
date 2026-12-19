#!/usr/bin/env python3
"""Register the three grafted K/M ops (gdn_conv_gates, gdn_norm_gate, attn_prep)
in the transformer module's build + nanobind wiring.

decode_gated_delta_rule is already registered upstream (lever A, #53587); only
its SOURCES were replaced by the packed-patched tree, so it needs no edit here.

Every edit is anchor-based with an exact expected count -- a drifted anchor
fails loudly rather than fuzzing, which is the discipline the K work used.
"""
import sys

OPS = "/tt-metal/ttnn/cpp/ttnn/operations/transformer"
NEW = ["gdn_conv_gates", "gdn_norm_gate", "attn_prep"]


def sub_once(text, anchor, replacement, what):
    n = text.count(anchor)
    assert n == 1, f"{what}: anchor found {n} times, expected 1"
    return text.replace(anchor, replacement)


# --- sources.cmake -----------------------------------------------------------
p = f"{OPS}/sources.cmake"
s = open(p).read()
assert "gdn_conv_gates" not in s, "sources.cmake already registered"

srcs = "".join(
    f"    {op}/{op}.cpp\n"
    f"    {op}/device/{op}_device_operation.cpp\n"
    f"    {op}/device/{op}_program_factory.cpp\n"
    for op in NEW
)
s = sub_once(
    s,
    "    decode_gated_delta_rule/decode_gated_delta_rule.cpp\n)",
    "    decode_gated_delta_rule/decode_gated_delta_rule.cpp\n" + srcs + ")",
    "sources.cmake TTNN_OP_TRANSFORMER_SRCS",
)
nb = "".join(f"    {op}/{op}_nanobind.cpp\n" for op in NEW)
s = sub_once(
    s,
    "    decode_gated_delta_rule/decode_gated_delta_rule_nanobind.cpp\n",
    "    decode_gated_delta_rule/decode_gated_delta_rule_nanobind.cpp\n" + nb,
    "sources.cmake TTNN_OP_TRANSFORMER_NANOBIND_SRCS",
)
open(p, "w").write(s)

# --- CMakeLists.txt kernel glob ---------------------------------------------
# tt-metal JIT-compiles device kernels from disk; the glob is what installs
# them next to the library. Anchored on decode_gated_delta_rule, not the
# external project's gdn_decay (an op they carry and we do not).
p = f"{OPS}/CMakeLists.txt"
s = open(p).read()
assert "gdn_conv_gates" not in s, "CMakeLists.txt already registered"
s = sub_once(
    s,
    "    decode_gated_delta_rule/device/kernels/*.cpp\n)",
    "    decode_gated_delta_rule/device/kernels/*.cpp\n"
    + "".join(f"    {op}/device/kernels/*.cpp\n" for op in NEW)
    + ")",
    "CMakeLists.txt kernel glob",
)
open(p, "w").write(s)

# --- transformer_nanobind.cpp ------------------------------------------------
p = f"{OPS}/transformer_nanobind.cpp"
s = open(p).read()
assert "gdn_conv_gates" not in s, "transformer_nanobind.cpp already registered"
s = sub_once(
    s,
    '#include "decode_gated_delta_rule/decode_gated_delta_rule_nanobind.hpp"\n',
    '#include "decode_gated_delta_rule/decode_gated_delta_rule_nanobind.hpp"\n'
    + "".join(f'#include "{op}/{op}_nanobind.hpp"\n' for op in NEW),
    "nanobind includes",
)
s = sub_once(
    s,
    "    bind_decode_gated_delta_rule(mod);\n",
    "    bind_decode_gated_delta_rule(mod);\n"
    + "".join(f"    bind_{op}(mod);\n" for op in NEW),
    "nanobind bind calls",
)
open(p, "w").write(s)

print("registered:", ", ".join(NEW))
