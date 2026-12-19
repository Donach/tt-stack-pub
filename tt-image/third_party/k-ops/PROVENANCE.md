# K-op provenance

These four op trees exist only inside the production image `vllm-tt:k2-mr-pk3r`
(image id `sha256:b0332226b40770ddd8f62d11f2b3cc4ff19617f1f440fda31120987611398e25`,
see `images/pk3r-b0332226/README.md`). They were never committed upstream of the image.
They are copied here byte for byte with `tar` from the flattened rootfs.

## Source paths in the image

| Op in this repo | Path in the image |
|---|---|
| `gdn_conv_gates/` | `/opt/tt-metal-src/ttnn/cpp/ttnn/operations/transformer/gdn_conv_gates` |
| `gdn_norm_gate/` | `/opt/tt-metal-src/ttnn/cpp/ttnn/operations/transformer/gdn_norm_gate` |
| `attn_prep/` | `/opt/tt-metal-src/ttnn/cpp/ttnn/operations/transformer/attn_prep` |
| `decode_gated_delta_rule/` | `/opt/tt-metal-src/ttnn/cpp/ttnn/operations/transformer/decode_gated_delta_rule` |

Each directory holds 12 files, 48 in total, no symlinks. The per-file manifest lines
are in `images/pk3r-b0332226/manifest.tsv.zst` (the `/opt/tt-metal-src/...` paths).

Copy command used:

```
tar -C <rootfs>/opt/tt-metal-src/ttnn/cpp/ttnn/operations/transformer \
    -cf - gdn_conv_gates gdn_norm_gate attn_prep decode_gated_delta_rule \
  | tar -xf - -C third_party/k-ops
```

## SHA-256 of each file

Relative to `third_party/k-ops/`:

```
9aeba2de7a4c693677b5f8ceaf1a32e139808a025003615fb7c2cd4de09107e3  attn_prep/attn_prep.cpp
cbde502845bb67c50dfcd97200c5503cc11c786d0cc42a6be89142875023218d  attn_prep/attn_prep.hpp
8606d7d70ae2c06c0f72b5a6b60af528feba33ecb3f958f0ce7b242ae441e24c  attn_prep/attn_prep_nanobind.cpp
6be6099395fc3611fbfe8cc6b4e62706195d32f981c837433b4ef1c71069ea5d  attn_prep/attn_prep_nanobind.hpp
6a1c85e09b4acab45cd26655bb3f205c89cd0d0db8329d2c9111125f5cbf9076  attn_prep/device/attn_prep_device_operation.cpp
8c7be0de3b72460a881f3c6ea474ea3c02a7725dfa5e1c13c6245abb8add32f7  attn_prep/device/attn_prep_device_operation.hpp
207f1e173a4aecbb647fc06e6ef30baac8fa6880abd3dfcaca51251950f812da  attn_prep/device/attn_prep_device_operation_types.hpp
757880fa91b955b6c3aec5b5cb92807bc6d9c069d9f535a8bd731255254736e3  attn_prep/device/attn_prep_program_factory.cpp
d83a4624c51871ac1ca02fd38e49811a48de2fc96ae3f0f7d7ae4f09b4d70ff0  attn_prep/device/attn_prep_program_factory.hpp
90090093c05df47a68b1bc8860c45c90f58f9adc5571d9d2432355bcde6d4be8  attn_prep/device/kernels/compute/attn_prep.cpp
4617d4bd37c03b6461f55ed628c53626e76c50003846bab82a473c2e7cf2380f  attn_prep/device/kernels/dataflow/reader_attn_prep.cpp
e960d2557a0eafa45c9e688903304d484bc3f51369ab54f20b121d68a5c8a6c0  attn_prep/device/kernels/dataflow/writer_attn_prep.cpp
3bb788dbd77d87e92dc00f5cf6d692730f3651aa390b99a9d20fed00364d142c  decode_gated_delta_rule/decode_gated_delta_rule.cpp
8d56492310f11135b655bf9641437a16c79ca4149cdd86946e49b57511cf66b0  decode_gated_delta_rule/decode_gated_delta_rule.hpp
f59d3b6f0ccdd99b182ac11fa070e11e708463f41c57d9388283d3cb2656f6ce  decode_gated_delta_rule/decode_gated_delta_rule_nanobind.cpp
80b0f4703d425fa86316c9d316365cedd05f3075f5e40e8d8afd710a4f53f077  decode_gated_delta_rule/decode_gated_delta_rule_nanobind.hpp
bda54201e411e66b8678346d291c4e9f1e0acf7580208685b6008054f2efbb86  decode_gated_delta_rule/device/decode_gated_delta_rule_device_operation.cpp
fd699e3453d514667a5d81100420c661deab089481e188c2d1e9551f2ec31cbd  decode_gated_delta_rule/device/decode_gated_delta_rule_device_operation.hpp
ba621a6002b2e537a13d3da2d0d4fb410167af73abacd98471cdb883c5165822  decode_gated_delta_rule/device/decode_gated_delta_rule_device_operation_types.hpp
0a05761a965cde51962fcdc2c22a235e877b46258fad8e0868ac8d922f473e6c  decode_gated_delta_rule/device/decode_gated_delta_rule_program_factory.cpp
a79156a3e6b6faa0847458ef899721a60a3fce40d987e35565492c6aa8f86c20  decode_gated_delta_rule/device/decode_gated_delta_rule_program_factory.hpp
4dcbd2195d1d1af4e31c1a58f838c7cd55c453c311f4aac430e0ed867d62a45f  decode_gated_delta_rule/device/kernels/compute/decode_gated_delta_rule.cpp
1eb895afc149798b654e3de61d6b2c3e7b84c6e275d739c4c3ce13134fa208b7  decode_gated_delta_rule/device/kernels/dataflow/reader_decode_gated_delta_rule.cpp
b38dfa3edaf932ba4672bb921c847b28ddda4fc32fe1eaeace24fdec313ee86c  decode_gated_delta_rule/device/kernels/dataflow/writer_decode_gated_delta_rule.cpp
a726fb8176993fed5b8f39b60358238f72bda7543c3afb2988255d08b699ca4f  gdn_conv_gates/device/gdn_conv_gates_device_operation.cpp
210add71dbed60f3704123b7f324f24e12d00e5c62209fc9f6360d5a2c844962  gdn_conv_gates/device/gdn_conv_gates_device_operation.hpp
f5428a7cf5871f37a1381be9d2f5f30a5a0052667f2127a4f450d0be975d59ca  gdn_conv_gates/device/gdn_conv_gates_device_operation_types.hpp
0d02d3422ede6f814d9663ee4d739f16399b5bdf543c66f754db5f20127429f5  gdn_conv_gates/device/gdn_conv_gates_program_factory.cpp
0da569a6259422490af81ebf391030aa9d5d4edd9807fc1fbec79af07d65dc60  gdn_conv_gates/device/gdn_conv_gates_program_factory.hpp
9bdc2e38ef8415c2d4c9b4c7211972d7d61e39c6defed34acf19d7b9549391da  gdn_conv_gates/device/kernels/compute/gdn_conv_gates.cpp
6662bbbefd64c13341af3839bb8543c38520fe0b7ed91c0b5f6a9fe5a55c418f  gdn_conv_gates/device/kernels/dataflow/reader_gdn_conv_gates.cpp
0e4193a0aa4eff3aaae2ce9b6fcf96eae282dffb3a65a59cf1eeb81882b9dce3  gdn_conv_gates/device/kernels/dataflow/writer_gdn_conv_gates.cpp
58bacb288f1cd9d53bbf4cf9204ef603f5b6f435bd93f289ba3288e5664ef7f7  gdn_conv_gates/gdn_conv_gates.cpp
b738bdec66dcc80002d582d73fe4e49dc988541442380015ec7080cb289d0332  gdn_conv_gates/gdn_conv_gates.hpp
4d9e9f165b1e523681222b4c5b5162a819a4d7a707d5641cf8352ee16ac6797e  gdn_conv_gates/gdn_conv_gates_nanobind.cpp
cd929a0082bab23dac782aa8897cc1492b58df9b599376a8860d9d6f2f6c4c1c  gdn_conv_gates/gdn_conv_gates_nanobind.hpp
efffa91aae52ebd3d655511ee667681878212a567c8581069722ff8c9ca3cb4d  gdn_norm_gate/device/gdn_norm_gate_device_operation.cpp
354220c07a697a3f0fc84b3c327d8bffae50177cab3d8287deb2f7a559c36c53  gdn_norm_gate/device/gdn_norm_gate_device_operation.hpp
6eda37b5bc726da43b4fb7ac36b734149b1d00aca6637b4dcc5b224976d5893a  gdn_norm_gate/device/gdn_norm_gate_device_operation_types.hpp
1859bda8dd90608ae6101403964b2ad8cf074c3c96768c12ee18ff620b82ec51  gdn_norm_gate/device/gdn_norm_gate_program_factory.cpp
7c72cbb36f7227310d4a195d65a6a5441031c8d3587c07d8e80388b7c6e5f3a6  gdn_norm_gate/device/gdn_norm_gate_program_factory.hpp
b05026471619a7262ddd75aacca22a88785c7e6734ddceda8ea8cb150cf155c2  gdn_norm_gate/device/kernels/compute/gdn_norm_gate.cpp
25fb7e978d21232757b2250be997e7aa02b5022d1b7c556648c614ee36982f7f  gdn_norm_gate/device/kernels/dataflow/reader_gdn_norm_gate.cpp
68e7109378c680a35282c413d4e471824fac311b49c54ead613c7d718a95b36c  gdn_norm_gate/device/kernels/dataflow/writer_gdn_norm_gate.cpp
3b2dabd64ff3ead40cf10658f27b70cebde0731f5f3eb18201ad75a379e67949  gdn_norm_gate/gdn_norm_gate.cpp
ff5c1574d5b8e52be77590bf2a8d1ccffb676841def9c1415b3941867fc80926  gdn_norm_gate/gdn_norm_gate.hpp
c5ccb96e8b2186f1055453c64d9a7d9e668e6ed64b3e4df677802d57f29b1ed2  gdn_norm_gate/gdn_norm_gate_nanobind.cpp
3c58e3faa6bd179e63189a51154bd9e3af97b91691bdd238b3e5bb4c740c39d6  gdn_norm_gate/gdn_norm_gate_nanobind.hpp
```

## Copyright and license headers (verbatim)

Every file's first 40 lines were scanned for SPDX, copyright and license text.
Each of the 48 files carries exactly the two lines below as the header. No
other copyright or license text was found in these trees.

```
// SPDX-FileCopyrightText: © 2026 Thatch Cloud
// SPDX-License-Identifier: Apache-2.0
```

36 files carry the Thatch Cloud line. These are the `gdn_conv_gates`, `gdn_norm_gate` and `attn_prep` files.

```
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
```

12 files carry the Tenstorrent USA line. These are the `decode_gated_delta_rule` files.

Note: the two copyright holders differ across the trees. No licensing decision is made here.

## Files without an SPDX or license header

None. All 48 files carry an SPDX header.

## Not copied

The op-level build fragments in the image (`ttnn/cpp/ttnn/operations/transformer/CMakeLists.txt`,
`sources.cmake`, `transformer_nanobind.cpp`/`.hpp`) sit outside these four op directories.
They are not copied here and are not in scope for this provenance.
