#!/usr/bin/env bash
# Build the rtxopt overlays from the installed vLLM 0.32.0 + the upstream diffs kept here (run on decode host after deploy).
# overlay/flashinfer.py   = 0.32.0 + vllm-pr60532-flashinfer.diff: vllm-project/vllm#60532 (merged 2026-10-22, in
#   v0.33.0rc0): FlashInfer fa2 decode of uniform multi-token (spec verify) queries below SM90 -> UNIFORM_BATCH ->
#   FULL_AND_PIECEWISE CUDA graphs with MTP. Used by RTXOPT_FI_FA2_SPEC=1.
# overlay-sl/vllm/...     = that + vllm-pr57352-on-0.32.diff: vllm-project/vllm#57352 (open, head 3f0023e0): plan fa2 from
#   CPU seq_lens bounds, so the builder no longer syncs on a seq_lens D2H copy every spec step. Rebased onto 0.32 here
#   (one warmup.py hunk re-placed by hand). 14 modules. Used by RTXOPT_SEQLEN_BOUNDS=1 (implies the #60532 overlay).
set -e
D=$(cd $(dirname $(readlink -f $0)) && pwd); V=${VLLM_DIR:-$HOME/vllmbench/venv/lib/python3.12/site-packages/vllm}
mkdir -p $D/overlay
cp $V/v1/attention/backends/flashinfer.py $D/overlay/flashinfer.py
patch -s $D/overlay/flashinfer.py < $D/vllm-pr60532-flashinfer.diff
grep -q _use_fa2_native_decode $D/overlay/flashinfer.py && echo "overlay/flashinfer.py built (#60532)"
rm -rf $D/overlay-sl; mkdir -p $D/overlay-sl
for f in $(grep '^+++ ' $D/vllm-pr57352-on-0.32.diff | awk '{print $2}'); do
  mkdir -p $D/overlay-sl/$(dirname $f); cp $V/${f#vllm/} $D/overlay-sl/$f
done
cp $D/overlay/flashinfer.py $D/overlay-sl/vllm/v1/attention/backends/flashinfer.py
(cd $D/overlay-sl && patch -s -p0 < $D/vllm-pr57352-on-0.32.diff)
grep -q compute_seq_lens_cpu_lower_bound $D/overlay-sl/vllm/v1/worker/gpu/model_runner.py && echo "overlay-sl built (#60532 + #57352)"
