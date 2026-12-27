{
  pkgs,
  lib,
  src,
  native,
  rtxoptSource ? "${src}/rtx/rtxopt",
}:

# The rtxopt directory that the decode puts first on PYTHONPATH.
#
# Contents:
#   - rtx/rtxopt from this repository (sitecustomize.py and the lever modules);
#   - overlay/ and overlay-sl/: vLLM v0.32.0 modules with the two upstream
#     diffs applied. These are the steps of build-overlay.sh. sitecustomize.py
#     finds both directories next to itself;
#   - the native sm_86 kernels from `native` (native-source.nix or
#     native-prebuilt.nix), at the paths that the modules read.
#
# The draft vocabulary ranking is not in this directory. The pd-decode module
# gives it through RTXOPT_DRAFT_VOCAB_FILE.
let
  vllmSrc = pkgs.fetchFromGitHub {
    owner = "vllm-project";
    repo = "vllm";
    rev = "v0.32.0";
    hash = "sha256-0PCIVC0PuW4uiKRoy159HmwIBg26Chq65XFiWyZ0CMM=";
  };
in
pkgs.runCommand "rtxopt-${native.kind}"
  {
    nativeBuildInputs = [ pkgs.patch ];
    passthru = { inherit native vllmSrc; };
    meta.description = "rtxopt (vLLM 0.32 levers for the RTX 3080 decode) with overlays and ${native.kind} kernels";
  }
  ''
    cp -r ${rtxoptSource} $out
    chmod -R u+w $out
    cd $out

    V=${vllmSrc}/vllm
    rm -rf overlay overlay-sl
    mkdir -p overlay
    cp $V/v1/attention/backends/flashinfer.py overlay/flashinfer.py
    chmod u+w overlay/flashinfer.py
    patch -s overlay/flashinfer.py < vllm-pr60532-flashinfer.diff
    for f in $(grep '^+++ ' vllm-pr57352-on-0.32.diff | awk '{print $2}'); do
      mkdir -p overlay-sl/$(dirname $f)
      cp $V/''${f#vllm/} overlay-sl/$f
      chmod u+w overlay-sl/$f
    done
    cp overlay/flashinfer.py overlay-sl/vllm/v1/attention/backends/flashinfer.py
    (cd overlay-sl && patch -s -p0 < ../vllm-pr57352-on-0.32.diff)
    find . -name '*.orig' -delete
    grep -q _use_fa2_native_decode overlay/flashinfer.py
    grep -q compute_seq_lens_cpu_lower_bound overlay-sl/vllm/v1/worker/gpu/model_runner.py

    # Native kernels: real copies (not links), at the paths the modules read.
    (cd ${native} && find -L . -type f) | while read -r f; do
      install -Dm755 "${native}/$f" "$out/$f"
    done
    chmod 644 fi_ipc_rtx/prebuilt/*.sha256

    # Every module that the production flags import must be present.
    for m in sitecustomize ar_pace ar_q8_ref attn_splitkv draft_head_q embed_host \
             fastdeq_native k8v4 kv4_3d marlin_f16acc prob_draft sample_sparse topk_gather \
             fi_ipc_rtx/fi_ipc_rtx; do
      test -f $m.py || { echo "rtxopt: $m.py is missing" >&2; exit 1; }
    done
    for f in libfastdeq_native.so libfast_draft_topk.so \
             marlin_f16acc/build/rtxopt_marlin_v3/rtxopt_marlin_v3.so \
             fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so \
             fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so.sha256; do
      test -f $f || { echo "rtxopt: $f is missing" >&2; exit 1; }
    done
  ''
