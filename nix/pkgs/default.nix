{
  pkgs,
  lib ? pkgs.lib,
  src,
}:

# The packages of the RTX decode host. flake.nix merges this set into
# packages.x86_64-linux.
#
#   vllm-env                 Python 3.12 venv: vLLM 0.32.0 (CUDA 13), torch, FlashInfer (pinned PyPI wheels)
#   pd-split                 router, broker, KV connector and prompt guard in the production layout
#   pd-router-python         the router's interpreter (nixpkgs Python with httpx, starlette, transformers, uvicorn)
#   rtxopt-native-source     native sm_86 kernels built from rtx/rtxopt sources
#   rtxopt-native-prebuilt   the production kernel binaries, accepted by sha256 (not redistributed)
#   rtxopt                   rtxopt + vLLM overlays + kernels built from source
#   rtxopt-prebuilt          rtxopt + vLLM overlays + production kernel binaries
#   draft-vocab-public       public-corpus draft vocabulary ranking for RTXOPT_DRAFT_VOCAB_FILE
let
  vllm-env = import ./vllm-env { inherit pkgs lib; };
  rtxopt-native-source = import ./rtxopt/native-source.nix {
    inherit
      pkgs
      lib
      src
      vllm-env
      ;
  };
  rtxopt-native-prebuilt = import ./rtxopt/native-prebuilt.nix { inherit pkgs lib; };
  mkRtxopt = native: import ./rtxopt { inherit pkgs lib src native; };
in
{
  inherit vllm-env rtxopt-native-source rtxopt-native-prebuilt;

  pd-split = import ./pd-split.nix { inherit pkgs lib src; };

  # The production router interpreter: nixpkgs Python, no torch.
  pd-router-python = pkgs.python3.withPackages (ps: [
    ps.httpx
    ps.starlette
    ps.jinja2 # transformers apply_chat_template needs it; transformers does not propagate it
    ps.transformers # tokenize_hf: AutoTokenizer and the chat template
    ps.uvicorn
    ps.pyzmq
    ps.msgspec
  ]);

  rtxopt = mkRtxopt rtxopt-native-source;
  rtxopt-prebuilt = mkRtxopt rtxopt-native-prebuilt;

  draft-vocab-public = import ./draft-vocab-public.nix { inherit pkgs src; };
}
