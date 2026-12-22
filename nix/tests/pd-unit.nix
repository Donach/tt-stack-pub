{
  pkgs,
  lib,
  tt-stack-pub,
}:

# Host-only unit tests for the P/D control plane (pd/). No cards, no GPUs, no model.
# Covers wire codec/checksum/resume, sender/receiver/broker fail-closed behavior,
# layout + GDN state import roundtrip, bfp frame slicing, routing policy and
# the public live-check corpus.
let
  system = "x86_64-linux";
  src = tt-stack-pub.outPath or tt-stack-pub;
  python = pkgs.python3.withPackages (ps: [
    ps.pytest
    ps.numpy
    ps.xxhash
    ps.torch
    ps.httpx
    ps.starlette
    ps.pyzmq
    ps.msgspec
  ]);
in
pkgs.runCommand "pd-unit-check"
  {
    nativeBuildInputs = [ python ];
  }
  ''
    set -euo pipefail
    cd $TMPDIR
    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider ${src}/tests/pd
    mkdir -p $out
    echo "pd-unit-check: ok" > $out/result
  ''
