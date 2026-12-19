# Stage 2, task 1: the stage-1 source trees as a store path.
#
# A fixed-output derivation (FOD) that runs tools/image-archive/stage-tree.py with network, then
# pins the result by NAR hash. Why a FOD and not a pure derivation from the lock's inputs:
#   * stage-tree.py is what stage 1 proved byte-exact against the image manifest (compare-tree PASS,
#     two from-scratch runs agree). A pure re-expression (fetchgit of the fork, replay of the
#     graft commit, patch/sed/wire scripts, git archive with export-subst) would be a second
#     implementation of the same recipe that has to be re-proved. The FOD re-uses the first.
#   * the graft commit id (b9bb5825...) is baked into cmake/version.cmake by `git archive`
#     (export-subst); stage-tree.py recreates that commit exactly and refuses on any mismatch
#     (lock expected_commit / expected_tree / expected_tree_sha256), so a wrong fetch can never
#     produce an output, with or without the Nix hash.
#   * the FOD's own hash is a second, independent pin: it covers the builder tree (what the C++ is
#     built from), which the lock does not hash.
# The cost is a one-time network fetch at the first build (fork 3b31bad4, plugin, one raw file);
# afterwards the output is a normal substitutable store path. If a fetched object changed, the FOD
# fails twice over (stage-tree refusal, NAR hash mismatch); it never silently differs.
#
# Output layout:
#   metal/    stage-1 /opt/tt-metal-src (the image's source overlay)
#   plugin/   stage-1 /opt/vllm-tt-plugin
#   builder/  the C++ build tree: fork + A-op graft + the four K-op trees + register_k_ops edits
#             + patches 0024..0033 (host C++, kernel sources). This is what the wheel is compiled from.
#             It already carries register_k_ops' edits (stage-tree applies them for its own builder).
{
  lib,
  runCommand,
  python3,
  git,
  gnupatch,
  gnutar,
  zstd,
  cacert,
  outputHash ? "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
}:
let
  root = ../..;
  # Only the lock's inputs: a change elsewhere in the repo must not re-run the fetch.
  repo = lib.fileset.toSource {
    inherit root;
    fileset = lib.fileset.unions [
      (root + "/tools/image-archive/stage-tree.py")
      (root + "/images/pk3r-b0332226/sources.lock.json")
      (root + "/patches")
      (root + "/third_party/k-ops")
      (root + "/third_party/recovered")
      (root + "/bench/profile/register_k_ops.py")
    ];
  };
in
runCommand "tt-metal-stage1-trees"
  {
    nativeBuildInputs = [
      python3
      git
      gnupatch
      gnutar
      zstd
    ];
    outputHashMode = "recursive";
    outputHashAlgo = "sha256";
    inherit outputHash;
    SSL_CERT_FILE = "${cacert}/etc/ssl/certs/ca-bundle.crt";
    NIX_SSL_CERT_FILE = "${cacert}/etc/ssl/certs/ca-bundle.crt";
    GIT_SSL_CAINFO = "${cacert}/etc/ssl/certs/ca-bundle.crt";
    passthru = { inherit repo; };
  }
  ''
    cp -r ${repo} repo
    chmod -R u+w repo
    python3 repo/tools/image-archive/stage-tree.py --work $PWD/work
    mkdir $out
    mv work/metal work/plugin work/builder $out/
    cp work/STAGED.json $out/STAGED.json
  ''
