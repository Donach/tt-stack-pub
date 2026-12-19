# Fetch an OCI base image by digest as fixed-output inputs and unpack its rootfs.
#
# No docker, no skopeo, no trust-on-first-use hash: the registry manifest is pinned by the
# amd64 digest in images/base-images.json (gen-base-layers.sh checks the bytes against it), and
# each layer's digest IS the sha256 of its compressed blob, so every layer is a fixed-output
# derivation whose outputHash is read straight from nix/image/base-layers.json.
#
# The base is a parameter (`layersLock`): swapping to the release base or to a Nix-built rootfs
# later only changes this file's input, not in-base.nix or the build derivations.
{
  lib,
  runCommand,
  curl,
  cacert,
  jq,
  gnutar,
  zstd,
  findutils,
  coreutils,
  layersLock ? ./base-layers.json,
}:
let
  lock = builtins.fromJSON (builtins.readFile layersLock);
  hexOf = d: lib.removePrefix "sha256:" d;

  fetchLayer =
    digest:
    runCommand "oci-layer-${builtins.substring 0 12 (hexOf digest)}.tar.zst"
      {
        nativeBuildInputs = [
          curl
          cacert
          jq
        ];
        outputHashMode = "flat";
        outputHashAlgo = "sha256";
        outputHash = hexOf digest;
        SSL_CERT_FILE = "${cacert}/etc/ssl/certs/ca-bundle.crt";
      }
      ''
        tok=$(curl -fsS --retry 5 "https://ghcr.io/token?scope=repository:${lock.repo}:pull" | jq -r .token)
        # curl drops Authorization on the cross-host redirect to the blob CDN, which is what it wants.
        curl -fsSL --http1.1 --retry 8 --retry-all-errors --retry-delay 5 -H "Authorization: Bearer $tok" \
          "https://ghcr.io/v2/${lock.repo}/blobs/${digest}" -o $out
      '';

  # The lock lists layers in apply order; three of them are the same empty layer, fetched once.
  uniqueDigests = lib.unique (map (l: l.digest) lock.layers);
  fetched = lib.listToAttrs (
    map (d: {
      name = d;
      value = fetchLayer d;
    }) uniqueDigests
  );
  orderedLayers = map (l: fetched.${l.digest}) lock.layers;
in
{
  inherit lock fetched orderedLayers;

  # Apply the layers in order into one directory, honouring OCI whiteouts (.wh.NAME deletes NAME,
  # .wh..wh..opq empties the directory first). Runs unprivileged in the Nix sandbox, so ownership
  # is the builder's, setuid/setgid bits are dropped (the sandbox forbids them) and /dev nodes are skipped; Nix then canonicalises the store path (root
  # owner, no setuid bits, mtime 1). The user namespace in in-base.nix maps the build user to
  # uid 0 inside, which is what the toolchain expects to see.
  rootfs =
    runCommand "oci-rootfs-${builtins.substring 0 12 (hexOf lock.amd64Digest)}"
      {
        nativeBuildInputs = [
          gnutar
          zstd
          findutils
          coreutils
        ];
        passthru = { inherit lock; };
      }
      ''
        mkdir rootfs layer
        i=0
        for blob in ${lib.concatStringsSep " " orderedLayers}; do
          i=$((i+1))
          rm -rf layer; mkdir layer
          zstd -dc "$blob" | tar -x -C layer --no-same-owner --no-same-permissions \
            --exclude='dev/*' 2>tar.err || { cat tar.err; exit 1; }
          chmod -R u+rwX layer rootfs
          # whiteouts first, against what the earlier layers produced
          find layer -name '.wh..wh..opq' -print0 | while IFS= read -r -d "" m; do
            d=$(dirname "$m"); rel=''${d#layer}; rm -f "$m"
            [ -d "rootfs$rel" ] && find "rootfs$rel" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
          done
          find layer -name '.wh.*' -print0 | while IFS= read -r -d "" m; do
            d=$(dirname "$m"); b=$(basename "$m"); rel=''${d#layer}
            rm -rf "rootfs$rel/''${b#.wh.}"; rm -f "$m"
          done
          cp -a --remove-destination layer/. rootfs/
        done
        chmod -R u+rwX rootfs
        mv rootfs $out
        echo "layers applied: $i" >&2
      '';
}
