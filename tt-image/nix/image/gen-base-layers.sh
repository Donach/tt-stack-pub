#!/usr/bin/env bash
# Regenerate nix/image/base-layers.json from images/base-images.json (anonymous GHCR pull token).
set -euo pipefail
cd "$(dirname "$0")/../.."
tag_key=${1:-build}
repo=$(jq -r ".bases.$tag_key.tag" images/base-images.json | sed -E 's#^ghcr.io/(.*):[^:]*$#\1#')
dig=$(jq -r ".bases.$tag_key.amd64Digest" images/base-images.json)
tok=$(curl -fsS "https://ghcr.io/token?scope=repository:$repo:pull" | jq -r .token)
m=$(curl -fsS -H "Authorization: Bearer $tok" \
  -H "Accept: application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json" \
  "https://ghcr.io/v2/$repo/manifests/$dig")
# The manifest bytes must hash to the pinned digest.
test "sha256:$(printf %s "$m" | sha256sum | cut -d' ' -f1)" = "$dig"
jq -n --argjson m "$m" --slurpfile b images/base-images.json --arg k "$tag_key" --arg repo "$repo" '{
 note:"Layer list of the \($k) base amd64 manifest. Layer digest = sha256 of the compressed blob, so each layer is a fixed-output fetch with no trust-on-first-use hash. Regenerate with nix/image/gen-base-layers.sh.",
 repo:$repo, tag:$b[0].bases[$k].tag, indexDigest:$b[0].bases[$k].indexDigest, amd64Digest:$b[0].bases[$k].amd64Digest,
 config:$m.config.digest, layers:[$m.layers[]|{digest,size,mediaType}]}'
