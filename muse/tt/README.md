# Muse Tenstorrent prefill package

This draft packages the Muse TP2 runtime on the public Nix-built Tenstorrent
base. It uses two cabled Blackhole P150 cards (mesh 1×2), a 262,144-token
context, the packed INT4 target and assistant, and the BF16 Lightning
Indexer. The image contains code and no weights. The exact upstream
repositories and revisions are in [release.json](release.json).

## Native Tenstorrent launch

The schema 5.1 bundle exposes the `p150x2` profile and defaults to it.
`tt serve` mounts the Hugging Face cache and downloads the pinned target and
auxiliary weights. Follow each model repository's license and usage terms.
The image includes a wrapper that refuses extra KV listeners in this mode.
The current native launcher maps only one HTTP port through its container
network. Keep the port behind your firewall. This is the standalone
greedy text path. The CLI passes the caller's primary GID to Docker. If the
device nodes are group-owned by `tenstorrent`, run the command with that
primary group, for example through `sg tenstorrent` as a member of the group.

After the native launch passes its on-card checks and the bundle is
published, the install command will be:

```bash
tt serve donach/muse-glimmer-1.5-30b-tt --profile p150x2
```

## Split prefill and decode

Use the host-network image when gating the actual P/D split. It permits
the raw text KV transport on the selected link address and keeps raw media
KV on IPv4 loopback. Restrict HTTP and raw text KV to the trusted decode
host. Use an authenticated forwarding connection for media. Configure the
router with that connection's local port and the direct text KV endpoint.

On a host with both cards, the Tenstorrent driver and hugepages ready,
mount a verified weights directory from [the weight preparation tool](../weights/)
and writable per-image caches. Build and load the candidate OCI image, then start the server.

```bash
nix build .#muse-tt-image -o result-muse-tt-image
MUSE_TT_IMAGE=$(jq -r '.[0].RepoTags[0]' result-muse-tt-image/manifest.json)
skopeo copy "oci:result-muse-tt-image:${MUSE_TT_IMAGE##*:}" "docker-daemon:$MUSE_TT_IMAGE"
```

Set `MUSE_WEIGHTS`, `MUSE_PROGRAM_CACHE` and `MUSE_TENSOR_CACHE` to absolute
local paths. Set `TT_LINK_ADDRESS` to the prefill host's interface address
on the private P/D link.

```bash
docker run --rm --network host --ipc host \
  --device /dev/tenstorrent/0 --device /dev/tenstorrent/1 \
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G \
  --mount "type=bind,src=$MUSE_WEIGHTS,dst=/weights,readonly" \
  --mount "type=bind,src=$MUSE_PROGRAM_CACHE,dst=/root/.cache/tt-metal-cache" \
  --mount "type=bind,src=$MUSE_TENSOR_CACHE,dst=/cache/tensors" \
  "$MUSE_TT_IMAGE" --prepared-weights /weights --host "$TT_LINK_ADDRESS" \
  --port 8001 --pd-tcp-port 8000 --pd-media-tcp-port 18002
```

Create all bind-mount directories before starting Docker. Use a fresh
program cache when the TT image changes. An empty program cache makes
the first long request substantially slower. The prefill host receives CPU
vision embeddings through the media listener. The vision renderer, encoder,
router, and decoder run on the decode host.

## Build and verification

The Nix package exposes the OCI image, the native bundle and a cardless
check. The cardless check verifies image contents, validates native
manifest schema and generated container arguments, and checks startup
weight and port validation. Hardware tests still need to boot both packaged
modes. The split path also needs the routed greedy, paired GSM8K,
long-context retrieval and image/video import gates on the final artifacts.
