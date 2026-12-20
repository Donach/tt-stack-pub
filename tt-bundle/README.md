# tt-cli bundle of the TT prefill server

This directory builds the production Tenstorrent prefill server of this repository as a tt-cli bundle
(tt-model manifest schema 5.1). A user with two P150 cards then starts it with one command:

```bash
tt serve donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --port 8000
```

The bundle is built by Nix. It is not built with `docker build` or `tt-model package`.

## What the bundle contains

| Part | Source |
| --- | --- |
| `image/` | The `tt-image` target `image-serve` (22 layers, `vllm-tt:k2-mr-pk3r-serve`), plus one adapter layer: `/opt/tt-bundle/entrypoint.py`, `/opt/tt-bundle/serving.json`, and the directories of `/opt/tt-metal-src` made writable. An OCI layout with uncompressed layers. The base layers are the same blobs as the published image. |
| `tt_kernel_manifest.json` | Written by tt-model's own code (`ContainerManifest.to_wire`) from `release.json` and `configs/tt-serving.args.json`. |
| `README.md` | The model card, written by tt-model's own `render_model_card` from the `card` block of `release.json`. |
| `code/` | The 113 serving files of `tt-image/serve/files.json` and the two adapter files, at their paths in the image. |
| `requirements.lock` | The Python wheels of the image venv (`tt-image/nix/image/venv-lock.json`), with hashes. |
| `provenance/` | `release.json`, `serving.json`, and the `tt-image` pins and source locks. |
| `LICENSE`, `NOTICE` | Apache-2.0, and the notices of the image contents and the weights. |

The weights are not in the bundle. tt-model downloads them into the host HF cache before it starts the container:
`donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt` at `53cb5fef0789a3cf0452553ecab080d76d25df36`.

The MTP draft head comes from the same snapshot (`QWEN36_MTP_BATCH_WEIGHTS` = the weights snapshot). Production read
it from `bottlecapai/ThinkingCap-Qwen3.8-27B-FP8` at `e55ba7f6`; the 15 `mtp.*` tensors in shard 4 of the served
checkpoint are sha256-identical to those, and `mtp_batch.py` reads only the `mtp.*` keys of the index. So the bundle
needs no auxiliary weights.

The repository is gated. The user must accept its terms on Hugging Face and log in (`hf auth login`).

## Files

| File | What it does |
| --- | --- |
| `release.json` | Names, weights, hardware, memory policy, card text. The env and the vLLM args are not here: they come from `configs/tt-serving.env` and `configs/tt-serving.args.json`. |
| `entrypoint.py` | The container entrypoint. It changes the `vllm serve <repo> ...` launch of tt-model into the production `api_server` command. |
| `mkbundle.py` | Writes `serving.json`, the image layout and the bundle directory. |
| `validate.py` | Checks a built bundle with tt-model's own code. |
| `test_entrypoint.py` | Unit tests of the entrypoint. |
| `docker_check.py` | Loads the image with tt-model's `oci.load` and runs it as a stranger uid, in dry-run mode, without a card. Needs docker. |
| `default.nix` | The Nix build: tt-model, tt-cli, the bundle, the stub bundle and the checks. |
| `NOTICE` | The third-party notice file of the bundle. |

## Build and check

You need Linux x86_64 with Nix. The full bundle needs the `tt-image` build (see `tt-image/README.md`: about
2 hours and 120 GB of disk from an empty store).

```bash
nix build -f tt-bundle bundle -o result-bundle        # the bundle directory (image blobs are symlinks)
nix build -f tt-bundle validate -L                     # validate.py on it; must end "0 FAIL"
nix build -f tt-bundle tt-cli tt-model                 # the pinned CLIs: tt 1.3.1 and tt-model d121c509
```

The flake check `checks.x86_64-linux.tt-bundle` (`nix/tests/tt-bundle.nix`) runs without the `tt-image` build. It
builds the same bundle on a small stub base image and runs:

1. the entrypoint unit tests,
2. `validate.py` on the stub bundle,
3. `tt-model serve --print` and `tt serve --dry-run` with the real CLIs, to show that the bundle options reach the
   container.

On a host with docker (no card needed), check that docker loads the image under the manifest's tag and that the
entrypoint runs as a uid the image does not know:

```bash
cp -rL result-bundle ./stage && chmod -R u+w ./stage
nix build -f tt-bundle python -o pyenv && ./pyenv/bin/python -I tt-bundle/docker_check.py ./stage
```

Before a publish, check the pinned weights index on the Hub (needs network and an HF token with access):

```bash
nix shell -f tt-bundle python -c python tt-bundle/validate.py result-bundle --configs configs --check-hub
```

## Publish (owner only)

`tt-model push` writes into the directory, so copy the bundle out of the Nix store first:

```bash
cp -rL result-bundle ./stage && chmod -R u+w ./stage
tt-model push ./stage --repo donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --private
tt serve donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --port 8000      # on a P150 pair, before going public
```

## How `tt serve` maps onto the production server

tt-model starts the container like this (abridged; `tt-model serve --print` shows all of it):

```text
docker run --user <your uid>:<gid> --ipc host --device /dev/tenstorrent/N ...
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G
  -v ~/.cache/huggingface:/hf -v ~/.cache/tt-model/<name>/cache:/cache -v .../tensors:/tensor-cache
  --publish 8000:8000 -e MESH_DEVICE=P300 -e HF_MODEL=<weights repo>
  <image> vllm serve <weights repo> --revision <sha> --max-model-len 262144 ... --port 8000 [your args]
```

The entrypoint then does this:

1. It finds the weights snapshot in `/hf` and checks the files the engine reads (including the `mtp.*` shard). If a file is missing, it stops
   with exit code 97 and tells the user what to do.
2. It applies the production env of `configs/tt-serving.env`. It fills the per-site values:

   | Variable | Value |
   | --- | --- |
   | `HF_MODEL` | the weights snapshot |
   | `QWEN36_MTP_BATCH_WEIGHTS` | the weights snapshot (the MTP head is in it) |
   | `HOME`, `TT_CACHE_PATH` | `/tensor-cache/<weights revision>-p300` |
   | `TT_METAL_CACHE` | `/cache/base-<base image id>` |
   | `QWEN36_PD_EXPORT_TARGET_ALLOW` | from `--pd-decode`; not set without it |
   | `QWEN36_KV_HOST_TIER_GIB` | from the RAM check (also `host_gib` in `--kv-transfer-config`) |
   | `QWEN36_PREFIX_MAX_SNAPSHOTS` | `auto` (the production arm's value) |

3. It runs `python3 -m vllm.entrypoints.openai.api_server --model <snapshot> --served-model-name qwen3.8-27b-tt
   <weights repo>`, then the production args of `configs/tt-serving.args.json`, then `--host 0.0.0.0 --port N`.
   A vLLM arg from the launch that is not the production value comes after the production args, so it wins. The
   log line `TT_BUNDLE_ARGS` says if there is one.

Log lines to look for at boot: `TT_BUNDLE_HOST_KV`, `TT_BUNDLE_PD_DECODE`, `TT_BUNDLE_ARGS production`,
`TT_BUNDLE engaged`, then the engine's own banners.

### Bundle options

Give them after `--` (tt-cli and tt-model pass them through). The entrypoint removes them before vLLM starts.

| Option | Effect |
| --- | --- |
| `--pd-decode=HOST[:PORT]` | Allow P/D export to this decode broker. The port is 18731 if you do not give it. Repeat the option or use a comma list for more hosts. Spell the host as the router's `--handoff-target` does: the exporter compares the strings. No wildcards. |
| `--host-kv-gib=auto\|N` | Host KV tier size. `auto` (default): 52 GiB if the container can use 76 GiB, else (free GiB - 24), and a refusal (exit 98) below 8 GiB. `N`: 1 to 52. |

### Commands

```bash
# TT-only server on port 8000
tt serve donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --port 8000

# Prefill side of the P/D split (DECODE_HOST as in the router's --handoff-target)
tt serve donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --port 8000 -- --pd-decode=DECODE_HOST:18731

# Without tt-cli
tt-model serve --port 8000 donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --pd-decode=DECODE_HOST:18731

# See the exact docker command first
tt-model serve --print --port 8000 donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2 --pd-decode=DECODE_HOST:18731
```

Give `--port 8000`: tt-model does not use the manifest port. Without `--port` it serves on 20000 or the next free
port, and the router (`--tt-url http://TT_HOST:8000`) does not find it.

## What `tt serve` cannot do, and what to do instead

| Production setting | Under `tt serve` | Effect, workaround |
| --- | --- | --- |
| `--network host` | bridged network, `--publish N:N` | The router reaches TT on the published port. The export to the decode broker is an outgoing TCP connection and works through NAT; the broker sees the TT host's address. Give `--port 8000`. |
| `--memory 76g` | no limit | The entrypoint checks free RAM and makes the host KV tier smaller if it must (see above). Nothing stops the container from using more than 76 GiB. |
| runs as root | runs as your uid and primary gid, no other groups (`--user uid:gid`) | `/dev/tenstorrent/*` must be readable and writable by that uid or gid. The tt-kmd udev rule sets mode 0666, which works. The `tt-host` NixOS module of this repository sets mode 0660 with group `tenstorrent`: then the user's primary group must be that group, or the user gets "No chips detected". The adapter layer makes the `/opt/tt-metal-src` directories writable; caches and logs go to the tt-model mounts. |
| `--cap-add CAP_SYS_NICE`, `--shm-size 2g` | not set; `--ipc host` | `/dev/shm` is the host's (more than 2g). Without `CAP_SYS_NICE` the engine cannot raise thread priority; the speed effect is not measured. |
| `-e QWEN36_PD_EXPORT_TARGET_ALLOW=...` | no `-e` at serve time | `--pd-decode=HOST:PORT` after `--`. |
| `-v` model and cache dirs | tt-model's own mounts | The entrypoint keys the caches as production does. The first boot builds the tensor cache under `~/.cache/tt-model/`. |

With plain `docker run` you can set all of these yourself; give the same `vllm serve <repo> ... --port N` argv.
`TT_BUNDLE_DRY_RUN=1` prints the composed command and env instead of starting the server.
