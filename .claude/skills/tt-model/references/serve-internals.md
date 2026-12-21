# What `tt-model serve` does for a container package

Source: pinned tt-model `container_cli.serve_container`, `container.compose_run`,
`launchers.VllmPluginLauncher`. Check every point on a real host with
`tt-model serve --print --port <n> <target>`.

## Order of steps

1. Resolve the target: a local `tt_kernel_manifest.json` path, a pulled `ns/name`, or
   (not pulled) fetch the Hub manifest.
2. Not pulled: check that the profile exists and that enough chips are free, then pull
   the image (and the weights, unless `--no-weights`).
3. `--refresh`: re-pull if the Hub has a newer revision. A failure warns and serves the
   installed revision.
4. Host preflight (not under `--print`): Docker 25 or newer, `/dev/tenstorrent`, 1 GiB
   hugepages mounted at exactly `/dev/hugepages-1G` (type `hugetlbfs`).
5. Resolve and merge the profile. Pick the port (see below).
6. Refuse if the container `tt-model-<name>-<profile>[.<instance>]` already runs.
7. Repair a missing image: load from `<dir>/image/` for a local build, or re-pull the
   recorded revision.
8. Create the bind-mount source dirs as the host user (else docker creates them as root).
9. Weights prefetch into the host HF cache (see below).
10. Pick free chips again, `docker run --detach`, then watch the log until the ready line.

## The docker run argv

```text
docker run --detach --name tt-model-<name>-<profile>
  --user <uid>:<gid>            # 0:0 when the docker daemon is rootless
  --label org.tenstorrent.tt-model=<name> --label org.tenstorrent.tt-model.profile=<profile>
  --label tt.model.kind=... tt.model.openai_compatible=... tt.model.tool_calling=...
          tt.model.reasoning=... tt.model.port=<port> tt.model.manifest_schema=5.1
  --label org.tenstorrent.tt-model.devices=0,1
  --device /dev/tenstorrent/0:/dev/tenstorrent/0 --device /dev/tenstorrent/1:/dev/tenstorrent/1
  --ipc host
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G
  --volume <HF_HOME>:/hf                                   --env HF_HOME=/hf
  --volume ~/.cache/tt-model/<name>/cache:/cache           --env TT_METAL_CACHE=/cache
  --volume ~/.cache/tt-model/<name>/weights:/weight-cache  --env TT_DIT_CACHE_DIR=/weight-cache
  --volume ~/.cache/tt-model/<name>/tensors:/tensor-cache  --env TT_CACHE_PATH=/tensor-cache
  --publish <port>:<port>
  [--volume <HF_HUB_CACHE>:/hf-hub --env HF_HUB_CACHE=/hf-hub]   # only if HF_HUB_CACHE is outside HF_HOME
  [--env HF_TOKEN]                                                # name only, if set on the host
  --env <profile env, sorted>
  <image tag> <launcher argv> <extra args>
```

vLLM kinds: the launcher argv is
`vllm serve <weights repo> --revision <sha> [--max-model-len N] --max-num-seqs N --block-size N [--additional-config <json>] [--enable-auto-tool-choice --tool-call-parser X] [--reasoning_parser Y] <serve.args> --port <port>`.
The env always holds `MESH_DEVICE=<mesh_device>` and `HF_MODEL=<weights repo>`, plus
`TT_AUXILIARY_WEIGHTS=repo@rev,...` when `auxiliary_weights` exist, then `serve.env`.

Facts to keep in mind when you build an image:

- The container runs as the **host** uid and only the primary gid. No other groups. The
  device nodes must be open to that uid or gid. The image must work for a uid with no
  passwd entry, and every path it writes must be writable or on a mount.
- No `--network host`, no `--memory`, no `--shm-size`, no `--cap-add`. `/dev/shm` is the
  host's through `--ipc host`.
- tt-model does **not** set `HF_HUB_OFFLINE`. Set it in the image or in `serve.env` if the
  server must not reach the Hub.
- One chip only: tt-model adds `TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
  unless the profile env sets it. An image with tt-metal elsewhere must set it in `serve.env`.
- `--print` without docker shows `--device /dev/tenstorrent` (the whole directory). A real
  serve always lists single chips.
- The image needs `tt-smi` on PATH for the reset that `stop` runs after a SIGKILL.

## Port

- `--port N`: exact. A busy port fails at `docker run`.
- No `--port`: start at 20000 and walk up to the first free port. `--print` always shows 20000.
- `serve.port` in the manifest is not used for the host port.

## Chips

- Count = chips of the merged `hardware` label. Single-chip boards: p100, p150, n150, e150.
  Two-chip boards: p300, n300. `pNNNxK` = K boards.
- `--device-id 0,1` pins chips. The count must equal the profile's count.
- Without it, tt-model picks free chips. It counts chips held by any container on the host
  that shares the host IPC namespace, not only its own. Not enough free chips is an
  immediate error.

## Weights prefetch

- `serve` always runs `snapshot_download(repo, revision, allow_patterns, ignore_patterns)`
  into the host HF cache before `docker run`. It resumes a partial download.
- It stops if the pinned revision does not fit on the cache filesystem (skipped when
  allow or ignore patterns are set).
- A failed download (gated repo, no network) only warns, unless a serve env variable
  pins a path inside the snapshot. Then serve refuses and prints the `hf download`
  command.
- It writes `refs/main` → `<sha>` if the cache has no `refs/main`, so an offline loader
  that asks for the repo id finds the snapshot.
- Auxiliary weights' allow and ignore patterns are not used by the prefetch: the whole
  auxiliary repo is fetched.
- `--no-weights` and `--local-only` skip the download and print an advisory.

## Files tt-model writes

| Path | Content |
|---|---|
| `~/.cache/tt-model/pulled/<ns>__<name>/tt_kernel_manifest.json` | the pulled manifest (always under `~/.cache`, even with `XDG_CACHE_HOME`) |
| `$XDG_CACHE_HOME/tt-model/installed.json` (default `~/.cache/...`) | install index: revision, image tag, digest, loaded image id, profiles |
| `~/.cache/tt-model/<name>/{cache,weights,tensors}` | JIT kernels, tt_dit weights, tt_transformers tensors; kept across `stop`; removed by `rm` |
| `~/.cache/tt-model/build/<name>.log` | `package --container` build log |
| `$HF_HOME/hub` (default `~/.cache/huggingface/hub`) | weights and the bundle snapshot |

For a first-start test from a clean state:
`HF_HOME=$HOME/.cache/huggingface HOME=$(mktemp -d) tt-model serve ns/name`.

## Environment variables

| Variable | Effect |
|---|---|
| `HF_HOME`, `HF_HUB_CACHE`, `HF_TOKEN` | HF cache root, hub cache, token (passed by name) |
| `TT_MODEL_READY_TIMEOUT` | seconds `serve` watches for ready (default 14400) |
| `TT_MODEL_BASE_URL`, `TT_MODEL_API_KEY` | defaults for `check` |
| `TT_MODEL_PROGRESS=ndjson`, `TT_MODEL_NO_PIN=1` | set by tt for machine-readable progress |
| `TT_KERNEL_*` | legacy spelling of every `TT_MODEL_*` variable |
| `NO_COLOR` | plain output |
| `TT_TOOL_BIN_TT_MODEL` | (tt) path of the tt-model binary to use |

## Stop and reset

`stop` sends SIGTERM with a 120 s grace period. On a SIGKILL (exit 137) it runs
`docker run --rm --device <chips> --mount <hugepages> --entrypoint tt-smi <image> -r all`
(180 s limit). It reports `ran`, `failed` or `skipped`. A force-killed teardown can need a
host reboot (`could only pin N of M pages` in dmesg).
