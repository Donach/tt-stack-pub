# How `tt serve` dispatches (tt 1.3.1)

## Routing

tt loads one model catalog: tt's bundled `model_support.json` plus the models that only
TT-Studio carries. Then:

| MODEL | Flag | Backend |
| --- | --- | --- |
| in the catalog, tt-inference-server has it | none | tt-inference-server |
| in the catalog, only studio has it | none | TT-Studio |
| not in the catalog, form `namespace/name` | none or `--model-manager` | tt-model |
| not in the catalog, other form | any | exit 2 "Unknown model" |
| in the catalog | `--model-manager` | exit 2: catalog models are not bundles |
| not in the catalog | `--inference-server` | exit 7 |
| bundle id | `--studio` | TT-Studio runs the community bundle |

A bundle id must have exactly one `/` and no spaces. A typo in a catalog name therefore
gives "Unknown model", not a Hub 404.

Bundle flags (`--profile`, `--detach`, `--print`, `--refresh`, `--no-update-check`,
`--no-weights`) on a catalog model: exit 2. Extra args after `--` on a catalog model: exit 2.

## Backend 1: tt-inference-server

What tt does, in order:

1. **Device.** If you give no `--device`, tt runs `tt-smi -s` and maps the boards:
   `p150` x1/x4/x8 -> `p150`/`p150x4`/`p150x8`, `p300` x1/x2 -> `p300`/`p300x2`,
   `n150` x1/x4 -> `n150`/`n150x4`, `n300` x1/x4 -> `n300`/`t3k`, `p100`, `e150`,
   32 Galaxy ASICs -> `galaxy`/`blackhole_galaxy`. Boards are counted by unique
   `board_id`, so a dual-chip card counts once. Mixed boards map to nothing. Then a
   model with a single-chip spec runs on one chip of a multi-chip board
   (for example `p300x2` -> `p150` if the spec allows it).
   Always give `--device` when you know the board. run.py's own detection fails on a
   fresh checkout (tt comments on this in the code).
2. **Checks.** docker or podman must be on `PATH` (exit 4). A Hugging Face token must
   exist: `HF_TOKEN`, the HF token file, or `HF_TOKEN=` in the checkout's `.env`
   (exit 9 otherwise). run.py needs it for every container serve, even with cached weights.
3. **Install.** On first use tt clones `tenstorrent/tt-inference-server` at `v0.26.0`
   (about 180 MB) into tt's data dir and makes a Python 3.10 venv.
4. **Chips.** tt reads which chips other containers and host processes hold
   (docker labels `org.tenstorrent.tt-model.devices`, `--device /dev/tenstorrent/N`,
   `/proc/<pid>/fd`). A one-chip model goes on the first free chip (`--device-id N`).
   A whole-board model with any chip in use: exit 5 "in use".
5. **Port.** Default 20000. If it is busy, tt takes the next free port. If you gave
   `--port` or `SERVICE_PORT` and it is busy: exit 2.
6. **Launch.** tt runs, from the checkout:

   ```text
   python run.py --model <tt_model_id> --workflow server --docker-server --no-auth
     [--host-volume <root> | --host-hf-cache <HF_HOME>]
     --device <id> [--vllm-override-args '{"enable-auto-tool-choice": true, "tool-call-parser": ...}']
     [--device-id N] --service-port <port>
   ```

   The server runs **without auth**. Do not expose the port to untrusted networks.
   tt adds the tool-call parser from the spec, because the server does not apply it.
7. **Wait.** tt follows the container log and polls the endpoint. It returns when the
   endpoint answers. The default limit is 60 minutes (`TT_SERVE_READY_TIMEOUT`, seconds).
   A cold boot compiles kernels and can take most of that time.

`--workflow benchmarks|evals` hands the terminal to run.py and does not wait.

Weights: tt passes `--host-hf-cache`, so the server uses the same HF cache as
`tt model pull`. Run `tt model pull <model>` first to avoid a download at boot.
If `~/data/tt-cache/volume_id_<impl>-<model>-v<version>` exists, tt passes
`--host-volume` instead, and the HF cache is not used.

## Backend 2: TT-Studio

- tt installs `tt-studio==2.13.1` with uv on first use (Python 3.12).
- tt runs `tt-studio run <model>` and hands it the terminal. Studio uses docker compose.
  podman is not supported.
- Studio picks chips and ports. `--device` and `--port` are ignored with a warning.
- Only `--workflow server`.
- If the deploy fails, tt runs `tt-studio --stop`.
- `tt model stop <model>` runs `tt-studio --stop-model <model>` (it resets that model's
  chips), then `tt-studio --stop`.
- Files: `~/.tt-studio` (`TT_STUDIO_HOME`). Studio refuses to stage into a git clone.

## Backend 3: tt-model (bundles)

- tt resolves `tt-model` (Nix: `TT_TOOL_BIN_TT_MODEL`; native: `uv tool install` from
  git at commit d121c509).
- tt checks the curated community catalog. An unverified bundle needs a TTY answer or
  `--yes`. `--json`/`--quiet`/no TTY without `--yes`: exit 2.
- docker is required (never podman), except for v6 thin bundles, which run from a venv.
- tt runs `tt-model --verbose serve <ns/name> --detach [--local-only] [--port N] [bundle flags] [args after --]`
  and follows the container log itself.
- `--device` is ignored with a warning. tt-model detects the board.
- The default port is 20000 or the next free one. tt-model does not use the port in the
  bundle manifest. Give `--port` when another program expects a fixed port.

Everything about the bundle itself (profiles, the `docker run` line, caches, `--print`)
is in the `tt-model` skill.

## This repo's bundle

```bash
tt serve donach/thinkingcap-qwen3.8-27b-tt --profile p150x2 --port 8000
tt serve donach/thinkingcap-qwen3.8-27b-tt --profile p150x2 --port 8000 -- --pd-decode=DECODE_ADDR:18731
```

Give `--port 8000`. The router expects it. See `docs/deploy.md` (path B) and
`tt-bundle/README.md`. This path is not yet tested on cards.

## Stop and inspect

```bash
tt model ps --json              # name, backend, container, port, devices, health, uptime
tt model logs <name> -f         # follow output
tt model check                  # one request suited to the model
tt model stop <name>            # or: tt model stop $(tt model ps --names)
```
