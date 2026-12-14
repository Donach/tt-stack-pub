# Scripts

Clean launchers and probes for the single published configuration.

| Script | Run on | Purpose |
| --- | --- | --- |
| `start-broker.sh` | decode host | Start the handoff broker (must precede decode) |
| `start-rtx-decode.sh` | decode host | Start vLLM decode with the pinned env/args/connector |
| `start-router.sh` | decode host | Start `pd-router` with `configs/router.args.json` |
| `check-health.sh` | any host with network access | Check TT, RTX, router health/models/stats |
| `smoke-completion.sh` | any host with network access | Send a real greedy completion to `tt`, `rtx` or `router` |

## Environment expected

Export before running:

```bash
export TT_HOST=<tt-host-or-ip>
export DECODE_HOST=<decode-host-or-ip>
export ROUTER_HOST=<router-host-or-ip>       # default 127.0.0.1 for local checks
export RTX_PORT=8765 ROUTER_PORT=8790
export PD_ROOT=/srv/pd                       # decode runtime root containing pd-split/
export MODEL_DIR=/models/qwen3.8-27b-w4a16   # decode checkpoint snapshot
export TOKENIZER_DIR=/models/qwen3.8-27b-w4a16
```

Copy the runtime tree first (see `docs/agent-guide.md` §2): `pd/` sources → `${PD_ROOT}/pd-split/{router,transport,connector,guard}`, `rtx/rtxopt/` → `${PD_ROOT}/pd-split/rtxopt/`, and build generated overlays/native extensions.

## TT prefill start

The TT side runs the pinned `vllm-tt:k2-mr-pk3r` container and arm `ship-cdr8g-vision-pd` with the env/args in `configs/tt-serving.{env,args.json}`. Its production image carries baked source plus a verified store overlay; start it with your container runtime per the image's own launch contract, mounting both `/dev/tenstorrent/*` devices and `--memory 76g`. See `docs/configuration.md` for required banners and health checks before starting decode/router.
