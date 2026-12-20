#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Container entrypoint of the tt-cli bundle: maps the `tt serve` launch onto the production TT prefill command.

tt-model (`tt serve <bundle>`) starts the container as

    docker run --user <uid>:<gid> --ipc host -e HF_HOME=/hf -e TT_METAL_CACHE=/cache -e TT_CACHE_PATH=/tensor-cache
        -e MESH_DEVICE=P300 -e HF_MODEL=<weights repo> ... <image>
        vllm serve <weights repo> --revision <sha> --max-model-len ... --max-num-seqs ... --block-size ...
        --additional-config <json> <parsers> <manifest args> --port N <extra args>

Production runs `python3 -m vllm.entrypoints.openai.api_server --model <checkpoint dir> ...` with the env of
configs/tt-serving.env. This script closes that gap and does nothing else:

1. It finds the weights snapshot in the HF cache that tt-model filled on the host (offline), and checks that the
   files the engine reads are there, including the MTP head (mtp.* tensors, QWEN36_MTP_BATCH_WEIGHTS).
2. It applies the production env (/opt/tt-bundle/serving.json, written from configs/tt-serving.env) and fills its
   per-site values: weights paths, tensor and kernel cache dirs (keyed on the weights revision and the base image),
   the P/D export allowlist, the host KV tier size.
3. It takes the bundle options out of the argv (vLLM does not know them):
     --pd-decode=HOST[:PORT]   QWEN36_PD_EXPORT_TARGET_ALLOW (port 18731 when not given); repeatable, or a comma
                               list. Without it no request can export (the exporter still runs its boot self-test).
     --host-kv-gib=auto|N      host KV tier size. auto: the production 52 GiB when this container can use 76 GiB,
                               else what fits; refuses (exit 98) below the bundle's minimum.
4. It runs the production vLLM args (serving.json) with --model <snapshot>, then any vLLM arg from the launch that
   differs from production (printed as TT_BUNDLE_ARGS), then --host 0.0.0.0 --port N. It execs the server as PID 1.

An argv that is not `vllm serve ...` is exec'd unchanged (for example `bash`). TT_BUNDLE_DRY_RUN=1 prints the
composed argv and env as JSON instead of exec'ing. Exit codes: 97 bad launch or missing weights, 98 not enough RAM.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

BUNDLE_DIR = os.environ.get("TT_BUNDLE_DIR", "/opt/tt-bundle")
API_SERVER = ["python3", "-m", "vllm.entrypoints.openai.api_server"]
GIB = 1 << 30

# Options of this entrypoint. tt-model passes everything after the target through to the container argv.
OPT_PD = "--pd-decode"
OPT_KV = "--host-kv-gib"
BUNDLE_OPTS = (OPT_PD, OPT_KV)
# Set by the bundle; a launch must not change them.
REFUSED = ("--model", "--served-model-name", "--tokenizer")
# Flags the launch carries that the entrypoint replaces with its own values.
DROPPED = ("--revision", "--tokenizer-revision", "--host", "--port")


class BundleError(RuntimeError):
    exit_code = 97


class MemoryRefused(BundleError):
    exit_code = 98


def load_serving(bundle_dir: str = BUNDLE_DIR) -> dict:
    with open(os.path.join(bundle_dir, "serving.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------- argv parsing

def norm_flag(flag: str) -> str:
    """vLLM accepts --max_model_len and --max-model-len as one flag."""
    return "--" + flag.lstrip("-").replace("_", "-")


def split_items(tokens: list[str]) -> list[tuple[str, list[str]]]:
    """[--flag, v, --other, --x=y] -> [(--flag, [v]), (--other, []), (--x, [y])]. A token that does not start
    with '--' belongs to the flag before it."""
    items: list[tuple[str, list[str]]] = []
    for t in tokens:
        if t.startswith("--") and len(t) > 2:
            if "=" in t:
                k, v = t.split("=", 1)
                items.append((k, [v]))
            else:
                items.append((t, []))
        elif items:
            items[-1][1].append(t)
        else:
            raise BundleError(f"argument {t!r} has no flag before it")
    return items


def flatten(items: list[tuple[str, list[str]]]) -> list[str]:
    out: list[str] = []
    for k, v in items:
        out.append(k)
        out.extend(v)
    return out


def _value_key(values: list[str]):
    """Compare JSON values by content, not by spacing or key order."""
    out = []
    for v in values:
        try:
            out.append(json.dumps(json.loads(v), sort_keys=True))
        except (ValueError, TypeError):
            out.append(v)
    return tuple(out)


def parse_launch(argv: list[str]) -> dict:
    """tt-model's `vllm serve <repo> ...` -> its parts. Raises BundleError on a launch the bundle cannot serve."""
    if argv[:2] != ["vllm", "serve"] or len(argv) < 3 or argv[2].startswith("-"):
        raise BundleError("expected `vllm serve <weights repo> ...`")
    out = {"repo": argv[2], "revision": None, "port": None, "pd": [], "host_kv": None, "vllm": []}
    for k, v in split_items(argv[3:]):
        n = norm_flag(k)
        if n in BUNDLE_OPTS:
            if len(v) != 1:
                raise BundleError(f"{n} takes one value, got {v}")
            if n == OPT_PD:
                out["pd"].append(v[0])
            else:
                out["host_kv"] = v[0]
        elif n in REFUSED:
            raise BundleError(f"{n} is set by the bundle; do not pass it")
        elif n in DROPPED:
            if n == "--revision" and v:
                out["revision"] = v[0]
            elif n == "--port" and v:
                out["port"] = v[0]
        else:
            out["vllm"].append((k, v))
    if out["port"] is None:
        raise BundleError("no --port in the launch argv")
    return out


def pd_allowlist(values: list[str], default_port: int) -> str:
    """--pd-decode values -> QWEN36_PD_EXPORT_TARGET_ALLOW ("host:port,host:port")."""
    targets: list[str] = []
    for value in values:
        for t in value.split(","):
            t = t.strip()
            if not t:
                continue
            if t.startswith("["):  # [v6addr] or [v6addr]:port
                host, sep, rest = t.partition("]")
                if not sep:
                    raise BundleError(f"{OPT_PD}: bad address {t!r}")
                host, port = host + "]", rest[1:] if rest.startswith(":") else ""
                if rest and not rest.startswith(":"):
                    raise BundleError(f"{OPT_PD}: bad address {t!r}")
            elif t.count(":") > 1:
                raise BundleError(f"{OPT_PD}: write an IPv6 address in brackets, e.g. [fd00::2]:18731 (got {t!r})")
            else:
                host, _, port = t.partition(":")
            port = port or str(default_port)
            if not host or not port.isdigit() or not 0 < int(port) < 65536:
                raise BundleError(f"{OPT_PD}: {t!r} is not HOST[:PORT]")
            if "*" in host:
                raise BundleError(f"{OPT_PD}: wildcards are not allowed ({t!r}); name the decode host")
            targets.append(f"{host}:{int(port)}")
    return ",".join(dict.fromkeys(targets))


# ---------------------------------------------------------------- memory

def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def memory_budget(root: str = "/") -> dict:
    """Bytes this container can still use: min(MemAvailable, cgroup limit - cgroup usage). In a container
    /proc/meminfo shows the host; the cgroup files show a `docker run --memory` limit."""
    avail = None
    for line in (_read(os.path.join(root, "proc/meminfo")) or "").splitlines():
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1]) * 1024
    limit = usage = None
    v2 = _read(os.path.join(root, "sys/fs/cgroup/memory.max"))
    if v2 is not None:
        if v2 != "max":
            limit = int(v2)
            usage = int(_read(os.path.join(root, "sys/fs/cgroup/memory.current")) or 0)
    else:
        v1 = _read(os.path.join(root, "sys/fs/cgroup/memory/memory.limit_in_bytes"))
        if v1 is not None and int(v1) < (1 << 60):
            limit = int(v1)
            usage = int(_read(os.path.join(root, "sys/fs/cgroup/memory/memory.usage_in_bytes")) or 0)
    cands = [x for x in (avail, (limit - usage) if limit is not None else None) if x is not None]
    return {"mem_available": avail, "cgroup_limit": limit, "budget": min(cands) if cands else None}


def host_kv_gib(request: str | None, mem: dict, cfg: dict) -> tuple[int, str]:
    """(tier GiB, banner). See the module docstring for the policy."""
    m = cfg["memory"]
    prod, prod_tier, floor_tier = m["production_memory_gib"], m["production_host_kv_gib"], m["min_host_kv_gib"]
    rest = prod - prod_tier  # what production gives the engine, prefix snapshots and staging besides the tier
    b = mem["budget"]
    g = lambda x: "none" if x is None else f"{x / GIB:.1f}"  # noqa: E731
    req = (request or "auto").strip().lower()
    if req == "auto":
        if b is None or b >= prod * GIB:
            tier = prod_tier
        else:
            tier = min(prod_tier, math.floor(b / GIB) - rest)
            if tier < floor_tier:
                raise MemoryRefused(
                    f"TT_BUNDLE_HOST_KV refused: this container can use {g(b)} GiB (MemAvailable "
                    f"{g(mem['mem_available'])}, cgroup limit {g(mem['cgroup_limit'])}). Production needs {prod} GiB "
                    f"({prod_tier} GiB host KV tier + {rest} GiB); the smallest tier this bundle runs is {floor_tier} "
                    f"GiB, so it needs {rest + floor_tier} GiB. Free RAM, or pin a tier with {OPT_KV}=N.")
    else:
        if not req.isdigit() or not 1 <= int(req) <= prod_tier:
            raise BundleError(f"{OPT_KV}: use auto or a whole number of GiB from 1 to {prod_tier}, got {request!r}")
        tier = int(req)
    note = "production" if tier == prod_tier else f"BELOW_PRODUCTION production={prod_tier}"
    banner = (f"TT_BUNDLE_HOST_KV gib={tier} requested={req} {note} budget_gib={g(b)} "
              f"mem_available_gib={g(mem['mem_available'])} cgroup_limit_gib={g(mem['cgroup_limit'])} "
              f"production_container_gib={prod}")
    return tier, banner


# ---------------------------------------------------------------- weights

def hub_cache(env: dict) -> str:
    return env.get("HF_HUB_CACHE") or os.path.join(env.get("HF_HOME") or "/hf", "hub")


def snapshot_dir(repo: str, revision: str | None, env: dict) -> str:
    base = os.path.join(hub_cache(env), "models--" + repo.replace("/", "--"))
    rev = revision
    if not rev:
        rev = _read(os.path.join(base, "refs", "main"))
        if not rev:
            raise BundleError(f"weights {repo}: no revision given and no refs/main under {base}")
    return os.path.join(base, "snapshots", rev)


def _missing_hint(repo: str, revision: str) -> str:
    return (f"Accept the terms of https://huggingface.co/{repo} with your Hugging Face account, log in on the host "
            f"(`hf auth login`), and serve again: tt-model downloads the weights before it starts the container. "
            f"Or fetch them by hand: `hf download {repo} --revision {revision}`.")


def check_weights(snap: str, repo: str, revision: str) -> None:
    """The engine reads config.json and the shards named in model.safetensors.index.json. The MTP head
    (QWEN36_MTP_BATCH_WEIGHTS = this snapshot) reads the mtp.* keys of the same index."""
    index = os.path.join(snap, "model.safetensors.index.json")
    missing = [n for n in ("config.json", "model.safetensors.index.json") if not os.path.isfile(os.path.join(snap, n))]
    if not missing:
        with open(index) as f:
            wmap = json.load(f).get("weight_map") or {}
        if not any(k.startswith("mtp.") for k in wmap):
            raise BundleError(f"weights {repo}@{revision}: the index names no mtp.* tensor (the MTP head)")
        missing = [n for n in sorted(set(wmap.values())) if not os.path.isfile(os.path.join(snap, n))]
    if missing:
        raise BundleError(f"weights {repo}@{revision}: {len(missing)} file(s) missing in {snap}: "
                          f"{', '.join(missing[:4])}. " + _missing_hint(repo, revision))


# ---------------------------------------------------------------- composition

def set_host_gib(args: list[str], gib: int) -> list[str]:
    """host_gib of the TTHostTierConnector in --kv-transfer-config."""
    items = split_items(args)
    for i, (k, v) in enumerate(items):
        if norm_flag(k) == "--kv-transfer-config" and v:
            cfg = json.loads(v[0])
            extra = cfg.get("kv_connector_extra_config") or {}
            if "host_gib" in extra:
                extra["host_gib"] = gib
                items[i] = (k, [json.dumps(cfg, separators=(",", ":"))])
    return flatten(items)


def translate(argv: list[str], environ: dict, cfg: dict, proc_root: str = "/") -> tuple[list[str], dict, list[str]]:
    """The launch argv + container env -> (server argv, env, banners)."""
    launch = parse_launch(argv)
    banners: list[str] = []
    w = cfg["weights"]
    if launch["repo"] != w["repo"]:
        raise BundleError(f"this bundle serves {w['repo']}, the launch names {launch['repo']}")
    rev = launch["revision"] or w["revision"]
    snap = snapshot_dir(w["repo"], rev, environ)
    check_weights(snap, w["repo"], rev)

    mem = memory_budget(proc_root)
    tier, banner = host_kv_gib(launch["host_kv"], mem, cfg)
    banners.append(banner)

    allow = pd_allowlist(launch["pd"], cfg["pd"]["default_decode_port"])
    banners.append(f"TT_BUNDLE_PD_DECODE allow={allow or 'none'}"
                   + ("" if allow else " (no request can export; pass --pd-decode=HOST:PORT for P/D)"))

    tensor = os.path.join(environ.get("TT_CACHE_PATH") or "/tensor-cache", f"{rev[:12]}-{cfg['mesh_key']}")
    metal = os.path.join(environ.get("TT_METAL_CACHE") or "/cache", cfg["metal_cache_key"])
    values = {"@WEIGHTS_DIR@": snap, "@TENSOR_CACHE@": tensor, "@METAL_CACHE@": metal,
              "@PD_DECODE_ALLOW@": allow, "@HOST_KV_GIB@": str(tier)}
    env = dict(environ)
    for k, v in cfg["env"].items():
        for tok, val in values.items():
            v = v.replace(tok, val)
        if re.search(r"@[A-Z_]+@", v):
            raise BundleError(f"serving.json: {k}={v} has an unknown placeholder")
        env[k] = v
    if not allow:
        env.pop("QWEN36_PD_EXPORT_TARGET_ALLOW", None)
    # tt-model runs the container as the host uid, which has no passwd entry in the image.
    env.setdefault("USER", "tt")
    env.setdefault("LOGNAME", "tt")
    # tt-metal writes its logs under TT_METAL_HOME by default; keep them in the writable kernel cache mount.
    env.setdefault("TT_METAL_LOGS_PATH", os.path.join(metal, "logs"))

    # vLLM args: production, then what the launch changes.
    prod_items = split_items(set_host_gib(list(cfg["args"]), tier))
    prod_keys = {(norm_flag(k), _value_key(v)) for k, v in prod_items}
    overrides = [(k, v) for k, v in launch["vllm"] if (norm_flag(k), _value_key(v)) not in prod_keys]
    banners.append("TT_BUNDLE_ARGS production" if not overrides
                   else f"TT_BUNDLE_ARGS overrides={json.dumps(flatten(overrides))}")
    served = [cfg["served_model_name"], w["repo"]]
    new = (API_SERVER + ["--model", snap, "--served-model-name", *served] + flatten(prod_items)
           + flatten(overrides) + ["--host", "0.0.0.0", "--port", launch["port"]])
    env["TT_BUNDLE_TENSOR_CACHE"] = tensor
    return new, env, banners


def main(argv: list[str]) -> int:
    if not argv or argv[:1] in (["--help"], ["-h"]):
        print(__doc__)
        return 0
    if argv[:2] != ["vllm", "serve"]:
        os.execvp(argv[0], argv)
    try:
        cfg = load_serving()
        new, env, banners = translate(argv, dict(os.environ), cfg, os.environ.get("TT_BUNDLE_PROC_ROOT", "/"))
    except BundleError as e:
        print(str(e), file=sys.stderr, flush=True)
        return e.exit_code
    except (OSError, ValueError, KeyError) as e:
        print(f"TT_BUNDLE refused: {e!r}", file=sys.stderr, flush=True)
        return 97
    for b in banners:
        print(b, flush=True)
    print(f"TT_BUNDLE engaged: {cfg['name']} arm {cfg['arm']} base {cfg['metal_cache_key']} "
          f"weights {env['HF_MODEL']} tensor cache {env['TT_BUNDLE_TENSOR_CACHE']}", flush=True)
    if env.get("TT_BUNDLE_DRY_RUN") == "1":
        keys = sorted(k for k in env if k.startswith(("QWEN", "TT_", "HF_", "VLLM", "MESH")) or k in ("HOME", "USER"))
        print(json.dumps({"argv": new, "env": {k: env[k] for k in keys}}, indent=1))
        return 0
    for d in (env["TT_CACHE_PATH"], env["TT_METAL_CACHE"], env["TT_METAL_LOGS_PATH"]):
        os.makedirs(d, exist_ok=True)
    os.execvpe(new[0], new, env)
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
