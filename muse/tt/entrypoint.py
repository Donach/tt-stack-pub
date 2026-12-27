#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start the Muse TT runtime from read-only pinned model snapshots."""

import argparse
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def check_snapshot(root, spec):
    for name in spec["required"]:
        if not (root / name).is_file():
            raise ValueError(f"Missing {name} in {spec['repo']}@{spec['revision']}. Prepare the pinned HF cache first.")
    # Validate that the target snapshot includes every model shard referenced by its index.
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(Path(name).name != name or not (root / name).is_file() for name in shards):
            raise ValueError(f"Incomplete or invalid safetensors index for {spec['repo']}@{spec['revision']}")
    elif "config.json" in spec["required"] and not (root / "model.safetensors").is_file():
        raise ValueError(f"Missing model.safetensors in {spec['repo']}@{spec['revision']}")
    return root


def find_weights(release, environ, prepared_root):
    pins = release["weights"]
    if prepared_root is not None:
        roots = {role: prepared_root / pins[role]["repo"].split("/", 1)[1] for role in ("target", "assistant")}
        roots["indexer"] = prepared_root
    else:
        hub = Path(environ.get("HF_HUB_CACHE") or Path(environ.get("HF_HOME", "/hf")) / "hub")
        roots = {
            role: hub / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]
            for role, spec in pins.items()
        }
    return tuple(check_snapshot(roots[role], pins[role]) for role in ("target", "assistant", "indexer"))


def port(value):
    number = int(value)
    if not 0 <= number <= 65535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return number


def launch(argv, environ, release):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=port, default=8001)
    parser.add_argument("--pd-tcp-port", type=port, default=0,
                        help="text KV listener, automatically bound to --host")
    parser.add_argument("--pd-media-tcp-port", type=port, default=0,
                        help="trusted media KV listener, always bound to IPv4 loopback")
    parser.add_argument("--prepared-weights", type=Path, help="directory verified by the Muse weight preparation command")
    parser.add_argument("--cli-http-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    ports = [n for n in (args.port, args.pd_tcp_port, args.pd_media_tcp_port) if n]
    if not args.port or len(ports) != len(set(ports)):
        parser.error("HTTP must be enabled and the listening ports must be different")
    if args.cli_http_only and (args.pd_tcp_port or args.pd_media_tcp_port or args.prepared_weights):
        parser.error("tt serve uses the Hub cache and publishes HTTP only; use the host-network deployment for P/D")
    if args.pd_media_tcp_port and not args.pd_tcp_port:
        parser.error("enable the text KV listener when enabling the media listener")

    target, assistant, indexer = find_weights(release, environ, args.prepared_weights)
    cache = Path(environ.get("TT_CACHE_PATH", "/cache/tensors"))
    cache.mkdir(parents=True, exist_ok=True)
    env = {**environ,
           "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": f"{HERE / 'src'}:{environ.get('TT_METAL_HOME', '/opt/tt-metal-src')}",
           "MUSE_TP2_DFLASH_CTX": "1",
           "MUSE_TP2_ASSISTANT_PATH": str(assistant),
           "MUSE_TP2_LIGHTNING_INDEXER_DEVICE": "1",
           "MUSE_TP2_LIGHTNING_INDEXER_PATH": str(indexer / "lightning_indexer_bf16.safetensors"),
           "MUSE_TP2_SWA_EXACT_MODE": "chunked_sdpa",
           "MUSE_TP2_TENSOR_CACHE_DIR": str(cache)}
    cmd = [sys.executable, "-u", "-m", "muse_tp2.server", "--model-path", str(target),
           "--max-seq-len", str(release["context"]), "--host", args.host, "--port", str(args.port),
           "--pd-tcp-port", str(args.pd_tcp_port), "--pd-media-tcp-port", str(args.pd_media_tcp_port)]
    return cmd, env


def main():
    release = json.loads((HERE / "release.json").read_text())
    try:
        cmd, env = launch(sys.argv[1:], os.environ, release)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"MUSE_TT_STARTUP: {exc}")
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
