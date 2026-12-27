#!/usr/bin/env python3
"""Launch one Muse P/D decode-host service with the release profile."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys


HERE = Path(__file__).resolve().parent
PROFILE = json.loads((HERE / "profile.json").read_text())
RUNTIME = HERE / "runtime"


def private_shm(path):
    if path.parent != Path("/dev/shm") or path.name in {"", ".", ".."}:
        raise ValueError("--shm-dir must be a dedicated directory under /dev/shm")
    path.mkdir(mode=0o700, exist_ok=True)
    spec = path.lstat()
    if not stat.S_ISDIR(spec.st_mode) or spec.st_uid != os.getuid() or spec.st_mode & 0o077:
        raise ValueError("--shm-dir must be a private directory owned by the serving user")


def prepare(role, args):
    profile = PROFILE
    weights = args.models
    state = args.state
    model = profile["model"]
    vision = weights / profile["vision_dir"]
    target = weights / profile["target_dir"]
    drafter = weights / profile["draft_dir"]
    python = os.environ.get("MUSE_PYTHON", sys.executable)
    rtxopt = os.environ.get("MUSE_RTXOPT")
    env = {
        "HF_HUB_OFFLINE": "1",
        "VLLM_SERVER_DEV_MODE": "0",
        "FORWARDED_ALLOW_IPS": "",
        "PYTHONUNBUFFERED": "1",
        "LD_LIBRARY_PATH": os.environ.get("MUSE_LIBRARY_PATH", ""),
    }
    if role == "decode":
        if not rtxopt and not args.print:
            raise ValueError("use the Nix-built muse-decode launcher")
        env.update(profile["decode_env"])
        env.update(
            PYTHONPATH=f"{RUNTIME}:{rtxopt or '<rtxopt>'}",
            MUSE_PD_SHM_DIR=str(args.shm_dir),
            RTXOPT_AR_Q8_SO=str(Path(rtxopt or "<rtxopt>") / "fi_ipc_rtx/prebuilt/pcie_ipc_comm_rtx_bw80_v3.so"),
            TORCHINDUCTOR_CACHE_DIR=str(state / "inductor"),
            TRITON_CACHE_DIR=str(state / "triton"),
            VLLM_CACHE_ROOT=str(state / "vllm"),
            FLASHINFER_WORKSPACE_BASE=str(state / "flashinfer"),
            VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=str(state / "autotune"),
            CUDA_HOME=str(state / "cuda"),
            TRITON_LIBCUDA_PATH=str(state / "driver"),
            CC=os.environ.get("MUSE_CC", "gcc"),
            CXX=os.environ.get("MUSE_CXX", "g++"),
            NVCC_APPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
        )
        env["LD_LIBRARY_PATH"] = f"{state / 'driver'}:{env['LD_LIBRARY_PATH']}"
        argv = [str(Path(python).with_name("vllm")), "serve", str(target),
                "--served-model-name", model, "--host", "127.0.0.1",
                "--port", str(profile["decode_port"]), *profile["decode_args"],
                "-cc", json.dumps(profile["graph"]),
                "--kv-transfer-config", json.dumps(profile["kv_transfer"]),
                "--speculative-config", json.dumps({**profile["verify"], "model": str(drafter)})]
        required = (target / "config.json", drafter / "config.json")
    else:
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(profile["vision_threads"]))
        if role == "renderer":
            argv = [python, str(RUNTIME / "launch_renderer.py"), "--weights", str(vision),
                    "--port", str(profile["renderer_port"])]
            required = tuple(vision / f for f in ("config.json", "processor_config.json", "tokenizer.json",
                                                   "tokenizer_config.json", "chat_template.jinja"))
        else:
            encoder_revision = hashlib.sha256((RUNTIME / "muse_vision_encoder.py").read_bytes()).hexdigest()
            env.update(MUSE_PD_VISION_CPU_ATTENTION="1", MUSE_PD_SHM_DIR=str(args.shm_dir))
            argv = [python, str(RUNTIME / "muse_pd_router.py"), "--tokenizer", str(target),
                    "--min-pd-tokens", str(profile["tt_min_prompt_tokens"]),
                    "--rtx-url", f"http://127.0.0.1:{profile['decode_port']}",
                    "--host", args.listen, "--port", str(profile["router_port"]),
                    "--tt-host", args.tt_host, "--tt-port", str(profile["tt_port"]),
                    "--vision-render-url", f"http://127.0.0.1:{profile['renderer_port']}",
                    "--vision-tt-port", str(profile["media_forward_port"]),
                    "--vision-weights", str(vision), "--vision-threads", str(profile["vision_threads"]),
                    "--vision-cache-mib", str(profile["vision_cache_mib"]),
                    "--vision-revision", f"{profile['vision_source_revision']}:{encoder_revision}"]
            required = (target / "tokenizer.json", vision / "model-00004-of-00004.safetensors")
    return argv, env, required


def cuda_setup(args, env):
    wheels = Path(os.environ["MUSE_CUDA_WHEELS"])
    libcuda = args.driver_dir / "libcuda.so.1"
    if not libcuda.is_file():
        raise ValueError(f"NVIDIA driver library missing at {libcuda}")
    cuda = args.state / "cuda"
    driver = args.state / "driver"
    for folder in (args.state, driver, cuda, cuda / "lib64", cuda / "lib64" / "stubs"):
        folder.mkdir(parents=True, exist_ok=True)
    links = {
        driver / "libcuda.so.1": libcuda,
        driver / "libcuda.so": libcuda,
        cuda / "bin": wheels / "bin",
        cuda / "include": wheels / "include",
        cuda / "lib64" / "stubs" / "libcuda.so": libcuda,
        cuda / "lib64" / "libcudart.so": wheels / "lib" / "libcudart.so.13",
    }
    if (wheels / "nvvm").is_dir():
        links[cuda / "nvvm"] = wheels / "nvvm"
    libs = (wheels / "lib").glob("*.so*")
    links.update({cuda / "lib64" / lib.name: lib for lib in libs})
    for link, dest in links.items():
        try:
            link.symlink_to(dest)
        except FileExistsError:
            if not link.is_symlink() or link.readlink() != dest:
                raise ValueError(f"use a fresh --state directory for the new runtime: {link}") from None
    env["LD_LIBRARY_PATH"] += f":{args.driver_dir}"
    env["PATH"] = f"{wheels / 'bin'}:{Path(env['CC']).parent}:{os.environ['PATH']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("decode", "renderer", "router"))
    parser.add_argument("--models", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--state", type=lambda s: Path(s).resolve(),
                        default=Path.home() / ".cache/tt-stack-pub/muse")
    parser.add_argument("--shm-dir", type=Path, default=Path("/dev/shm") / f"muse-pd-{os.getuid()}")
    parser.add_argument("--driver-dir", type=lambda s: Path(s).resolve(), default=Path("/run/opengl-driver/lib"))
    parser.add_argument("--listen", default="127.0.0.1", help="router address, for example behind your gateway")
    parser.add_argument("--tt-host", help="Tenstorrent host address on the private P/D link")
    parser.add_argument("--print", action="store_true", help="print the release command without launching it")
    args = parser.parse_args()
    if args.role == "router" and not args.tt_host:
        parser.error("router requires --tt-host")
    try:
        argv, env, required = prepare(args.role, args)
        if args.print:
            print(json.dumps({"argv": argv, "env": env}, indent=2))
            return
        for filename in required:
            if not filename.is_file():
                raise ValueError(f"missing release input: {filename}")
        if args.role != "renderer":
            private_shm(args.shm_dir)
        if args.role == "decode":
            cuda_setup(args, env)
        inherited = {key: value for key, value in os.environ.items()
                     if not key.startswith(("MUSE_PD_", "RTXOPT_", "VLLM_")) and key not in {"PYTHONPATH", "PYTHONHOME"}}
        os.execvpe(argv[0], argv, {**inherited, **env})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
