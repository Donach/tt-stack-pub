# Deploy the P/D split from zero

This guide installs the published configuration on two machines:

- the **TT host**: the prefill server on 2× Tenstorrent Blackhole P150a cards;
- the **decode host**: the decode server on 4× NVIDIA RTX 3080 10 GB cards, plus the handoff broker and the router.

P/D split means prefill/decode split. The TT host reads each prompt (prefill). It then sends the model state to the decode host, which writes the answer (decode). The router is the one OpenAI-compatible endpoint that clients use. [`architecture.md`](architecture.md) explains the request path.

The guide is for a reader who has the hardware and Linux experience, but no knowledge of this project. Every value comes from the production configuration measured on 2026-12-13. The only values that change are host addresses, disks and paths.

## Choose a path

| Path | TT host | Decode host | Use it when |
| --- | --- | --- | --- |
| **A. NixOS (reference)** | NixOS module `tt-prefill` | NixOS modules `pd-decode`, `pd-link`, `gpu-p2p` | You can install NixOS. This is the path production uses: all of it is declared in [`flake.nix`](../flake.nix). |
| **B. Tenstorrent CLI on the TT host** | `tt serve` with the bundle | Path A or C | Your TT host runs another Linux and has the Tenstorrent software installed. |
| **C. Scripts** | `docker run` by hand | scripts in [`scripts/`](../scripts/) | You cannot use NixOS on a host. You do by hand what the modules do. |

You can mix paths: for example, B on the TT host and A on the decode host.

## 1. Get the hardware ready

### TT host

| Item | Value | Reason |
| --- | --- | --- |
| Cards | 2× Tenstorrent Blackhole P150a, 32 GB each | The model runs at tensor-parallel 2 (TP=2) across the two cards. |
| Card link | One QSFP-DD cable between the two cards | The two cards form one `P300` 1×2 mesh. 2 Ethernet links must train. |
| Card firmware | Bundle 19.17.2 | Production runs this version. Install it with the vendor tool `tt-flash` before you install the host. This repo does not package `tt-flash`. |
| BIOS | "Above 4G Decoding" on | The cards need large 64-bit PCIe address windows (BARs). |
| RAM | 94 GiB or more | The container limit is 76 GiB: a 52 GiB host KV tier, the prefix snapshots and the engine. The kernel also reserves 4 GiB of hugepages. |
| Disk | About 60 GB free, plus about 10 GB for the image | The checkpoint is 20.6 GB. The tensor caches need the rest. |

### Decode host

| Item | Value | Reason |
| --- | --- | --- |
| Cards | 4× NVIDIA GeForce RTX 3080 10 GB | The decode model runs at TP=4. |
| BIOS | "Above 4G Decoding" on, "Resizable BAR" on | The P2P driver gives each card a 16 GiB BAR1. The 64-bit MMIO window must hold 4 × 16 GiB. |
| BIOS | Secure Boot off | The patched NVIDIA kernel modules are not signed. |
| IOMMU | Off or passthrough (`iommu=pt`) | The P2P driver was tested upstream in these modes. Production (AMD EPYC) set no IOMMU parameter. |
| RAM | 188 GiB or more | 32 GiB CPU KV cache, 24 GiB broker arena, the decode engine and the OS. |
| Disk | About 40 GB free | The decode checkpoint is about 19 GB. The Python environment is 8.4 GB. |
| Power | 160 W per card, 165–180 W on some cards | Production values. Tune them for your power supply and cooling. |

### Link between the hosts

Connect the hosts with a direct link. Production uses 40 GbE point to point and measures about 2.8 GB/s at the application level. A cold 32k-token handoff moves about 1 GB. 10 GbE is the minimum for this workload. 1 GbE is too slow.

Give each end a static address, for example `10.0.0.1` (TT host) and `10.0.0.2` (decode host). These are examples. The guide calls them `TT_ADDR` and `DECODE_ADDR`.

## 2. Get access to the weights

The model is ThinkingCap-Qwen3.8-27B (license: PolyForm Small Business 1.0.0, Qwen base Apache-2.0). Each host downloads its own checkpoint:

| Host | Checkpoint | Access |
| --- | --- | --- |
| TT | [`donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt`](https://huggingface.co/donach/ThinkingCap-Qwen3.8-27B-bfp4-GPTQ-tt) @ `53cb5fef0789a3cf0452553ecab080d76d25df36` | Gated: accept the terms on the model page while you are logged in. Then create a read token. |
| Decode | [`wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16`](https://huggingface.co/wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16) @ `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4` | Public. No token. |

The TT checkpoint also holds the MTP head (the multi-token-prediction draft layer). Its 15 `mtp.*` tensors are byte-identical (sha256) to those of `bottlecapai/ThinkingCap-Qwen3.8-27B-FP8` @ `e55ba7f6`. Production loaded them from that repo. You do not need it.

Put the token in a file that only root can read. Do not put it in git.

```bash
install -d -m 700 /var/lib/tt-stack-pub/secrets
install -m 400 /dev/stdin /var/lib/tt-stack-pub/secrets/hf-token   # paste the token, then Ctrl-D
```

## 3. Path A: NixOS

### 3.1 Install the TT host

1. Install NixOS on the TT host.
2. Copy [`examples/hosts/tt-host.nix`](../examples/hosts/tt-host.nix) into your configuration. Import your `hardware-configuration.nix`. Change every value marked `CHANGE`:
   - `services.tt-stack-pub.tt-prefill.decodeHost = "DECODE_ADDR";`
   - `huggingface.tokenFile`: the token file from step 2.
   - the address of the direct link.
3. Build and switch:
   ```bash
   nixos-rebuild switch --flake .#<your-tt-host>
   reboot   # the first switch adds the hugepages to the kernel command line
   ```
4. After the reboot, the host:
   - loads the `tt-kmd` driver 2.13.0 (it includes the host memory leak fix that older versions needed as a patch);
   - mounts 4 × 1 GiB hugepages at `/dev/hugepages-1G`;
   - runs `tt-prefill-weights.service`: it downloads the checkpoint and checks the hash of every file;
   - runs `tt-prefill-image.service`: it pulls `ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` and checks its 22 layer IDs against [`tt-image/pins.json`](../tt-image/pins.json);
   - runs `tt-prefill.service`: it probes the cards, starts the container with the production flags and waits for the expected boot banners and a real completion.

The first start builds the tensor caches. This can take much longer than a warm start. The unit allows 3 hours for a cold start. This limit is an estimate: the cold build time was not measured.

To build the image from source instead of pulling it, set `image.source = "nix";`. The build takes about 2 hours and needs about 120 GB of disk. See [`tt-image/README.md`](../tt-image/README.md).

Check the result:

```bash
systemctl status tt-prefill
curl -fsS http://TT_ADDR:8000/v1/models     # lists qwen3.8-27b-tt
TT_HOST=TT_ADDR scripts/smoke-completion.sh tt
```

### 3.2 Install the decode host

1. Install NixOS on the decode host. Set the BIOS as in step 1 first.
2. Copy [`examples/hosts/decode-host.nix`](../examples/hosts/decode-host.nix). Import your `hardware-configuration.nix`. Change every value marked `CHANGE`:
   - `services.tt-stack-pub.gpu-p2p.bdfs`: the PCI addresses of the four cards, from `lspci -D -d 10de:2206`.
   - `services.tt-stack-pub.pd-decode.ttHost = "TT_ADDR";` and `decodeAddress = "DECODE_ADDR";`
   - `services.tt-stack-pub.pd-link.interface`: the network interface that faces the TT host.
3. Build and switch, then reboot: the new NVIDIA driver and the BAR change load at boot.
   ```bash
   nixos-rebuild switch --flake .#<your-decode-host>
   reboot
   ```
4. After the reboot, systemd starts the units in this order:
   1. `pd-decode-weights`: downloads the decode checkpoint.
   2. `pd-handoff-broker`: the handoff broker, a shared-memory arena of 24 GiB. It receives the model state from the TT host on TCP port 18731.
   3. `pd-rtx-decode`: vLLM 0.32 at TP=4 on port 8765. It waits for the expected banners on every GPU worker. A cold start can take up to 30 minutes (FlashInfer, inductor and CUDA graph caches). A warm start takes about 105 s.
   4. `pd-router`: the router on port 8790 (socket-activated).

Check the result:

```bash
nvidia-smi topo -p2p r          # OK between all four cards
TT_HOST=TT_ADDR scripts/check-health.sh
scripts/smoke-completion.sh router
```

### What the modules contain

| Module | Content |
| --- | --- |
| `tt-host` | `tt-kmd` 2.13.0, 1 GiB hugepages, udev rule and group for `/dev/tenstorrent`, `tt-smi`, `tt-topology`, an inventory unit that records the card count, BARs, firmware and driver version |
| `tt-prefill` | weight download, image pull or Nix build with layer check, card probe with a guarded `tt-smi -r` reset, the production `docker run`, readiness and banner check, a 60 s watchdog, and (with `routerHold.url`) a drain through the router before a planned stop |
| `gpu-p2p` | the patched open NVIDIA driver 615.71.09 from [`noon-at-cgn/geforce-dynbar1-p2p`](https://github.com/noon-at-cgn/geforce-dynbar1-p2p) (pinned by commit and hash), the 16 GiB BAR1 setup, power limits |
| `pd-decode` | the vLLM Python 3.12 environment from 199 pinned wheels, the rtxopt overlays and native kernels, the broker, decode and router units |
| `pd-link` | socket buffer sizes for the direct link, a firewall rule that opens port 18731 to the TT host only, optional static address and MTU |

All env values and server arguments come from [`configs/`](../configs/). The modules only fill in the `${…}` placeholders. So [`configuration.md`](configuration.md) describes both paths.

**Warning:** the P2P driver is experimental. Its upstream says it can hang the machine or corrupt memory. Production runs it on the decode host. Without it, the collectives fall back to slower paths, and the published decode numbers do not apply.

## 4. Path B: Tenstorrent CLI on the TT host

> **Status:** the bundle is [`donach/thinkingcap-qwen3.8-27b-tt`](https://huggingface.co/donach/thinkingcap-qwen3.8-27b-tt), profile `p150x2`. The publish workflow builds it with `nix build .#tt-bundle` and pushes it ([`publish/README.md`](../publish/README.md)). Profiles are named by board target; `p150x2` is the only validated one. The earlier repo `donach/thinkingcap-qwen3.8-27b-pd-prefill-p150x2` (profile `b8-262k`) holds the previous arm. It is not yet tested on cards.

This path uses Tenstorrent's own CLI, `tt` (package `tenstorrent`). `tt serve` downloads a bundle from Hugging Face, loads the image in it, downloads the weights and starts the container. The bundle holds the same image and the same env and arguments as path A. **The bundle definition builds on the current TT arm image, `ship-cdr8g-vision-pd-pfd`; it has not yet been tested on cards** (see [`limitations.md`](limitations.md)). It is built by [`tt-bundle/`](../tt-bundle/README.md).

Prerequisites on the TT host:

- `tt-kmd` 2.13.0, 1 GiB hugepages (`hugepagesz=1G hugepages=4`), card firmware 19.17.2 and Docker. The Tenstorrent installer sets these up.
- The device files `/dev/tenstorrent/*` must be open to your user's primary group, or have mode 0666 (the `tt-kmd` default). `tt serve` runs the container with your uid and primary gid only.
- 76 GiB of free RAM for the full 52 GiB host KV tier. With less, the server uses a smaller tier and prints the size. It refuses to start below 32 GiB.

Commands:

```bash
uv tool install 'tenstorrent==1.3.1'      # tt-cli checked with this bundle (tt-model d121c509)
hf auth login                               # the token from step 2
# TT only (no decode host):
tt serve donach/thinkingcap-qwen3.8-27b-tt --profile p150x2 --port 8000
# with the decode host:
tt serve donach/thinkingcap-qwen3.8-27b-tt --profile p150x2 --port 8000 -- --pd-decode=DECODE_ADDR:18731
```

- Give `--port 8000`. Without it, `tt serve` picks a port from 20000 up and the router does not find the server.
- `--pd-decode` must be the same `host:port` as the router's `--handoff-target`. Without it, the server works as a TT-only endpoint and exports nothing.

Differences from path A, because `tt serve` has no options for them: no `--memory 76g`, no `--shm-size 2g`, no `CAP_SYS_NICE`, bridged network instead of host network, container not run as root. Their effect on speed is not measured.

## 5. Path C: scripts, without NixOS

Use this path only if you cannot use NixOS. You must do by hand what the modules do. Read the module files in [`nix/modules/`](../nix/modules/) as the exact reference.

TT host:

1. Install `tt-kmd` 2.13.0, 1 GiB hugepages and Docker.
2. Download the TT checkpoint at the pinned revision (step 2) with `hf download`.
3. `docker pull ghcr.io/donach/vllm-tt:k2-mr-pk3r-serve` and check it with [`tt-image/verify-image.py`](../tt-image/verify-image.py) or `docker image inspect` (see [`tt-image/README.md`](../tt-image/README.md)).
4. Start the container with the flags in [`configuration.md`](configuration.md#tt-serving-prefill--export): `--network host --shm-size 2g --cap-add CAP_SYS_NICE --memory 76g`, both `/dev/tenstorrent` devices, `-v /dev/hugepages-1G:/dev/hugepages-1G`, the model and cache directories, the env from `configs/tt-serving.env` and the arguments from `configs/tt-serving.args.json` with the placeholders filled.

Decode host:

1. Install the patched P2P driver and set the BAR and power limits (see `nix/modules/gpu-p2p.nix`).
2. Make the Python environment. With Nix on any Linux: `nix build .#vllm-env .#rtxopt .#pd-split`. Without Nix: `python3.12 -m venv venv && venv/bin/pip install --no-deps --require-hashes -r rtx/requirements.lock` (the same 199 wheels). Then build the native kernels from `rtx/rtxopt/` with CUDA 13.4 (`nvcc`), as `nix/pkgs/rtxopt/native-source.nix` does.
3. Follow [`scripts/README.md`](../scripts/README.md): start the broker, then decode, then the router.

The Nix-built Python environment was tested on NixOS only.

## 6. Run the gates

Before you install, run the mixed-load benchmark against the server you use now. After the install, run it again on the split. [`benchmarking.md`](benchmarking.md) tells you how.


A 200 from `/health` is not enough. Run [`verification.md`](verification.md) before you route real traffic. At minimum: a routed completion, a full handoff, a prefix hit with delta export, the failed-import recompute and greedy equivalence against a single engine.

## 7. What this repo does not ship

| Item | What to do |
| --- | --- |
| Production's RTX draft-vocabulary ranking | It was built from production traffic, so it is private. The modules use the public-corpus ranking (`packages.draft-vocab-public`, the same ranking the TT side uses). Draft acceptance, and so decode speed, can be lower than the published numbers. Build your own with [`tt-image/draft-vocab/build_draft_vocab.py`](../tt-image/draft-vocab/build_draft_vocab.py). |
| Gateway in front of the router | Production has an OpenAI-compatible gateway that fails over from the router to the TT server. Any reverse proxy can do this. |
| Telemetry and maintenance jobs | Not needed to serve. |
| Card firmware | Install it with `tt-flash`. |

## 8. What was tested, and what was not

| Item | State |
| --- | --- |
| TT image build from source | A clean build reproduces the production image layers: same OCI index `sha256:73e4bca4…` for layers 1–21. |
| TT checkpoint | Same weight files as the revision production loaded (file list and sizes). |
| Decode Python environment | Built from the production lock. All imports work. |
| Native RTX kernels | Built from source. Same sm_86 machine code as the production binaries. |
| NixOS modules | VM tests pass without cards or GPUs: units, order, `docker run` arguments equal to `configs/`, banner check, hugepages, driver build. |
| A full install on new hardware | **Not tested.** The first real install can find gaps. Report them as issues. |
| Path B (`tt serve`) | Full bundle built: layers 1–22 equal `tt-image/pins.json`. Checked with the real `tt-model` and `tt` tools, and loaded and started on Docker without cards. **Not tested on cards.** |
