#!/usr/bin/env python3
"""Stage and, on the RTX host, convert the pinned Muse serving checkpoints."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


GROUP_SIZE = 128
SHARD_LIMIT = 4_800_000_000
MODEL_NAME = "Muse-Glimmer-1.5-30B-INT4"
ASSISTANT_NAME = f"{MODEL_NAME}-assistant"
RTX_MODEL_NAME = "Muse-Glimmer-1.5-30B-GPTQ-maxabs"
RTX_ASSISTANT_NAME = f"{ASSISTANT_NAME}-GPTQ-hybrid"
INDEXER_FILE = "lightning_indexer_bf16.safetensors"

SHARD_FILES = {
    "model-00001-of-00004.safetensors": "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5",
    "model-00002-of-00004.safetensors": "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926",
    "model-00003-of-00004.safetensors": "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03",
    "model-00004-of-00004.safetensors": "6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5",
}

LICENSE_FILES = ("LICENSE", "README.md", "USAGE_POLICY.md")
TEXT_FILES = ("chat_template.jinja", "generation_config.json", "processor_config.json",
              "qat_quantization_spec.json", "tokenizer.json", "tokenizer_config.json")
ASSISTANT_LAYERS = (
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.gate_up_proj", "mlp.down_proj",
)
TARGET_EXCLUDES = (
    "lm_head", "model.language_model.embed_tokens", "model.vision_tower", "model.multi_modal_projector",
)


@dataclass(frozen=True)
class Snapshot:
    name: str
    repo: str
    revision: str
    metadata: tuple[str, ...]
    tensors: dict[str, str]

    @property
    def files(self):
        return (*self.metadata, *self.tensors)


MODEL = Snapshot(
    MODEL_NAME, f"meta-models/{MODEL_NAME}", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
    (*LICENSE_FILES, *TEXT_FILES, "config.json", "packed_quant_config.json", "model.safetensors.index.json"),
    SHARD_FILES,
)
ASSISTANT = Snapshot(
    ASSISTANT_NAME, f"meta-models/{ASSISTANT_NAME}", "1966a87abdb368b106ae19d1382667ecf6d0b928",
    (*LICENSE_FILES, "config.json", "packed_quant_config.json", "model.safetensors.index.json"),
    {"model.safetensors": "65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e"},
)
INDEXER = Snapshot(
    INDEXER_FILE, f"exit-the-moat/{MODEL_NAME.removesuffix('-INT4')}-Lightning-Indexer",
    "de8ab16092c861f49394c83889ece058cb3887c1", (),
    {INDEXER_FILE: "2fd8279d9870a8d6718bb716024ae1730eec22ba9d87283bee69d0a63978c248"},
)


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty checkpoint file: {path}")


def verify_snapshot(path, snapshot, verify_hashes):
    for name in snapshot.files:
        require_file(path / name)
    if verify_hashes:
        for name, expected in snapshot.tensors.items():
            with (path / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"SHA256 mismatch for {path / name}: {actual} (wanted {expected})")


def staged_dir(path, action):
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temp:
        staging = Path(temp) / "staging"
        staging.mkdir()
        action(staging)
        if path.exists() or path.is_symlink():
            raise ValueError(f"Destination appeared during preparation: {path}")
        staging.rename(path)


def prepare_snapshot(root, snapshot, offline, verify_hashes):
    path = root / snapshot.name
    if path.exists() or path.is_symlink() or offline:
        verify_snapshot(path, snapshot, verify_hashes)
        return path

    from huggingface_hub import snapshot_download

    def download(staging):
        snapshot_download(repo_id=snapshot.repo, revision=snapshot.revision,
                          allow_patterns=list(snapshot.files), local_dir=staging)
        verify_snapshot(staging, snapshot, verify_hashes)

    staged_dir(path, download)
    return path


def prepare_indexer(root, offline, verify_hashes):
    path = root / INDEXER_FILE
    if path.exists() or path.is_symlink() or offline:
        verify_snapshot(root, INDEXER, verify_hashes)
        return

    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(prefix=".indexer-", dir=root) as temp:
        staging = Path(temp)
        hf_hub_download(repo_id=INDEXER.repo, revision=INDEXER.revision,
                        filename=INDEXER_FILE, local_dir=staging)
        verify_snapshot(staging, INDEXER, verify_hashes)
        # Hard linking fails when another process has already installed the file.
        path.hardlink_to(staging / INDEXER_FILE)


def dequantize(torch, packed, scale, offset, device):
    packed = packed.to(device)
    rows, half_width = packed.shape
    codes = torch.empty((rows, half_width * 2), dtype=torch.float32, device=device)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    scale = scale.to(device, dtype=torch.float32)
    offset = offset.to(device, dtype=torch.float32)
    groups = codes.reshape(rows, scale.shape[1], -1)
    return ((groups + offset.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape_as(codes)


RECIPE = "muse-gptq-maxabs-symmetric-g128-recip32-v1"
RECIPE_FILE = "muse-quantization-recipe.json"


def quantize(torch, weights, *, assistant):
    rows, width = weights.shape
    if width % GROUP_SIZE or rows % 8:
        raise ValueError(f"Unsupported Marlin tensor shape: {tuple(weights.shape)}")
    groups = weights.reshape(rows, width // GROUP_SIZE, GROUP_SIZE)
    # The served CUDA quantizer multiplies by a rounded FP32 reciprocal
    # for scalar division. Preserve that rounding explicitly on CPU as well.
    scales = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) * (1.0 / 7.0)
    values = (groups / scales).round().clamp(-8, 7).to(torch.int32) + 8
    values = values.reshape(rows, width).t().contiguous().view(width // 8, 8, rows)
    shifts = torch.arange(8, device=weights.device, dtype=torch.int32).view(1, 8, 1) * 4
    packed = (values << shifts).sum(dim=1, dtype=torch.int32).cpu()
    # These are the exact stored sentinels in the served symmetric checkpoints.
    zero_word = 0x77777777 if assistant else -2004318072  # 0x88888888 as signed int32
    return {
        "qweight": packed,
        "scales": scales.squeeze(-1).t().contiguous().to(torch.float16).cpu(),
        "qzeros": torch.full((width // GROUP_SIZE, rows // 8), zero_word, dtype=torch.int32),
        "g_idx": torch.arange(width, dtype=torch.int32) // GROUP_SIZE,
    }


def output_config(source, assistant):
    config = json.loads((source / "config.json").read_text())
    quant = dict(bits=4, group_size=GROUP_SIZE, sym=True, desc_act=False, quant_method="gptq")
    if assistant:
        quant["modules_in_block_to_quantize"] = list(ASSISTANT_LAYERS)
    else:
        quant["modules_to_not_convert"] = list(TARGET_EXCLUDES)
        if "quantization_config" in config.get("text_config", {}):
            config["text_config"]["quantization_config"] = quant
    config["quantization_config"] = quant
    return config


class ShardedWriter:
    def __init__(self, path, save_file):
        self.path = path
        self.save_file = save_file
        self.shard = {}
        self.weight_map = {}
        self.size = 0
        self.index = 1

    def add(self, name, tensor):
        size = tensor.numel() * tensor.element_size()
        if self.size + size > SHARD_LIMIT:
            self.flush()
        self.shard[name] = tensor
        self.size += size

    def flush(self):
        if not self.shard:
            return
        filename = f"model-{self.index:05d}.safetensors"
        self.save_file(self.shard, self.path / filename)
        self.weight_map.update(dict.fromkeys(self.shard, filename))
        self.shard.clear()
        self.size = 0
        self.index += 1
        print(f"Wrote {filename}", flush=True)

    def finish(self):
        self.flush()
        index = {"metadata": {}, "weight_map": self.weight_map}
        (self.path / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def packed_weights(get_tensor, name):
    return tuple(get_tensor(f"{name}.weight_{part}") for part in ("packed", "scale", "offset"))


def retained_bf16(torch, get_tensor, name, device):
    packed, scale, offset = packed_weights(get_tensor, name)
    out = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=torch.bfloat16)
    for start in range(0, len(out), 16384):
        part = slice(start, start + 16384)
        out[part] = dequantize(torch, packed[part], scale[part], offset[part], device).bfloat16().cpu()
    return out


def convert_target(torch, safe_open, save_file, source, output, device):
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    if set(index.values()) != set(SHARD_FILES):
        raise ValueError("Unexpected Muse source shard layout")
    writer = ShardedWriter(output, save_file)
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(source / name, framework="pt", device="cpu"))
            for name in SHARD_FILES
        }

        def get_tensor(name):
            return shards[index[name]].get_tensor(name)

        quantized_paths = {
            name.removesuffix(".weight_scale") for name in index
            if name.startswith("model.language_model.layers.") and name.endswith(".weight_scale")
        }
        for name in sorted(quantized_paths):
            weights = dequantize(torch, *packed_weights(get_tensor, name), device)
            for suffix, tensor in quantize(torch, weights, assistant=False).items():
                writer.add(f"{name}.{suffix}", tensor)
            del weights

        for name in sorted(index):
            if name.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
                continue
            if name.rpartition(".")[0] in quantized_paths or name.endswith((".weight_scale", ".weight_offset")):
                continue
            stem = name.removesuffix(".weight_packed")
            if stem != name and f"{stem}.weight_scale" in index:
                writer.add(f"{stem}.weight", retained_bf16(torch, get_tensor, stem, device))
            else:
                writer.add(name, get_tensor(name))
        writer.finish()


def assistant_quantized(stem):
    scope, _, suffix = stem.partition(".")
    layer, _, operator = suffix.partition(".")
    return scope == "layers" and layer.isdecimal() and operator in ASSISTANT_LAYERS


def convert_assistant(torch, safe_open, save_file, source, output, device):
    tensors = {}
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
        names = set(weights.keys())
        for name in sorted(names):
            if name.endswith((".weight_scale", ".weight_offset")):
                continue
            stem = name.removesuffix(".weight_packed")
            if stem == name or f"{stem}.weight_scale" not in names:
                tensors[name] = weights.get_tensor(name)
            elif assistant_quantized(stem):
                dequant = dequantize(torch, *packed_weights(weights.get_tensor, stem), device)
                tensors.update({f"{stem}.{suffix}": tensor for suffix, tensor in
                                quantize(torch, dequant, assistant=True).items()})
                del dequant
            else:
                tensors[f"{stem}.weight"] = retained_bf16(torch, weights.get_tensor, stem, device)
        save_file(tensors, output / "model.safetensors")


def tensor_header(path):
    require_file(path)
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 16 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length: {path}")
        parsed = json.loads(stream.read(length))
    parsed.pop("__metadata__", None)
    if not parsed:
        raise ValueError(f"Empty safetensors file: {path}")
    end = max(tensor["data_offsets"][1] for tensor in parsed.values())
    if end != path.stat().st_size - length - 8:
        raise ValueError(f"Safetensors size disagrees with header: {path}")
    return parsed


def check_derived(path, source, assistant):
    marker = path / RECIPE_FILE
    expected_recipe = {"recipe": RECIPE, "assistant": assistant}
    if not marker.is_file() or json.loads(marker.read_text()) != expected_recipe:
        raise ValueError(f"{path} lacks the current conversion recipe marker; prepare a new weights root")
    require_file(path / "config.json")
    config = json.loads((path / "config.json").read_text())
    if config != output_config(source, assistant):
        raise ValueError(f"Checkpoint configuration differs from the serving recipe: {path / 'config.json'}")
    if assistant:
        tensors = tensor_header(path / "model.safetensors")
        expected = {"fc.weight": "BF16", "layers.0.self_attn.q_proj.weight": "BF16",
                    "layers.0.self_attn.o_proj.qweight": "I32"}
        if any(tensors.get(name, {}).get("dtype") != dtype for name, dtype in expected.items()):
            raise ValueError(f"Unexpected hybrid assistant tensor layout: {path}")
    else:
        index_path = path / "model.safetensors.index.json"
        require_file(index_path)
        index = json.loads(index_path.read_text())["weight_map"]
        expected = {f"model-{idx:05d}.safetensors" for idx in range(1, 6)}
        if set(index.values()) != expected:
            raise ValueError(f"Unexpected GPTQ shard layout: {index_path}")
        for name in expected:
            tensor_names = {key for key, shard in index.items() if shard == name}
            if tensor_names != tensor_header(path / name).keys():
                raise ValueError(f"GPTQ shard disagrees with the weight index: {path / name}")


def prepare_derived(path, source, device, assistant, check):
    if path.exists() or path.is_symlink() or check:
        check_derived(path, source, assistant)
        return

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    def convert(output):
        metadata = LICENSE_FILES if assistant else (*LICENSE_FILES, *TEXT_FILES)
        for name in metadata:
            shutil.copyfile(source / name, output / name)
        (output / "config.json").write_text(json.dumps(output_config(source, assistant), indent=2))
        converter = convert_assistant if assistant else convert_target
        converter(torch, safe_open, save_file, source, output, device)
        (output / RECIPE_FILE).write_text(json.dumps({"recipe": RECIPE, "assistant": assistant}) + "\n")
        check_derived(output, source, assistant)

    staged_dir(path, convert)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="directory shared by the launchers")
    parser.add_argument("--side", choices=("tt", "rtx", "both"), default="both")
    parser.add_argument("--device", default="cuda:0", help="Torch conversion device, or cpu for an unvalidated slow path")
    parser.add_argument("--with-indexer", action="store_true",
                        help="also fetch the external MITNC-1.0 noncommercial Lightning Indexer used for long TT prompts")
    parser.add_argument("--offline", action="store_true", help="require source snapshots already present")
    parser.add_argument("--verify-source", action="store_true", help="hash the full source tensor files (reads over 18 GB)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the requested checkpoints without writing or downloading")
    mode.add_argument("--dry-run", action="store_true", help="print checkpoint locations and revisions")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if args.dry_run:
        for snapshot in (MODEL, ASSISTANT, *((INDEXER,) if args.with_indexer else ())):
            print(f"{snapshot.repo}@{snapshot.revision} -> {root / snapshot.name}")
        if args.side != "tt":
            print(f"RTX conversions on {args.device}: {root / RTX_MODEL_NAME}, {root / RTX_ASSISTANT_NAME}")
        return 0
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
    source_paths = [
        prepare_snapshot(root, snapshot, args.offline or args.check, args.verify_source)
        for snapshot in (MODEL, ASSISTANT)
    ]
    if args.with_indexer:
        prepare_indexer(root, args.offline or args.check, args.verify_source)
    if args.side != "tt":
        for path, source, assistant in zip((RTX_MODEL_NAME, RTX_ASSISTANT_NAME), source_paths, (False, True), strict=True):
            prepare_derived(root / path, source, args.device, assistant, args.check)
    print(f"Muse {args.side} checkpoints ready at {root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"Muse checkpoint preparation: {error}")
