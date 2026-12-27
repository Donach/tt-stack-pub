"""Lazy pread safetensors loader for Meta Muse-Glimmer-1.5-30B-INT4 & BF16 checkpoints,
plus checkpoint-keyed TTNN tensor cache naming (avoids unkeyed cache collisions).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Callable, Iterator, Mapping

try:
    import torch
except ImportError:  # allow pure-Python unit tests on bare host
    torch = None  # type: ignore[assignment]

_DTYPE_MAP = (
    {
        "BOOL": (torch.bool, 1),
        "U8": (torch.uint8, 1),
        "I8": (torch.int8, 1),
        "I16": (torch.int16, 2),
        "F16": (torch.float16, 2),
        "BF16": (torch.bfloat16, 2),
        "I32": (torch.int32, 4),
        "F32": (torch.float32, 4),
        "I64": (torch.int64, 8),
        "F64": (torch.float64, 8),
    }
    if torch is not None
    else {}
)


def checkpoint_cache_key(model_dir: str | Path, *, tp_size: int = 2, tag: str = "") -> str:
    """Compute a stable cache key tied to the exact checkpoint index/config + TP + tag."""
    p = Path(model_dir).resolve()
    h = hashlib.sha256()
    h.update(f"tp={tp_size}|tag={tag}|dir={p.name}".encode())
    for fname in ("config.json", "model.safetensors.index.json", "packed_quant_config.json"):
        fp = p / fname
        if fp.is_file():
            h.update(fname.encode())
            h.update(fp.read_bytes())
    return h.hexdigest()[:16]


def dequant_fractional_q4(packed, scale, offset, *, row_chunk: int = 1024):
    """Dequantize Meta's QAT packed INT4 (group_size=256, low_nibble_even_col) to bfloat16.

    packed: uint8 [N, K/2]
    scale:  fp16/bf16 [N, K/G]
    offset: fp16/bf16 [N, K/G]
    Formula: w = (q + offset) * scale  where q in [0..15]
    """
    n_rows, k_half = packed.shape
    k_dim = k_half * 2
    n_groups = scale.shape[-1]
    group_size = k_dim // n_groups
    out = torch.empty((n_rows, k_dim), dtype=torch.bfloat16)
    for start in range(0, n_rows, row_chunk):
        end = min(start + row_chunk, n_rows)
        p = packed[start:end]
        lo = (p & 0x0F).to(torch.float32)
        hi = ((p >> 4) & 0x0F).to(torch.float32)
        q = torch.stack((lo, hi), dim=-1).reshape(end - start, n_groups, group_size)
        s = scale[start:end].to(torch.float32).unsqueeze(-1)
        z = offset[start:end].to(torch.float32).unsqueeze(-1)
        out[start:end] = ((q + z) * s).reshape(end - start, k_dim).to(torch.bfloat16)
    return out


class _ShardReader:
    def __init__(self, path: Path):
        self._path = path
        self._f = open(path, "rb")
        (hlen,) = struct.unpack("<Q", self._f.read(8))
        self._header = json.loads(self._f.read(hlen).decode("utf-8"))
        self._header.pop("__metadata__", None)
        self._data_start = 8 + hlen

    def keys(self) -> list[str]:
        return list(self._header.keys())

    def get_tensor(self, key: str):
        meta = self._header[key]
        tdtype, _ = _DTYPE_MAP[meta["dtype"]]
        begin, end = meta["data_offsets"]
        nbytes = end - begin
        shape = tuple(meta["shape"])
        if nbytes == 0:
            return torch.empty(shape, dtype=tdtype)
        buf = bytearray(nbytes)
        view = memoryview(buf)
        self._f.seek(self._data_start + begin)
        read = 0
        while read < nbytes:
            n = self._f.readinto(view[read:])
            if not n:
                raise IOError(f"Short read for {key!r} in {self._path}")
            read += n
        t = torch.frombuffer(buf, dtype=tdtype)
        return t.view(*shape) if shape else t.reshape(())

    def close(self) -> None:
        self._f.close()


class LazyMuseStateDict(Mapping):
    """Pread-backed lazy state dict that transparently dequantizes Meta INT4 packed tensors."""

    def __init__(self, model_dir: str | Path):
        self._dir = Path(model_dir)
        self._readers: dict[Path, _ShardReader] = {}
        self._key_to_file: dict[str, Path] = {}
        idx_path = self._dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text())["weight_map"]
            for k, fname in wm.items():
                self._key_to_file[k] = self._dir / fname
        else:
            for sf in sorted(self._dir.glob("*.safetensors")):
                r = self._get_reader(sf)
                for k in r.keys():
                    self._key_to_file[k] = sf

        self._virtual_keys: set[str] = set(self._key_to_file.keys())
        for k in list(self._key_to_file.keys()):
            if k.endswith(".weight_packed"):
                stem = k[: -len(".weight_packed")]
                if f"{stem}.weight_scale" in self._key_to_file and f"{stem}.weight_offset" in self._key_to_file:
                    self._virtual_keys.add(f"{stem}.weight")

    def _get_reader(self, path: Path) -> _ShardReader:
        r = self._readers.get(path)
        if r is None:
            r = _ShardReader(path)
            self._readers[path] = r
        return r

    def __getitem__(self, key: str):
        if key.endswith(".weight"):
            stem = key[: -len(".weight")]
            sk, ok = f"{stem}.weight_scale", f"{stem}.weight_offset"
            if sk in self._key_to_file and ok in self._key_to_file:
                pk = key if key in self._key_to_file else f"{stem}.weight_packed"
                if pk in self._key_to_file:
                    packed = self._get_reader(self._key_to_file[pk]).get_tensor(pk)
                    scale = self._get_reader(self._key_to_file[sk]).get_tensor(sk)
                    offset = self._get_reader(self._key_to_file[ok]).get_tensor(ok)
                    return dequant_fractional_q4(packed, scale, offset)
        if key in self._key_to_file:
            t = self._get_reader(self._key_to_file[key]).get_tensor(key)
            return t.to(torch.bfloat16) if t.dtype == torch.float32 else t
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._virtual_keys)

    def __len__(self) -> int:
        return len(self._virtual_keys)

    def close(self) -> None:
        for r in self._readers.values():
            r.close()
        self._readers.clear()


class PrefixStateView:
    """Zero-copy lazy prefix view over a Mapping so tensor-cache hits skip INT4 dequantization."""

    def __init__(self, base: Mapping, prefix: str):
        self._base = base
        self._prefix = prefix

    def __getitem__(self, key: str):
        return self._base[f"{self._prefix}{key}"]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and f"{self._prefix}{key}" in self._base


def resolve_tensor_cache_dir(state_dict, *, tp_size: int, tag: str) -> Path | None:
    """Return a checkpoint-keyed TTNN tensor cache directory when caching is enabled."""
    if os.environ.get("MUSE_TP2_TENSOR_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    model_dir = getattr(state_dict, "_dir", None)
    if model_dir is None:
        return None
    base = Path(os.environ.get("MUSE_TP2_TENSOR_CACHE_DIR", "/root/.cache/ttnn/muse-tp2"))
    key = checkpoint_cache_key(model_dir, tp_size=tp_size, tag=tag)
    out = base / key
    out.mkdir(parents=True, exist_ok=True)
    return out


def cached_ttnn_tensor(mesh_device, cache_dir: Path | None, name: str, build_fn: Callable):
    """Load a pre-quantized/sharded TTNN mesh tensor from `cache_dir` or build & dump atomically."""
    if cache_dir is None:
        return build_fn()
    import ttnn

    fp = cache_dir / f"{name}.tensorbin"
    if fp.is_file():
        return ttnn.load_tensor(str(fp), device=mesh_device)
    t = build_fn()
    tmp = cache_dir / f".{name}.{os.getpid()}.tmp.tensorbin"
    try:
        ttnn.dump_tensor(str(tmp), t)
        os.replace(tmp, fp)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return t
