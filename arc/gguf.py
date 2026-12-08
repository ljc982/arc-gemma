"""Minimal GGUF metadata reader used by arc-gemma's planner and pack inspector.

Only the metadata and tensor table are read; tensor data is never touched.  This
keeps `arc doctor` instant even on a 16 GiB model.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
(U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64) = range(13)

_SCALAR = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
    F32: "<f", U64: "<Q", I64: "<q", F64: "<d",
}

# ggml tensor types that appear in current Gemma packs
TENSOR_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8",
    33: "Q4_0_8_8", 34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4",
    37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0",
}

# bytes per element for the common types (for quick weight-budget estimates)
TYPE_BPW = {
    "F32": 32, "F16": 16, "BF16": 16, "Q4_0": 4.5, "Q4_1": 5.0,
    "Q5_0": 5.5, "Q5_1": 6.0, "Q8_0": 8.5, "Q2_K": 2.56, "Q3_K": 3.44,
    "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.56, "IQ2_XXS": 2.06,
    "IQ2_XS": 2.31, "IQ3_XXS": 3.06, "IQ3_S": 3.44, "IQ4_XS": 4.25,
    "IQ4_NL": 4.5, "Q2_0": 2.5, "TQ1_0": 1.69, "TQ2_0": 2.06,
    "MXFP4": 4.25, "NVFP4": 4.25,
}


class GGUFError(RuntimeError):
    pass


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return TENSOR_TYPES.get(self.type_id, f"TYPE{self.type_id}")

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        bpw = TYPE_BPW.get(self.type_name)
        if bpw is None:
            return 0
        return int(self.n_elements * bpw / 8)


@dataclass
class GGUFInfo:
    path: Path
    version: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: list[TensorInfo] = field(default_factory=list)

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size

    @property
    def arch(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    @property
    def name(self) -> str:
        return str(self.metadata.get("general.name", self.path.stem))

    @property
    def block_count(self) -> int:
        return int(self.metadata.get(f"{self.arch}.block_count", 0) or 0)

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(f"{self.arch}.{key}", default)

    def tensor_bytes(self) -> int:
        return sum(t.n_bytes for t in self.tensors)

    def type_histogram(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + t.n_bytes
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def category_bytes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            n = t.name
            if "_exps" in n:
                cat = "experts"
            elif "token_embd" in n or n.startswith("output"):
                cat = "embed/head"
            elif "attn" in n:
                cat = "attention"
            elif "ffn" in n:
                cat = "shared_ffn"
            else:
                cat = "norms"
            out[cat] = out.get(cat, 0) + t.n_bytes
        return out


class _Reader:
    """Sequential reader over an open file.

    It never loads tensor data: only the header, metadata and tensor table are
    read.  This is what lets `arc doctor` inspect five 8-16 GiB packs in
    milliseconds instead of reading them into RAM.
    """

    def __init__(self, fh):
        self.fh = fh
        self.pos = 0

    def take(self, n: int) -> bytes:
        v = self.fh.read(n)
        if len(v) != n:
            raise GGUFError("truncated GGUF file")
        self.pos += n
        return v

    def skip(self, n: int) -> None:
        self.fh.seek(n, 1)
        self.pos += n

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > 64 * 1024 * 1024:
            raise GGUFError(f"unreasonable GGUF string length {n}")
        return self.take(n).decode("utf-8", "replace")

    def value(self, typ: int):
        if typ in _SCALAR:
            return self.unpack(_SCALAR[typ])
        if typ == BOOL:
            return bool(self.unpack("<B"))
        if typ == STRING:
            return self.string()
        if typ == ARRAY:
            etyp = self.unpack("<I")
            count = self.unpack("<Q")
            # Huge tokenizer arrays are not needed for planning; keep a small
            # prefix so callers can still inspect the shape of the data.
            keep = count if count <= 64 else 0
            vals = [self.value(etyp) for _ in range(keep)]
            for _ in range(count - keep):
                if etyp == STRING:
                    n = self.unpack("<Q")
                    self.skip(n)
                elif etyp == ARRAY:
                    raise GGUFError("nested arrays are not supported by GGUF")
                elif etyp in _SCALAR:
                    self.skip(struct.calcsize(_SCALAR[etyp]))
                elif etyp == BOOL:
                    self.skip(1)
                else:
                    raise GGUFError(f"unknown GGUF array element type {etyp}")
            return {"__array__": True, "count": count, "preview": vals}
        raise GGUFError(f"unknown GGUF metadata type {typ}")


def read_gguf(path: str | Path, with_tensors: bool = True) -> GGUFInfo:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise GGUFError(f"{path} is not a GGUF file")
        r = _Reader(fh)
        r.pos = 4
        version = r.unpack("<I")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")
        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            typ = r.unpack("<I")
            metadata[key] = r.value(typ)

        tensors: list[TensorInfo] = []
        if with_tensors:
            for _ in range(n_tensors):
                name = r.string()
                n_dims = r.unpack("<I")
                dims = tuple(r.unpack("<Q") for _ in range(n_dims))
                typ = r.unpack("<I")
                offset = r.unpack("<Q")
                tensors.append(TensorInfo(name=name, shape=dims, type_id=typ, offset=offset))
    return GGUFInfo(path=path, version=version, metadata=metadata, tensors=tensors)


def estimate_kv_bytes(info: GGUFInfo, ctx: int, kv_bpw: float = 8.5) -> int:
    """Estimate target-model KV bytes for Gemma-style hybrid attention.

    Gemma 4 interleaves sliding-window layers (ring of `sliding_window`) with
    full-attention layers.  head_count_kv, key_length and value_length may be
    per-layer arrays.  We sum the per-layer live cells, capped at the window.
    """
    arch = info.arch
    n_layer = int(info.get("block_count", 0) or 0)
    if not n_layer:
        return 0
    kv_heads = info.get("attention.head_count_kv", 2)
    k_len = info.get("attention.key_length", 0)
    v_len = info.get("attention.value_length", 0)
    k_len_swa = info.get("attention.key_length_swa", k_len)
    v_len_swa = info.get("attention.value_length_swa", v_len)
    window = int(info.get("attention.sliding_window", 0) or 0)
    pattern = info.get("attention.sliding_window_pattern")

    def pick(v, i):
        if isinstance(v, dict) and v.get("__array__"):
            p = v.get("preview", [])
            if p:
                return p[min(i, len(p) - 1)]
            return v  # unresolved huge array
        if isinstance(v, (list, tuple)):
            return v[min(i, len(v) - 1)]
        return v

    total = 0.0
    for i in range(n_layer):
        h = int(pick(kv_heads, i))
        kl = int(pick(k_len, i))
        vl = int(pick(v_len, i))
        kls = int(pick(k_len_swa, i))
        vls = int(pick(v_len_swa, i))
        is_swa = True
        if isinstance(pattern, dict) and pattern.get("__array__"):
            p = pattern.get("preview", [])
            if p:
                is_swa = bool(p[min(i, len(p) - 1)])
        elif isinstance(pattern, (list, tuple)) and pattern:
            is_swa = bool(pattern[min(i, len(pattern) - 1)])
        cells = min(ctx, window) if (is_swa and window > 0) else ctx
        if is_swa and window > 0:
            total += cells * h * (kls + vls)
        else:
            total += cells * h * (kl + vl)
    return int(total * kv_bpw / 8)


def summarize(info: GGUFInfo) -> dict[str, Any]:
    cats = info.category_bytes()
    total = sum(cats.values()) or info.size_bytes
    return {
        "name": info.name,
        "arch": info.arch,
        "path": str(info.path),
        "size_gib": round(info.size_bytes / 2**30, 3),
        "tensor_gib": round(info.tensor_bytes() / 2**30, 3),
        "params_b": None,
        "layers": info.block_count,
        "context": info.get("context_length"),
        "experts": info.get("expert_count"),
        "experts_used": info.get("expert_used_count"),
        "categories_gib": {k: round(v / 2**30, 3) for k, v in cats.items()},
        "category_pct": {k: round(100 * v / total, 1) for k, v in cats.items()},
        "types": {k: round(v / 2**30, 3) for k, v in info.type_histogram().items()},
    }
