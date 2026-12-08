from __future__ import annotations

import struct
from pathlib import Path


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def minimal_gguf(path: Path, block_count: int = 30, ctx: int = 4096) -> None:
    """Write a tiny, tensor-less GGUF with Gemma 4 metadata for planner tests."""
    kvs = []

    def kv_str(key, val):
        kvs.append((key, 8, _s(val)))

    def kv_u32(key, val):
        kvs.append((key, 4, struct.pack("<I", val)))

    def kv_f32(key, val):
        kvs.append((key, 6, struct.pack("<f", val)))

    def kv_arr_u32(key, vals):
        data = struct.pack("<I", 4) + struct.pack("<Q", len(vals)) + b"".join(struct.pack("<I", v) for v in vals)
        kvs.append((key, 9, data))

    def kv_arr_bool(key, vals):
        data = struct.pack("<I", 7) + struct.pack("<Q", len(vals)) + b"".join(struct.pack("<B", 1 if v else 0) for v in vals)
        kvs.append((key, 9, data))

    kv_str("general.architecture", "gemma4")
    kv_str("general.name", "tiny-test")
    kv_u32("gemma4.block_count", block_count)
    kv_u32("gemma4.context_length", ctx)
    kv_arr_u32("gemma4.attention.head_count_kv", [2 if i % 6 == 5 else 8 for i in range(block_count)])
    kv_u32("gemma4.attention.key_length", 512)
    kv_u32("gemma4.attention.value_length", 512)
    kv_u32("gemma4.attention.key_length_swa", 256)
    kv_u32("gemma4.attention.value_length_swa", 256)
    kv_u32("gemma4.attention.sliding_window", 1024)
    kv_arr_bool("gemma4.attention.sliding_window_pattern", [i % 6 != 5 for i in range(block_count)])
    kv_u32("gemma4.expert_count", 128)
    kv_u32("gemma4.expert_used_count", 8)
    kv_f32("gemma4.rope.freq_base", 1e6)
    kv_f32("gemma4.rope.freq_base_swa", 1e4)

    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", 0))          # tensors
        f.write(struct.pack("<Q", len(kvs)))   # kv count
        for key, typ, payload in kvs:
            f.write(_s(key))
            f.write(struct.pack("<I", typ))
            f.write(payload)
