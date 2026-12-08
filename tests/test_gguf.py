from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from arc.gguf import GGUFInfo, estimate_kv_bytes, read_gguf

from fixture import minimal_gguf


class TestGGUF(unittest.TestCase):
    def test_read_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.gguf"
            minimal_gguf(p)
            info = read_gguf(p)
            self.assertEqual(info.arch, "gemma4")
            self.assertEqual(info.block_count, 30)
            self.assertEqual(info.get("expert_count"), 128)
            self.assertEqual(info.get("expert_used_count"), 8)

    def test_kv_estimate_hybrid(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.gguf"
            minimal_gguf(p)
            info = read_gguf(p)
            # 25 SWA layers x 1024 cells x 8 heads x (256+256) values
            # + 5 full layers x 4096 cells x 2 heads x (512+512) values
            values = 25 * 1024 * 8 * 512 + 5 * 4096 * 2 * 1024
            expected = int(values * 8.5 / 8)
            got = estimate_kv_bytes(info, ctx=4096, kv_bpw=8.5)
            self.assertEqual(got, expected)

    def test_kv_estimate_scales_with_ctx_for_full_layers_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.gguf"
            minimal_gguf(p)
            info = read_gguf(p)
            a = estimate_kv_bytes(info, ctx=4096)
            b = estimate_kv_bytes(info, ctx=8192)
            delta_values = 5 * 4096 * 2 * 1024
            self.assertEqual(b - a, int(delta_values * 8.5 / 8))


class TestInfo(unittest.TestCase):
    def test_category_bytes(self):
        from arc.gguf import TensorInfo
        info = GGUFInfo(path=Path("x.gguf"), version=3,
                        metadata={"general.architecture": "gemma4"},
                        tensors=[
                            TensorInfo("blk.0.attn_q.weight", (2, 2), 12, 0),
                            TensorInfo("blk.0.ffn_down_exps.weight", (2, 2, 2), 2, 0),
                            TensorInfo("token_embd.weight", (2, 2), 14, 0),
                        ])
        cats = info.category_bytes()
        self.assertIn("experts", cats)
        self.assertIn("attention", cats)
        self.assertIn("embed/head", cats)


if __name__ == "__main__":
    unittest.main()
