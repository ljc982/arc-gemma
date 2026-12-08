from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from arc.plan import Gpu, estimate_scratch_mib, make_plan, plan_flags

from fixture import minimal_gguf


class TestPlan(unittest.TestCase):
    def test_scratch_grows_with_ubatch(self):
        self.assertLess(estimate_scratch_mib(128, 4096), estimate_scratch_mib(512, 4096))
        self.assertLess(estimate_scratch_mib(512, 4096), estimate_scratch_mib(512, 8192))

    def test_tiny_pack_fits_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.gguf"
            minimal_gguf(p)
            gpu = Gpu("test", total_mib=12190, free_mib=11421)
            plan = make_plan(p, gpu, ctx=4096, ubatch=256, kv_type="q8_0")
            self.assertTrue(plan["fits"])
            self.assertEqual(plan["verdict"], "resident")
            flags = plan_flags(plan, None, n_max=4)
            self.assertIn("-ngl", flags)
            self.assertIn("99", flags)
            self.assertIn("-ncmoe", flags)
            self.assertEqual(flags[flags.index("-ncmoe") + 1], "0")
            self.assertIn("-fa", flags)

    def test_tiny_gpu_spills(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.gguf"
            minimal_gguf(p)
            gpu = Gpu("test", total_mib=1000, free_mib=500)
            plan = make_plan(p, gpu, ctx=4096, ubatch=512)
            self.assertFalse(plan["fits"])
            self.assertNotEqual(plan["verdict"], "resident")

    def test_mtp_flags(self):
        plan = {"ctx": 8192, "ubatch": 512, "kv_type": "q8_0"}
        flags = plan_flags(plan, "mtp.gguf", n_max=4)
        self.assertIn("--spec-type", flags)
        self.assertEqual(flags[flags.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(flags[flags.index("--spec-draft-n-max") + 1], "4")


if __name__ == "__main__":
    unittest.main()
