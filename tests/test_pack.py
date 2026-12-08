from __future__ import annotations

import unittest
from pathlib import Path

from arc.pack import build_command, estimate_size_gib


class TestPack(unittest.TestCase):
    def test_estimate_order(self):
        # The resident speed pack is the smallest; iq3 should be larger but
        # still under the 12 GB cliff.
        self.assertLess(estimate_size_gib("speed"), estimate_size_gib("iq3"))
        self.assertLess(estimate_size_gib("iq3"), estimate_size_gib("reference"))

    def test_options_before_positionals(self):
        cmd = build_command(Path("llama-quantize"), Path("in.gguf"), Path("out.gguf"),
                            "speed", threads=6)
        # options must precede in/out/type/threads (llama-quantize ignores
        # options after the first positional argument)
        first_pos = min(cmd.index("in.gguf"), cmd.index("out.gguf"))
        self.assertLess(cmd.index("--tensor-type"), first_pos)
        self.assertEqual(cmd[-1], "6")
        self.assertEqual(cmd[-2], "Q4_K_M")
        self.assertEqual(cmd[-3], "out.gguf")

    def test_every_profile_has_allowed_overrides(self):
        for profile in ("speed", "balanced", "q3", "iq2", "iq3"):
            cmd = build_command(Path("q"), Path("in"), Path("out"), profile)
            self.assertIn("--tensor-type", cmd)
            self.assertIn("ffn_gate_up_exps", " ".join(cmd))
            self.assertIn("ffn_down_exps", " ".join(cmd))


if __name__ == "__main__":
    unittest.main()
