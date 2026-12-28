"""High-resolution adaptive remesh() (> 1/128 up to 1/512) tests and RSS checks."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class RemeshHi(unittest.TestCase):
    def part(self, expression, timeout=30):
        r = subprocess.run(
            [BOB, "eval", "--full", "--json", "-"],
            input=f"p = {expression}\n",
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = json.loads(r.stdout)
        p = data["parts"]["p"]
        self.assertTrue(p["watertight"], expression)
        self.assertEqual(p["boundary_edges"], 0, expression)
        self.assertEqual(p["non_manifold_edges"], 0, expression)
        return p, data.get("warnings", [])

    def test_shapes_at_hi_resolutions(self):
        cases = [
            ("sphere(1)", 2.0, 0),
            ("torus(1,0.25)", 2.5, 1),
            ("box(1,0.25,0.125)", 1.0, 0),
        ]
        for shape, span, genus in cases:
            ref, _ = self.part(shape)
            for div in (256, 384, 512):
                with self.subTest(shape=shape, div=div):
                    h = span / div
                    p, warnings = self.part(f"{shape} | remesh({h:.12g})")
                    self.assertEqual(warnings, [], f"{shape}@{div}: {warnings}")
                    self.assertEqual(p["components"], 1)
                    self.assertEqual(p["genus"], genus)
                    rel_err = abs(p["volume"] - ref["volume"]) / ref["volume"]
                    self.assertLess(rel_err, 0.005, f"{shape}@{div}: vol err {rel_err:.4%}")

    def test_cap_warning_at_1_1000(self):
        p, warnings = self.part("box(1,0.25,0.125) | remesh(0.001)")
        w = " ".join(warnings)
        self.assertIn("voxel_size is too fine, 1/512 of the part is used", w)
        self.assertEqual(p["faces"], 2 * (512 * 128 + 128 * 64 + 64 * 512))

    @unittest.skipUnless(sys.platform == "darwin", "RSS check uses macOS /usr/bin/time -l")
    def test_sphere_peak_rss(self):
        # Measure pure remesh peak RSS (-q skips post-eval report triangulation).
        limits_mb = [(256, 80.0), (384, 140.0), (512, 220.0)]
        for div, limit_mb in limits_mb:
            with self.subTest(div=div):
                h = 2.0 / div
                r = subprocess.run(
                    ["/usr/bin/time", "-l", str(BOB), "eval", "-q", "-"],
                    input=f"p = sphere(1) | remesh({h:.12g})\n",
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
                self.assertIsNotNone(m, r.stderr)
                rss_mb = int(m.group(1)) / (1024 * 1024)
                self.assertLessEqual(
                    rss_mb, limit_mb,
                    f"sphere(1)@1/{div} RSS {rss_mb:.1f} MB > {limit_mb:.0f} MB",
                )


if __name__ == "__main__":
    unittest.main()
