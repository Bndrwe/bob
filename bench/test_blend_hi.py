#!/usr/bin/env python3
"""High-resolution sparse 8x8x8 SDF blend (smooth_add/cut/intersect > 1/128 up to 1/512) tests."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = os.environ.get("BOB", str(ROOT / "bazel-bin" / "bob"))


def smin(a, b, r):
    k = 2.0 * r
    g = max(k - abs(a - b), 0.0)
    return min(a, b) - g * g / (4.0 * k)


def sdf_box(x, y, z, s):
    q = (abs(x) - s, abs(y) - s, abs(z) - s)
    return math.hypot(*(max(v, 0.0) for v in q)) + min(max(q), 0.0)


def sdf_ball(x, y, z):
    return math.hypot(x, y, z - 1.0) - 0.8


def want_volume(sign_a, sign_b, sign, r, h=0.04):
    """Reference volume of box(2,2,2) blended with sphere(0.8, at=(0,0,1)) via quarter symmetry."""
    v, n = 0.0, int(1.6 / h)
    for i in range(n):
        x = (i + 0.5) * h
        for j in range(n):
            y = (j + 0.5) * h
            for k in range(int(3.4 / h)):
                z = (k + 0.5) * h - 1.4
                d = sign * smin(sign_a * sdf_box(x, y, z, 1.0), sign_b * sdf_ball(x, y, z), r)
                v += min(max(0.5 - d / h, 0.0), 1.0)
    return 4.0 * v * (h ** 3)


class BlendHi(unittest.TestCase):
    def eval_script(self, script, timeout=90):
        r = subprocess.run(
            [BOB, "eval", "--full", "--json", "-"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(data.get("ok"), data)
        return data

    def assert_clean_mesh(self, part, label):
        self.assertTrue(part["watertight"], label)
        self.assertEqual(part["boundary_edges"], 0, label)
        self.assertEqual(part["non_manifold_edges"], 0, label)
        self.assertGreater(part["volume"], 0.0, label)

    def test_ops_hi_res_accuracy(self):
        cases = [
            ("add", (1, 1, 1), 0.011),
            ("cut", (-1, 1, -1), 0.012),
            ("intersect", (-1, -1, -1), 0.012),
        ]
        for op, signs, h in cases:
            with self.subTest(op=op, h=h):
                script = (
                    f"p = box(2, 2, 2) | smooth_{op}("
                    f"sphere(0.8, segs=96, rings=48, at=(0, 0, 1)), 0.3, voxel_size={h})\n"
                )
                data = self.eval_script(script)
                self.assertEqual(data.get("warnings", []), [], f"smooth_{op}: {data.get('warnings')}")
                p = data["parts"]["p"]
                self.assert_clean_mesh(p, f"smooth_{op}@{h}")
                ref = want_volume(*signs, 0.3)
                rel_err = abs(p["volume"] - ref) / ref
                self.assertLess(rel_err, 0.01, f"smooth_{op}: vol {p['volume']:.4f} vs {ref:.4f} ({rel_err:.3%})")

    def test_organic_sculpture_fixture(self):
        pipe = ROOT / "bench" / "cases" / "190_sdf_organic_hi.pipe"
        r = subprocess.run(
            [BOB, "eval", "--full", "--json", str(pipe)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(data.get("ok"), data)
        warnings = data.get("warnings", [])
        self.assertEqual(warnings, [], f"unexpected warnings: {warnings}")
        p = data["parts"]["sculpture"]
        self.assert_clean_mesh(p, "190_sdf_organic_hi")
        self.assertEqual(p["components"], 1)

    def test_cap_warning_at_1_512(self):
        data = self.eval_script(
            "p = box(1) | smooth_add(sphere(0.6), 0.1, voxel_size=0.001, at=(0.5, 0, 0.5))\n",
            timeout=120,
        )
        w = " ".join(data.get("warnings", []))
        self.assertIn("voxel_size is too fine, 1/512 of the part is used", w)
        self.assertNotIn("1/128", w)
        self.assert_clean_mesh(data["parts"]["p"], "cap_1_512")

    @unittest.skipUnless(sys.platform == "darwin", "RSS check uses macOS /usr/bin/time -l")
    def test_peak_rss_at_1_512(self):
        script = (
            "p = sphere(1, segs=48, rings=24) | "
            "smooth_add(sphere(0.68, segs=48, rings=24, at=(0.72, 0, 0.55)), 0.28, voxel_size=0.001)\n"
        )
        r = subprocess.run(
            ["/usr/bin/time", "-l", str(BOB), "eval", "-q", "-"],
            input=script,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1/512", r.stdout + r.stderr)
        m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
        self.assertIsNotNone(m, r.stderr)
        rss_mb = int(m.group(1)) / (1024 * 1024)
        self.assertLessEqual(rss_mb, 240.0, f"1/512 smooth_add RSS {rss_mb:.1f} MB > 240 MB")


if __name__ == "__main__":
    unittest.main()
