"""Procedural branch() tree/root generator tests.
Run with BOB=target/bob-metal python3 bench/test_branch.py."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = os.environ.get("BOB", str(ROOT / "target" / "bob-metal"))


def run(source, *args):
    return subprocess.run([BOB, "eval", *args, "-"], input=source, text=True, capture_output=True, timeout=60)


def eval_json(source):
    r = run(source, "--json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["parts"]


class BranchTests(unittest.TestCase):
    def test_defaults_and_watertight(self):
        parts = eval_json("t = branch()")
        t = parts["t"]
        self.assertTrue(t["watertight"])
        self.assertGreater(t["faces"], 100)
        self.assertGreater(t["volume"], 0.0)
        self.assertGreater(t["bbox_max"][2], 2.0)

    def test_determinism_and_seed_variation(self):
        a1 = eval_json("t = branch(seed=13, depth=4, roots=3)")["t"]
        a2 = eval_json("t = branch(seed=13, depth=4, roots=3)")["t"]
        b = eval_json("t = branch(seed=14, depth=4, roots=3)")["t"]
        self.assertEqual(a1, a2)
        self.assertTrue(b["watertight"])
        self.assertNotEqual(a1["bbox_max"], b["bbox_max"])
        self.assertNotEqual(a1["volume"], b["volume"])

    def test_alias_parity(self):
        with TemporaryDirectory() as d:
            p1 = Path(d) / "canonical.glb"
            p2 = Path(d) / "aliases.glb"
            s1 = "t = branch(seed=5, depth=3, h=2.5, r=0.15, segs=8, roots=2)"
            s2 = "t = branch(seed=5, depth=3, height=2.5, radius=0.15, segments=8, roots=2)"
            r1 = run(s1, "--json", "--out", str(p1))
            r2 = run(s2, "--json", "--out", str(p2))
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(json.loads(r1.stdout)["parts"]["t"], json.loads(r2.stdout)["parts"]["t"])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_roots_placement_and_pipeline(self):
        no_roots = eval_json("t = branch(seed=2, depth=3, roots=0)")["t"]
        with_roots = eval_json("t = branch(seed=2, depth=3, roots=5)")["t"]
        self.assertTrue(with_roots["watertight"])
        self.assertGreater(with_roots["faces"], no_roots["faces"])
        self.assertLess(with_roots["bbox_min"][2], no_roots["bbox_min"][2])

        placed = eval_json('t = branch(seed=2, depth=2, roots=3, z0=0, at=(3, -2, 1), rot=(0, 0, 30)) | deform(noise, amount=0.02) | mat("walnut")')["t"]
        self.assertTrue(placed["watertight"])
        self.assertAlmostEqual(placed["bbox_min"][2], 1.0, delta=0.15)
        self.assertGreater(placed["bbox_min"][0], 1.0)

    def test_depth_bounds_and_limb_budget(self):
        trunk_only = eval_json("t = branch(seed=0, depth=0, segs=6, roots=0)")["t"]
        self.assertTrue(trunk_only["watertight"])
        for segs in (4, 6, 24):
            with self.subTest(segs=segs):
                big = eval_json(f"t = branch(seed=3, depth=7, forks=4, segs={segs}, roots=8)")["t"]
                max_limbs = min(512, 120000 // (segs * 20))
                self.assertTrue(big["watertight"])
                self.assertLessEqual(big["components"], max_limbs)
                self.assertLessEqual(big["components"] * segs * 20, 120000)
                self.assertLessEqual(big["faces"], max_limbs * segs * 11)

    def test_rejects_invalid_params(self):
        bad_cases = [
            "branch(h=0)",
            "branch(h=-1)",
            "branch(r=0)",
            "branch(r=-0.1)",
            "branch(taper=0.14)",
            "branch(taper=0.96)",
            "branch(spread=-0.01)",
            "branch(spread=1.51)",
            "branch(depth=-1)",
            "branch(depth=8)",
            "branch(depth=2.5)",
            "branch(forks=0)",
            "branch(forks=5)",
            "branch(forks=2.5)",
            "branch(segs=3)",
            "branch(segs=25)",
            "branch(segs=6.5)",
            "branch(roots=-1)",
            "branch(roots=9)",
            "branch(roots=1.5)",
            "branch(seed=exp(1000))",
            "branch(twist=sqrt(-1))",
            "branch(h=exp(1000))",
            "branch(r=sqrt(-1))",
        ]
        for expr in bad_cases:
            with self.subTest(expr=expr):
                r = run(f"t = {expr}")
                self.assertNotEqual(r.returncode, 0, f"expected failure for {expr}")

    def test_glb_export_and_spec(self):
        with TemporaryDirectory() as d:
            glb = Path(d) / "tree.glb"
            r = run('t = branch(seed=9, depth=4, roots=4, z0=0) | mat("walnut")', "--out", str(glb))
            self.assertEqual(r.returncode, 0, r.stderr)
            data = glb.read_bytes()
            self.assertGreater(len(data), 1000)
            magic, version, length = struct.unpack_from("<4sII", data, 0)
            self.assertEqual(magic, b"glTF")
            self.assertEqual(version, 2)
            self.assertEqual(length, len(data))
            chunk_len, chunk_type = struct.unpack_from("<I4s", data, 12)
            self.assertEqual(chunk_type, b"JSON")
            doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
            self.assertGreaterEqual(len(doc.get("meshes", [])), 1)
            self.assertGreaterEqual(len(doc.get("accessors", [])), 1)

        spec = subprocess.run([BOB, "spec", "branch"], text=True, capture_output=True, timeout=30)
        self.assertEqual(spec.returncode, 0, spec.stderr)
        self.assertIn("branch(", spec.stdout)


if __name__ == "__main__":
    unittest.main()
