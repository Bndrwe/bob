"""Branch v2 tests: root flare, grounded roots (no stilts), gnarliness/force, continuous bark UVs,
pbr_tex("bark") UV reuse, validation, and 200_tree_bark_winter.pipe fixture.
Run with BOB=target/bob-metal python3 bench/test_branch_v2.py."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = os.environ.get("BOB", str(ROOT / "target" / "bob-metal"))
CASE_200 = ROOT / "bench" / "cases" / "200_tree_bark_winter.pipe"


def run(source, *args):
    return subprocess.run([BOB, "eval", *args, "-"], input=source, text=True, capture_output=True, timeout=90)


def eval_json(source):
    r = run(source, "--json")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["parts"]


def parse_glb(raw):
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2 and length == len(raw)
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON"
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen, btype = struct.unpack_from("<I4s", raw, off)
    assert btype == b"BIN\x00"
    bin_ = raw[off + 8 : off + 8 + blen]
    return doc, bin_


def read_texcoord0(doc, bin_):
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    assert "TEXCOORD_0" in attrs, f"missing TEXCOORD_0 in {attrs}"
    acc = doc["accessors"][attrs["TEXCOORD_0"]]
    assert acc["type"] == "VEC2" and acc["componentType"] == 5126
    bv = doc["bufferViews"][acc["bufferView"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    uvs = []
    for i in range(count):
        u, v = struct.unpack_from("<ff", bin_, start + i * 8)
        uvs.append((u, v))
    return uvs


class BranchV2Tests(unittest.TestCase):
    def test_flare_buttress_and_flat_base(self):
        no_flare = eval_json("t = branch(seed=5, depth=0, h=2.0, r=0.16, segs=12, roots=0, flare=0.0, gnarliness=0.0, force=(0,0,0))")["t"]
        hi_flare = eval_json("t = branch(seed=5, depth=0, h=2.0, r=0.16, segs=12, roots=0, flare=0.8, gnarliness=0.0, force=(0,0,0))")["t"]
        self.assertTrue(no_flare["watertight"])
        self.assertTrue(hi_flare["watertight"])
        # Flat seated base at z=0
        self.assertAlmostEqual(no_flare["bbox_min"][2], 0.0, delta=1e-4)
        self.assertAlmostEqual(hi_flare["bbox_min"][2], 0.0, delta=1e-4)
        # Buttress flare widens base footprint and adds volume
        w_no = no_flare["bbox_max"][0] - no_flare["bbox_min"][0]
        w_hi = hi_flare["bbox_max"][0] - hi_flare["bbox_min"][0]
        self.assertGreater(w_hi, w_no * 1.35)
        self.assertGreater(hi_flare["volume"], no_flare["volume"] * 1.08)

    def test_grounded_roots_no_stilts(self):
        r = 0.16
        raw = eval_json(f"t = branch(seed=7, depth=4, h=2.0, r={r}, segs=8, roots=5, flare=0.6)")["t"]
        seated = eval_json(f"t = branch(seed=7, depth=4, h=2.0, r={r}, segs=8, roots=5, flare=0.6, z0=0)")["t"]
        self.assertTrue(raw["watertight"])
        self.assertTrue(seated["watertight"])
        # Roots dip gently below z=0 (-0.18*r..-0.25*r, no deep spider legs / stilts)
        self.assertLess(raw["bbox_min"][2], 0.0)
        self.assertGreaterEqual(raw["bbox_min"][2], -0.28 * r)
        # z0=0 grounds cleanly at z=0 with tiny vertical shift (<= 0.28*r)
        self.assertAlmostEqual(seated["bbox_min"][2], 0.0, delta=1e-4)
        self.assertLess(seated["bbox_max"][2] - raw["bbox_max"][2], 0.28 * r)

    def test_gnarliness_and_force(self):
        straight = eval_json("t = branch(seed=11, depth=3, h=2.0, r=0.14, roots=0, gnarliness=0.0, force=(0,0,0))")["t"]
        gnarly = eval_json("t = branch(seed=11, depth=3, h=2.0, r=0.14, roots=0, gnarliness=1.4, force=(0,0,0))")["t"]
        wind_pos = eval_json("t = branch(seed=11, depth=3, h=2.0, r=0.14, roots=0, gnarliness=0.3, force=(2.0,0,0))")["t"]
        wind_neg = eval_json("t = branch(seed=11, depth=3, h=2.0, r=0.14, roots=0, gnarliness=0.3, force=(-2.0,0,0))")["t"]
        for m in (straight, gnarly, wind_pos, wind_neg):
            self.assertTrue(m["watertight"])
        self.assertNotEqual(straight["bbox_max"], gnarly["bbox_max"])
        # Force along +X vs -X shifts crown X midpoint significantly
        mid_pos = 0.5 * (wind_pos["bbox_min"][0] + wind_pos["bbox_max"][0])
        mid_neg = 0.5 * (wind_neg["bbox_min"][0] + wind_neg["bbox_max"][0])
        self.assertGreater(mid_pos - mid_neg, 0.8)

    def test_glb_continuous_uvs_and_pbr_bark_reuse(self):
        with TemporaryDirectory() as d:
            p_raw = Path(d) / "raw.glb"
            p_bark = Path(d) / "bark.glb"
            src_raw = 't = branch(seed=17, depth=4, h=2.0, r=0.15, forks=2, segs=8, roots=5, flare=0.6, gnarliness=0.4, z0=0)'
            src_bark = src_raw + ' | pbr_tex("bark", res=128, scale=2, seed=11)'
            r1 = run(src_raw, "--json", "--out", str(p_raw))
            r2 = run(src_bark, "--json", "--out", str(p_bark))
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertTrue(json.loads(r1.stdout)["parts"]["t"]["watertight"])
            self.assertTrue(json.loads(r2.stdout)["parts"]["t"]["watertight"])

            doc1, bin1 = parse_glb(p_raw.read_bytes())
            doc2, bin2 = parse_glb(p_bark.read_bytes())
            uv1 = read_texcoord0(doc1, bin1)
            uv2 = read_texcoord0(doc2, bin2)
            self.assertGreater(len(uv1), 500)
            self.assertEqual(len(uv1), len(uv2))
            for (u, v) in uv1:
                self.assertTrue(math.isfinite(u) and math.isfinite(v))
                self.assertGreaterEqual(u, -1e-4)
                self.assertLessEqual(u, 1.55)
            vs = [v for _, v in uv1]
            # Arc-length V grows continuously well past 1.0 along trunk + branches
            self.assertGreater(max(vs) - min(vs), 2.0)
            # pbr_tex("bark") reuses branch() UVs verbatim without re-unwrapping
            max_diff = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(uv1, uv2))
            self.assertLess(max_diff, 1e-5)
            # Bark material embeds baseColor, roughness, and normal maps
            mat = doc2["materials"][0]
            self.assertIn("baseColorTexture", mat["pbrMetallicRoughness"])
            self.assertIn("metallicRoughnessTexture", mat["pbrMetallicRoughness"])
            self.assertIn("normalTexture", mat)

    def test_rejects_invalid_v2_params(self):
        bad_cases = [
            "branch(flare=-0.01)",
            "branch(flare=2.01)",
            "branch(flare=exp(1000))",
            "branch(gnarliness=-0.01)",
            "branch(gnarliness=2.01)",
            "branch(gnarliness=sqrt(-1))",
            "branch(force=(4, 4, 0))",
            "branch(force=(exp(1000), 0, 0))",
            "branch(force=(0, sqrt(-1), 0))",
            'branch(force="bad")',
        ]
        for expr in bad_cases:
            with self.subTest(expr=expr):
                r = run(f"t = {expr}")
                self.assertNotEqual(r.returncode, 0, f"expected failure for {expr}")

    def test_fixture_200_winter_oak(self):
        self.assertTrue(CASE_200.exists())
        r = subprocess.run([BOB, "eval", "--json", str(CASE_200)], text=True, capture_output=True, timeout=90)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["ok"])
        oak = rep["parts"]["oak"]
        self.assertTrue(oak["watertight"])
        self.assertGreater(oak["faces"], 2000)
        self.assertAlmostEqual(oak["bbox_min"][2], 0.0, delta=1e-3)
        self.assertGreater(oak["bbox_max"][2], 3.5)


if __name__ == "__main__":
    unittest.main()
