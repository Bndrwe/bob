"""Foliage AAA tests: canopy_normals, Inner AO, wind_weights COLOR_0 GLB, composition, and 8-angle impostor baker."""
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_198 = Path(__file__).resolve().parent / "cases" / "198_foliage_aaa.pipe"
BAKE_TOOL = ROOT / "tools" / "foliage" / "bake_impostor.py"

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba


def parse_glb(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen = struct.unpack_from("<I", raw, off)[0]
    bin_ = raw[off + 8 : off + 8 + blen]
    return doc, bin_


def read_accessor(doc, bin_, idx):
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    comp = {5121: (1, "B"), 5123: (2, "H"), 5125: (4, "I"), 5126: (4, "f")}[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    vals = struct.unpack_from(f"<{acc['count'] * ncomp}{comp[1]}", bin_, start)
    if ncomp == 1:
        return list(vals)
    return [vals[i : i + ncomp] for i in range(0, len(vals), ncomp)]


def _yup(v):
    return (v[0], v[2], -v[1])


def _norm3(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-12 else (0.0, 1.0, 0.0)


class FoliageTests(unittest.TestCase):
    def run_bob(self, *args, script=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def export_glb(self, script: str, tmp: Path, name: str = "out.glb", scene: bool = False):
        out = tmp / name
        flags = ["--scene"] if scene else []
        res = self.run_bob("eval", *flags, "--out", str(out), "-", script=script)
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
        errs, _ = check_glb(str(out))
        self.assertEqual(errs, [], f"{name}: {errs}")
        return parse_glb(out.read_bytes())

    def test_canopy_normals_and_inner_ao(self):
        # Box subdivided/displaced so geometric normals differ from spherical outward normals,
        # plus an inner/outer vertex spread for Inner AO verification.
        script = """
c = join([box(1.0, 1.0, 1.0), box(0.3, 0.3, 0.3)]) | canopy_normals(center=(0,0,0), blend=1.0)
"""
        with tempfile.TemporaryDirectory() as td:
            doc, bin_ = self.export_glb(script, Path(td))
            pr = doc["meshes"][0]["primitives"][0]
            attrs = pr["attributes"]
            self.assertIn("COLOR_0", attrs)
            c_acc = doc["accessors"][attrs["COLOR_0"]]
            c_bv = doc["bufferViews"][c_acc["bufferView"]]
            self.assertEqual(c_acc["componentType"], 5121)
            self.assertEqual(c_acc["type"], "VEC4")
            self.assertTrue(c_acc.get("normalized", False))
            self.assertEqual(c_bv.get("target"), 34962)

            pos = read_accessor(doc, bin_, attrs["POSITION"])
            nrm = read_accessor(doc, bin_, attrs["NORMAL"])
            col = read_accessor(doc, bin_, attrs["COLOR_0"])
            self.assertEqual(len(pos), len(nrm))
            self.assertEqual(len(pos), len(col))

            # Every normal matches (v - center).norm() in Y-up glTF space when blend=1.0.
            dists = [math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2) for p in pos]
            r_max = max(dists)
            for p, n, c, d in zip(pos, nrm, col, dists):
                exp_n = _norm3(p)
                dot = exp_n[0] * n[0] + exp_n[1] * n[1] + exp_n[2] * n[2]
                self.assertGreater(dot, 0.999, f"normal mismatch at {p}: got {n}, exp {exp_n}")
                # RGB defaults to 255 when no prior vcol; A is Inner AO = 0.2 + 0.8 * d / r_max.
                self.assertEqual(c[:3], (255, 255, 255))
                exp_a = round((0.2 + 0.8 * (d / r_max)) * 255.0)
                self.assertLessEqual(abs(c[3] - exp_a), 2, f"AO mismatch at d={d}: got {c[3]}, exp {exp_a}")

            # Inner box vertices must have strictly lower AO than outer box vertices.
            inner_a = [c[3] for c, d in zip(col, dists) if d < 0.4]
            outer_a = [c[3] for c, d in zip(col, dists) if d > 0.7]
            self.assertTrue(inner_a and outer_a)
            self.assertLess(max(inner_a), min(outer_a))

    def test_transform_rotates_custom_normals(self):
        script = """
a = box(1, 1, 1) | canopy_normals(center=(0,0,-2), blend=1.0) | rot(0, 0, 90)
"""
        with tempfile.TemporaryDirectory() as td:
            doc, bin_ = self.export_glb(script, Path(td))
            pr = doc["meshes"][0]["primitives"][0]
            pos = read_accessor(doc, bin_, pr["attributes"]["POSITION"])
            nrm = read_accessor(doc, bin_, pr["attributes"]["NORMAL"])
            # Center (0,0,-2) in Z-up stays (0,0,-2) after rot_z(90) -> (0,-2,0) in Y-up glTF.
            cy = _yup((0.0, 0.0, -2.0))
            for p, n in zip(pos, nrm):
                exp_n = _norm3((p[0] - cy[0], p[1] - cy[1], p[2] - cy[2]))
                dot = exp_n[0] * n[0] + exp_n[1] * n[1] + exp_n[2] * n[2]
                self.assertGreater(dot, 0.999)

    def test_wind_weights_channels_and_composition(self):
        script_a = """
p = cyl(0.5, 4.0, segs=16, z0=0) | subdivide(levels=1, smooth=false)
  | canopy_normals(center=(0,0,2.5), blend=0.85)
  | wind_weights(trunk_h=1.0, sway=1.0, flutter=1.0, seed=7)
"""
        script_b = """
p = cyl(0.5, 4.0, segs=16, z0=0) | subdivide(levels=1, smooth=false)
  | wind_weights(trunk_h=1.0, sway=1.0, flutter=1.0, seed=7)
  | canopy_normals(center=(0,0,2.5), blend=0.85)
"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            doc_a, bin_a = self.export_glb(script_a, tmp, "a.glb")
            doc_b, bin_b = self.export_glb(script_b, tmp, "b.glb")
            pr_a = doc_a["meshes"][0]["primitives"][0]
            pr_b = doc_b["meshes"][0]["primitives"][0]

            pos_a = read_accessor(doc_a, bin_a, pr_a["attributes"]["POSITION"])
            nrm_a = read_accessor(doc_a, bin_a, pr_a["attributes"]["NORMAL"])
            col_a = read_accessor(doc_a, bin_a, pr_a["attributes"]["COLOR_0"])
            col_b = read_accessor(doc_b, bin_b, pr_b["attributes"]["COLOR_0"])
            nrm_b = read_accessor(doc_b, bin_b, pr_b["attributes"]["NORMAL"])

            # Both compositional orders produce identical normals & RGBA vertex colors.
            self.assertEqual(col_a, col_b)
            self.assertEqual(len(nrm_a), len(nrm_b))

            # In glTF Y-up, Bob's Z is pos[1]. Rigid below trunk_h=1.0 -> R == 0; top -> R == 255.
            low_r = [c[0] for p, c in zip(pos_a, col_a) if p[1] <= 1.0 + 1e-4]
            top_r = [c[0] for p, c in zip(pos_a, col_a) if p[1] >= 3.99]
            self.assertTrue(low_r and top_r)
            self.assertEqual(max(low_r), 0)
            self.assertEqual(min(top_r), 255)

            # Radial sway G: center cap vertices near 0, rim vertices near 255.
            center_g = [c[1] for p, c in zip(pos_a, col_a) if math.hypot(p[0], p[2]) < 0.05]
            rim_g = [c[1] for p, c in zip(pos_a, col_a) if math.hypot(p[0], p[2]) > 0.45]
            self.assertTrue(center_g and rim_g)
            self.assertLessEqual(max(center_g), 2)
            self.assertGreaterEqual(min(rim_g), 250)

            # Leaf phase B varies across vertices; Inner AO A varies with distance to (0,0,2.5).
            b_vals = {c[2] for c in col_a}
            a_vals = {c[3] for c in col_a}
            self.assertGreater(len(b_vals), 10)
            self.assertGreater(len(a_vals), 5)
            self.assertGreaterEqual(min(a_vals), 50)
            self.assertLessEqual(max(a_vals), 255)

    def test_vcolor_stub_preserved_and_arg_validation(self):
        res = self.run_bob("eval", "--json", "-", script="p = box(1) | vcolor()\n")
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = json.loads(res.stdout)
        self.assertTrue(doc["ok"])
        self.assertTrue(any("vcolor" in w for w in doc.get("warnings", [])))

        for bad in (
            "p = box(1) | canopy_normals(blend=1.5)\n",
            "p = box(1) | canopy_normals(blend=-0.1)\n",
            "p = box(1) | canopy_normals(center=\"bad\")\n",
            "p = box(1) | wind_weights(sway=-1)\n",
            "p = box(1) | wind_weights(trunk_h=-0.5)\n",
        ):
            r = self.run_bob("eval", "--json", "-", script=bad)
            self.assertNotEqual(r.returncode, 0, f"expected failure for {bad!r}")

    def test_case_198_watertight_glb_and_impostor_baker(self):
        # 1) Case 198 evaluates WT=ok on all parts.
        res = self.run_bob("eval", "--json", str(CASE_198))
        self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
        doc = json.loads(res.stdout)
        self.assertTrue(doc["ok"])
        self.assertIn("trunk", doc["parts"])
        self.assertIn("canopy", doc["parts"])
        for pname, info in doc["parts"].items():
            self.assertTrue(info["watertight"], f"{pname} not watertight: {info}")

        # 2) GLB export passes check_glb with COLOR_0 on canopy and trunk.
        run_dir = Path("/tmp/bob-runs/onda-7/test-foliage")
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            glb_path = run_dir / "foliage_198.glb"
            r_glb = self.run_bob("eval", "--scene", "--out", str(glb_path), str(CASE_198))
            self.assertEqual(r_glb.returncode, 0, r_glb.stderr or r_glb.stdout)
            errs, _ = check_glb(str(glb_path))
            self.assertEqual(errs, [], f"198 GLB errors: {errs}")
            gdoc, _ = parse_glb(glb_path.read_bytes())
            for mesh in gdoc["meshes"]:
                attrs = mesh["primitives"][0]["attributes"]
                self.assertIn("COLOR_0", attrs, f"mesh {mesh['name']} missing COLOR_0")
                acc = gdoc["accessors"][attrs["COLOR_0"]]
                self.assertEqual((acc["componentType"], acc["type"], acc.get("normalized")), (5121, "VEC4", True))

            # 3) 8-angle impostor baker produces valid RGBA atlas PNG + metadata JSON.
            atlas_png = run_dir / "impostor_atlas.png"
            atlas_json = run_dir / "impostor_atlas.json"
            r_bake = subprocess.run(
                [
                    sys.executable, str(BAKE_TOOL), str(CASE_198),
                    "--out", str(atlas_png), "--meta", str(atlas_json),
                    "--bob", str(BOB), "--frame-size", "64", "--angles", "8", "--spp", "4",
                ],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(r_bake.returncode, 0, r_bake.stderr or r_bake.stdout)
            self.assertTrue(atlas_png.is_file())
            self.assertTrue(atlas_json.is_file())

            meta = json.loads(atlas_json.read_text(encoding="utf-8"))
            self.assertEqual(meta["frame_count"], 8)
            self.assertEqual(meta["size"], [256, 128])
            self.assertEqual(len(meta["frames"]), 8)
            self.assertIn("bbox", meta)
            self.assertEqual(len(meta["bbox"]["min"]), 3)
            self.assertEqual(len(meta["bbox"]["max"]), 3)

            w, h, rgba = read_png_rgba(atlas_png.read_bytes())
            self.assertEqual((w, h), (256, 128))
            alphas = rgba[3::4]
            opaque = sum(1 for a in alphas if a > 200)
            transparent = sum(1 for a in alphas if a == 0)
            self.assertGreater(opaque, 200, "atlas has no opaque foliage pixels")
            self.assertGreater(transparent, 200, "atlas has no transparent background pixels")
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
