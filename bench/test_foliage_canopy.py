"""Foliage Etapa 3 tests: canopy_cards() rooting, 3D curvature, lockstep UVs, host retention,
Inner AO in CPU & Metal RT, thin-sheet backlit translucency in CPU & Metal RT, and 201_oak_canopy_real.pipe."""
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_201 = Path(__file__).resolve().parent / "cases" / "201_oak_canopy_real.pipe"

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


def mean_rgb(img_bytes: bytes, x0: int, y0: int, x1: int, y1: int):
    w, h, px = read_png_rgba(img_bytes)
    r = g = b = n = 0
    for y in range(max(0, y0), min(h, y1)):
        for x in range(max(0, x0), min(w, x1)):
            off = (y * w + x) * 4
            r += px[off]
            g += px[off + 1]
            b += px[off + 2]
            n += 1
    return (r / n, g / n, b / n) if n else (0.0, 0.0, 0.0)


class FoliageCanopyTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd,
            timeout=120,
        )

    def test_canopy_cards_host_visible_rooting_uvs_and_transform(self):
        # Host tree stays visible without --scene (unuse(mark)), tips survive move/rot/smooth/pbr_tex,
        # cards have 8 tris/card, 3D curvature, and lockstep [0,1]^2 UVs reused by pbr_tex("sprig").
        script = """
tree = branch(seed=5, depth=2, h=1.8, r=0.12, forks=2, segs=8, roots=0, z0=0)
  | move(1.5, -0.5, 0.0) | rot(0, 0, 30) | smooth(50) | pbr_tex("bark", res=64, scale=2, seed=3)
leaves = tree | canopy_cards(cards=4, size=0.75, spread=0.6, curve=0.2, droop=0.15, seed=7)
  | pbr_tex("sprig", res=64, seed=9)
"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            glb = tmp / "tree_canopy.glb"
            # Without --scene, BOTH tree and leaves must be exported because canopy_cards unuses host.
            res = self.run_bob("eval", "--json", "--out", str(glb), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
            rep = json.loads(res.stdout)
            self.assertTrue(rep["ok"])
            self.assertIn("tree", rep["parts"])
            self.assertIn("leaves", rep["parts"])
            self.assertTrue(rep["parts"]["tree"]["watertight"])
            # depth=2, forks=2 -> lvl 1 (2 tips) + lvl 2 (4 tips) = 6 tips * 4 cards * 8 tris = 192 faces.
            self.assertEqual(rep["parts"]["leaves"]["faces"], 192)
            # Canopy bbox must stay close to shifted tree (rooting transformed along with move(1.5,-0.5,0)).
            tb_lo, tb_hi = rep["parts"]["tree"]["bbox_min"], rep["parts"]["tree"]["bbox_max"]
            lb_lo, lb_hi = rep["parts"]["leaves"]["bbox_min"], rep["parts"]["leaves"]["bbox_max"]
            self.assertGreater(lb_lo[0], tb_lo[0] - 1.2)
            self.assertLess(lb_hi[0], tb_hi[0] + 1.2)
            self.assertGreater(lb_lo[2], 1.0)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"GLB errors: {errs}")
            doc, bin_ = parse_glb(glb.read_bytes())
            # Find leaves mesh and verify per-card [0,1]^2 UVs exist and match exact 0.0 / 0.5 / 1.0 grid.
            leaf_mesh = [m for m in doc["meshes"] if m["name"] == "leaves"][0]
            attrs = leaf_mesh["primitives"][0]["attributes"]
            self.assertIn("TEXCOORD_0", attrs)
            uvs = read_accessor(doc, bin_, attrs["TEXCOORD_0"])
            self.assertGreaterEqual(len(uvs), 24 * 9)
            u_vals = {round(u, 3) for u, _ in uvs}
            v_vals = {round(v, 3) for _, v in uvs}
            self.assertEqual(u_vals, {0.0, 0.5, 1.0})
            self.assertEqual(v_vals, {0.0, 0.5, 1.0})

    def test_min_level_filter_and_validation(self):
        r_all = self.run_bob(
            "eval", "--json", "-",
            script="t = branch(seed=5, depth=3, forks=2, roots=0)\nc = t | canopy_cards(cards=2, size=0.6)\n",
        )
        r_top = self.run_bob(
            "eval", "--json", "-",
            script="t = branch(seed=5, depth=3, forks=2, roots=0)\nc = t | canopy_cards(cards=2, size=0.6, min_level=3)\n",
        )
        self.assertEqual(r_all.returncode, 0, r_all.stderr)
        self.assertEqual(r_top.returncode, 0, r_top.stderr)
        f_all = json.loads(r_all.stdout)["parts"]["c"]["faces"]
        f_top = json.loads(r_top.stdout)["parts"]["c"]["faces"]
        # depth=3, forks=2 -> lvl 2 (4 tips) + lvl 3 (8 tips) = 12 tips vs 8 tips.
        self.assertEqual(f_all, 12 * 2 * 8)
        self.assertEqual(f_top, 8 * 2 * 8)

        # Clean errors for missing tips and invalid parameters.
        bad_scripts = [
            "c = box(1) | canopy_cards()\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(cards=0)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(cards=7)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(size=0)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(min_level=9)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(spread=-0.1)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(curve=2.0)\n",
            "t = branch(seed=1, depth=2, forks=2)\nc = t | canopy_cards(droop=sqrt(-1))\n",
        ]
        for bad in bad_scripts:
            r = self.run_bob("eval", "--json", "-", script=bad)
            self.assertNotEqual(r.returncode, 0, f"expected failure for: {bad!r}")

    def test_inner_ao_and_thin_sheet_translucency_cpu_and_metal(self):
        # 1) Inner AO: concentric cards with canopy_normals(center=(0,0,0)) -> inner box has AO ~0.28,
        #    outer panel at x=1.2 has AO ~1.0; under uniform ambient sky, outer must be visibly brighter.
        ao_script = """
inner = box(0.7, 0.1, 0.7, at=(-0.6, 0, 0)) | subdivide(levels=2, smooth=false)
outer = box(0.7, 0.1, 0.7, at=(0.7, 0, 0)) | subdivide(levels=2, smooth=false)
both = join([inner, outer]) | canopy_normals(center=(-0.6, 0, 0), blend=0.0) | mat(color=(0.7, 0.7, 0.7), roughness=1.0)
world(color=(0.9, 0.9, 0.9))
camera((0.05, -3.5, 0), (0.05, 0, 0), fov=35)
render(size=(96, 64), spp=8, ground=false, denoise=false, bloom=0)
"""
        # 2) Thin-sheet backlit translucency: sun shines strictly from behind a single-layer thin quad
        #    (+Y -> -Y), camera looks at the shadowed front side from -Y. With double_sided=true +
        #    subsurface=0.42 + sss_color=(0.48, 0.82, 0.16), the card glows warm green; with subsurface=0, dark.
        trans_on = """
card = load("quad.obj") | mat(color=(0.18, 0.35, 0.10), roughness=0.8, double_sided=true, subsurface=0.42, sss_color=(0.48, 0.82, 0.16))
world(color=(0.0, 0.0, 0.0))
sun((0, -1, 0), strength=5.0)
camera((0, -3.2, 0), (0, 0, 0), fov=34)
render(size=(64, 64), spp=8, ground=false, denoise=false, bloom=0)
"""
        trans_off = """
card = load("quad.obj") | mat(color=(0.18, 0.35, 0.10), roughness=0.8, double_sided=true, subsurface=0.0)
world(color=(0.0, 0.0, 0.0))
sun((0, -1, 0), strength=5.0)
camera((0, -3.2, 0), (0, 0, 0), fov=34)
render(size=(64, 64), spp=8, ground=false, denoise=false, bloom=0)
"""
        backends = [["--cpu"], ["--gpu"]] if BOB.name.endswith("-metal") else [["--cpu"]]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "quad.obj").write_text(
                "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\n"
                "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                "f 1/1 2/2 3/3 4/4\n",
                encoding="utf-8",
            )
            ao_means = {}
            tr_means = {}
            for extra in backends:
                tag = "cpu" if extra == ["--cpu"] else "metal"
                p_ao = tmp / f"ao_{tag}.png"
                r1 = self.run_bob("eval", *extra, "--render", str(p_ao), "-", script=ao_script)
                self.assertEqual(r1.returncode, 0, f"{tag} ao: {r1.stderr}")
                left = mean_rgb(p_ao.read_bytes(), 18, 22, 34, 42)
                right = mean_rgb(p_ao.read_bytes(), 62, 22, 78, 42)
                self.assertGreater(right[1], left[1] * 1.45, f"{tag} AO failed: left={left} right={right}")
                ao_means[tag] = (left, right)

                p_on = tmp / f"tr_on_{tag}.png"
                p_off = tmp / f"tr_off_{tag}.png"
                r2 = self.run_bob("eval", *extra, "--render", str(p_on), "-", script=trans_on, cwd=tmp)
                r3 = self.run_bob("eval", *extra, "--render", str(p_off), "-", script=trans_off, cwd=tmp)
                self.assertEqual(r2.returncode, 0, f"{tag} trans_on: {r2.stderr}")
                self.assertEqual(r3.returncode, 0, f"{tag} trans_off: {r3.stderr}")
                on_c = mean_rgb(p_on.read_bytes(), 20, 20, 44, 44)
                off_c = mean_rgb(p_off.read_bytes(), 20, 20, 44, 44)
                self.assertLess(max(off_c), 8.0, f"{tag} trans_off unexpectedly bright: {off_c}")
                self.assertGreater(on_c[1], 110.0, f"{tag} trans_on not backlit green: {on_c}")
                self.assertGreater(on_c[1], on_c[2] + 50.0, f"{tag} trans_on tint wrong: {on_c}")
                tr_means[tag] = on_c

            if "cpu" in tr_means and "metal" in tr_means:
                for ch in range(3):
                    self.assertLess(abs(tr_means["cpu"][ch] - tr_means["metal"][ch]), 6.0, f"CPU/Metal trans mismatch: {tr_means}")
                    self.assertLess(abs(ao_means["cpu"][0][ch] - ao_means["metal"][0][ch]), 6.0, f"CPU/Metal AO inner mismatch: {ao_means}")
                    self.assertLess(abs(ao_means["cpu"][1][ch] - ao_means["metal"][1][ch]), 6.0, f"CPU/Metal AO outer mismatch: {ao_means}")

    def test_case_201_oak_canopy_glb_and_usdz(self):
        self.assertTrue(CASE_201.exists())
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            glb = tmp / "oak_canopy.glb"
            usdz = tmp / "oak_canopy.usdz"
            res = self.run_bob(
                "eval", "--scene", "--json",
                "--out", str(glb), "--out", str(usdz),
                str(CASE_201),
            )
            self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
            rep = json.loads(res.stdout)
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["parts"]["oak"]["watertight"])
            self.assertGreater(rep["parts"]["canopy"]["faces"], 2000)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"201 GLB errors: {errs}")
            doc, _ = parse_glb(glb.read_bytes())
            by_name = {m["name"]: m for m in doc["meshes"]}
            self.assertIn("oak", by_name)
            self.assertIn("canopy", by_name)
            c_attrs = by_name["canopy"]["primitives"][0]["attributes"]
            self.assertIn("TEXCOORD_0", c_attrs)
            self.assertIn("COLOR_0", c_attrs)
            masked = [m for m in doc["materials"] if m.get("alphaMode") == "MASK"]
            self.assertEqual(len(masked), 1)
            self.assertTrue(masked[0].get("doubleSided", False))

            with zipfile.ZipFile(io.BytesIO(usdz.read_bytes())) as zf:
                self.assertIsNone(zf.testzip())
                usda = zf.read("model.usda").decode("utf-8")
            self.assertIn("uniform bool doubleSided = 1", usda)
            self.assertIn("float inputs:opacityThreshold=0.5", usda)


if __name__ == "__main__":
    unittest.main()
