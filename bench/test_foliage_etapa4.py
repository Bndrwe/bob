"""Foliage Etapa 4 tests: adaptive PNG + Dynamic Huffman + grayscale ct=0 MR, --compact
KHR_mesh_quantization, grass_patch() 0KB 3D grass, pbr_tex('needles'), 0B-ABI vertex-RGB
CPU/Metal parity (untinted textured wind_weights), stdlib/foliage_aaa.pipe, and 202 biome."""
import io
import json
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
CASE_202 = Path(__file__).resolve().parent / "cases" / "202_foliage_biome_3species.pipe"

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
    comp = {5120: (1, "b"), 5121: (1, "B"), 5122: (2, "h"), 5123: (2, "H"), 5125: (4, "I"), 5126: (4, "f")}[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", comp[0] * ncomp)
    unpack = struct.Struct(f"<{ncomp}{comp[1]}").unpack_from
    rows = [unpack(bin_, start + i * stride) for i in range(acc["count"])]
    return [r[0] for r in rows] if ncomp == 1 else rows


def png_ihdr(png_bytes: bytes):
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, bd, ct = struct.unpack_from(">IIBB", png_bytes, 16)
    return w, h, bd, ct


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


class FoliageEtapa4Tests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd or ROOT,
            timeout=180,
        )

    def test_grass_patch_geometry_vcol_0kb_and_validation(self):
        script = """
g = grass_patch(w=2.0, d=2.0, blades=120, h=0.25, width=0.02, bend=0.35, clump=0.6, seed=7)
"""
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "grass.glb"
            r = self.run_bob("eval", "--json", "--out", str(glb), "-", script=script)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["parts"]["g"]["faces"], 120 * 18)
            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"grass GLB errors: {errs}")
            doc, bin_ = parse_glb(glb.read_bytes())
            self.assertEqual(doc.get("images", []), [], "grass_patch must be 0KB texture")
            self.assertTrue(doc["materials"][0].get("doubleSided", False))
            pr = doc["meshes"][0]["primitives"][0]
            self.assertNotIn("TEXCOORD_0", pr["attributes"])
            self.assertIn("COLOR_0", pr["attributes"])
            pos = read_accessor(doc, bin_, pr["attributes"]["POSITION"])
            col = read_accessor(doc, bin_, pr["attributes"]["COLOR_0"])
            # Root vertices (y ~= 0 in glTF Y-up) have low AO (~64) and darker green than tips (y > 0.14).
            root_c = [c for p, c in zip(pos, col) if p[1] < 0.01]
            tip_c = [c for p, c in zip(pos, col) if p[1] > 0.14]
            self.assertTrue(root_c and tip_c)
            self.assertLess(sum(c[3] for c in root_c) / len(root_c), 80)
            self.assertGreater(sum(c[3] for c in tip_c) / len(tip_c), 200)
            self.assertEqual(max(c[3] for c in tip_c), 255)
            self.assertGreater(sum(c[1] for c in tip_c) / len(tip_c), sum(c[1] for c in root_c) / len(root_c) + 30)

        for bad in (
            "g = grass_patch(w=0)\n",
            "g = grass_patch(blades=0)\n",
            "g = grass_patch(blades=20001)\n",
            "g = grass_patch(clump=1.5)\n",
            "g = grass_patch(bend=-0.1)\n",
        ):
            r = self.run_bob("eval", "--json", "-", script=bad)
            self.assertNotEqual(r.returncode, 0, f"expected failure for: {bad!r}")

    def test_pbr_tex_needles_cutout_and_grayscale_mr(self):
        script = """
card = plane(1.0, 1.0) | pbr_tex("needles", res=128, seed=11)
"""
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "needles.glb"
            r = self.run_bob("eval", "--json", "--out", str(glb), "-", script=script)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"needles GLB errors: {errs}")
            doc, bin_ = parse_glb(glb.read_bytes())
            mat = doc["materials"][0]
            self.assertEqual(mat.get("alphaMode"), "MASK")
            self.assertAlmostEqual(mat.get("alphaCutoff", 0), 0.5, places=3)
            self.assertTrue(mat.get("doubleSided", False))
            # Check albedo has RGBA cutout (opaque needles + transparent bg) and MR is grayscale ct=0.
            pbr = mat["pbrMetallicRoughness"]
            alb_bv = doc["bufferViews"][doc["images"][doc["textures"][pbr["baseColorTexture"]["index"]]["source"]]["bufferView"]]
            mr_bv = doc["bufferViews"][doc["images"][doc["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]]["bufferView"]]
            alb_png = bin_[alb_bv["byteOffset"] : alb_bv["byteOffset"] + alb_bv["byteLength"]]
            mr_png = bin_[mr_bv["byteOffset"] : mr_bv["byteOffset"] + mr_bv["byteLength"]]
            self.assertEqual(png_ihdr(alb_png), (128, 128, 8, 6))
            self.assertEqual(png_ihdr(mr_png), (128, 128, 8, 0), "metallic=0 roughness PNG must be grayscale ct=0")
            w, h, rgba = read_png_rgba(alb_png)
            self.assertEqual((w, h), (128, 128))
            alphas = rgba[3::4]
            opaque = sum(1 for a in alphas if a >= 128)
            trans = sum(1 for a in alphas if a < 128)
            self.assertGreater(opaque, 1500, "needles albedo too empty")
            self.assertGreater(trans, 1500, "needles albedo has no cutout")

    def test_compact_khr_quantization_and_size_budgets(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plain_201 = tmp / "201_plain.glb"
            cmp_201 = tmp / "201_compact.glb"
            tan_201 = tmp / "201_compact_tan.glb"
            self.assertEqual(self.run_bob("eval", "--scene", "--out", str(plain_201), str(CASE_201)).returncode, 0)
            self.assertEqual(self.run_bob("eval", "--scene", "--compact", "--out", str(cmp_201), str(CASE_201)).returncode, 0)
            self.assertEqual(self.run_bob("eval", "--scene", "--compact", "--tangents", "--out", str(tan_201), str(CASE_201)).returncode, 0)
            for p in (plain_201, cmp_201, tan_201):
                errs, _ = check_glb(str(p))
                self.assertEqual(errs, [], f"{p.name}: {errs}")
            # Plain 201 drops vs 4.01MB baseline (adaptive PNG + DynHuffman + ct=0 MR),
            # and --compact cuts >40% further (~56% vs 4.01MB baseline, <1.85MB).
            self.assertLess(plain_201.stat().st_size, 3_500_000)
            self.assertLess(cmp_201.stat().st_size, 1_850_000)
            self.assertLess(cmp_201.stat().st_size, plain_201.stat().st_size * 0.60)

            doc, bin_ = parse_glb(tan_201.read_bytes())
            self.assertIn("KHR_mesh_quantization", doc.get("extensionsUsed", []))
            self.assertIn("KHR_mesh_quantization", doc.get("extensionsRequired", []))
            for mesh in doc["meshes"]:
                attrs = mesh["primitives"][0]["attributes"]
                p_acc = doc["accessors"][attrs["POSITION"]]
                n_acc = doc["accessors"][attrs["NORMAL"]]
                t_acc = doc["accessors"][attrs["TANGENT"]]
                self.assertEqual((p_acc["componentType"], p_acc["type"]), (5122, "VEC3"))
                self.assertEqual(doc["bufferViews"][p_acc["bufferView"]].get("byteStride"), 8)
                self.assertEqual((n_acc["componentType"], n_acc["type"], n_acc.get("normalized")), (5120, "VEC3", True))
                self.assertEqual(doc["bufferViews"][n_acc["bufferView"]].get("byteStride"), 4)
                self.assertEqual((t_acc["componentType"], t_acc["type"], t_acc.get("normalized")), (5120, "VEC4", True))
            # Compact textures capped <= 256px.
            for im in doc.get("images", []):
                bv = doc["bufferViews"][im["bufferView"]]
                w, h, _, _ = png_ihdr(bin_[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]])
                self.assertLessEqual(max(w, h), 256)

            # Single hero oak_tree --compact < 450 KB and single grass_bed --compact < 150 KB.
            hero_glb = tmp / "hero_oak.glb"
            grass_glb = tmp / "grass_bed.glb"
            r_h = self.run_bob(
                "eval", "--scene", "--compact", "--out", str(hero_glb), "-",
                script='include("stdlib/foliage_aaa.pipe")\n_t = oak_tree()\noak_w = _t[0]\noak_c = _t[1]\n',
            )
            r_g = self.run_bob(
                "eval", "--scene", "--compact", "--out", str(grass_glb), "-",
                script='include("stdlib/foliage_aaa.pipe")\ngrass = grass_bed()\n',
            )
            self.assertEqual(r_h.returncode, 0, r_h.stderr)
            self.assertEqual(r_g.returncode, 0, r_g.stderr)
            self.assertEqual(check_glb(str(hero_glb))[0], [])
            self.assertEqual(check_glb(str(grass_glb))[0], [])
            self.assertLess(hero_glb.stat().st_size, 450_000, f"hero oak too big: {hero_glb.stat().st_size} B")
            self.assertLess(grass_glb.stat().st_size, 150_000, f"grass_bed too big: {grass_glb.stat().st_size} B")

    def test_vertex_rgb_cpu_metal_parity_and_untinted_textured_wind(self):
        # 1) Untextured grass_patch renders rich green via 0B-ABI vertex-RGB on BOTH CPU and Metal.
        grass_sc = """
g = grass_patch(w=1.2, d=1.2, blades=450, h=0.45, width=0.045, bend=0.22, clump=0.3, c_root=(0.06,0.22,0.03), c_tip=(0.24,0.68,0.08), seed=5)
world(color=(0.85, 0.85, 0.85))
camera((0, -2.0, 0.55), (0, 0, 0.22), fov=36)
render(size=(96, 64), spp=8, ground=false, denoise=false, bloom=0)
"""
        # 2) Textured sprig card with wind_weights(sway=1, trunk_h=0) sets high R in vcol, but MUST stay green (NOT red!).
        wind_sc = """
card = plane(1.6, 1.6) | rot(90, 0, 0) | pbr_tex("sprig", res=128, seed=7, c1=(0.15, 0.58, 0.12), c2=(0.08, 0.35, 0.06))
  | wind_weights(trunk_h=0, sway=1.0, flutter=0.0, seed=1)
world(color=(0.85, 0.85, 0.85))
camera((0, -2.6, 0), (0, 0, 0), fov=36)
render(size=(64, 64), spp=8, ground=false, denoise=false, bloom=0)
"""
        backends = [["--cpu"], ["--gpu"]] if BOB.name.endswith("-metal") else [["--cpu"]]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            g_means = {}
            for extra in backends:
                tag = "cpu" if extra == ["--cpu"] else "metal"
                gp = tmp / f"grass_{tag}.png"
                wp = tmp / f"wind_{tag}.png"
                r1 = self.run_bob("eval", *extra, "--render", str(gp), "-", script=grass_sc)
                r2 = self.run_bob("eval", *extra, "--render", str(wp), "-", script=wind_sc)
                self.assertEqual(r1.returncode, 0, f"{tag} grass: {r1.stderr}")
                self.assertEqual(r2.returncode, 0, f"{tag} wind: {r2.stderr}")
                gc = mean_rgb(gp.read_bytes(), 26, 20, 70, 46)
                self.assertGreater(gc[1], gc[0] * 1.8, f"{tag} grass not green via vcol: {gc}")
                self.assertGreater(gc[1], gc[2] * 2.5, f"{tag} grass not green via vcol: {gc}")
                g_means[tag] = gc
                wc = mean_rgb(wp.read_bytes(), 16, 16, 48, 48)
                self.assertGreater(wc[1], wc[0] + 5.0, f"{tag} textured sprig tinted by wind_weights RGB: {wc}")
            if "cpu" in g_means and "metal" in g_means:
                for ch in range(3):
                    self.assertLess(abs(g_means["cpu"][ch] - g_means["metal"][ch]), 10.0, f"CPU/Metal vcol mismatch: {g_means}")

    def test_stdlib_zero_parts_and_case_202_biome(self):
        r_lib = self.run_bob("eval", "--json", "-", script='include("stdlib/foliage_aaa.pipe")\n')
        self.assertEqual(r_lib.returncode, 0, r_lib.stderr)
        self.assertEqual(json.loads(r_lib.stdout)["parts"], {}, "stdlib/foliage_aaa.pipe must emit 0 top-level parts")

        self.assertTrue(CASE_202.exists())
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            glb = tmp / "202_compact.glb"
            usdz = tmp / "202.usdz"
            r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), "--out", str(usdz), str(CASE_202))
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            for wood in ("oak_wood", "pine_wood", "shrub_wood"):
                self.assertIn(wood, rep["parts"])
                self.assertTrue(rep["parts"][wood]["watertight"], f"{wood} not watertight")
            for foliage in ("oak_leaves", "pine_leaves", "shrub_leaves", "grass_center", "grass_pine", "grass_oak"):
                self.assertIn(foliage, rep["parts"])
                self.assertGreater(rep["parts"][foliage]["faces"], 500)
            self.assertEqual(check_glb(str(glb))[0], [])
            with zipfile.ZipFile(io.BytesIO(usdz.read_bytes())) as zf:
                self.assertIsNone(zf.testzip())


if __name__ == "__main__":
    unittest.main()
