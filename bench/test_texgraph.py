"""Compositional PBR texture graph (`pbr_graph`) tests: stdlib 0-part check, 4 distinct organic
renders, seed determinism/variance, feather RGBA cutout + coverage mips, grayscale ct=0 MR,
--compact GLB validation, 64B-aligned USDZ, invalid DSL/bounds rejection, <50ms 256^2 bake,
and disk-texture coexistence."""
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
import zlib

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_203 = Path(__file__).resolve().parent / "cases" / "203_texgraph_materials.pipe"

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba


def parse_glb(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen = struct.unpack_from("<I", raw, off)[0]
    bin_ = raw[off + 8 : off + 8 + blen]
    return doc, bin_


def png_ihdr(data: bytes):
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "not a PNG"
    w, h, bd, ct = struct.unpack_from(">IIBB", data, 16)
    return w, h, bd, ct


def make_solid_png(w: int, h: int, rgb):
    rows = bytearray()
    row = bytes(rgb) * w
    for _ in range(h):
        rows.append(0)
        rows.extend(row)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


class TexgraphTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd or ROOT,
            timeout=120,
        )

    def test_stdlib_zero_parts(self):
        r = self.run_bob("eval", "--json", "-", script='include("stdlib/materials/organic_pbr.pipe")\n')
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["parts"], {}, "stdlib/materials/organic_pbr.pipe must emit 0 top-level parts")

    def test_showcase_compact_glb_usdz_and_feather_cutout_ct0_mr(self):
        self.assertTrue(CASE_203.exists())
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out_glb = tmp / "203_compact.glb"
            out_usdz = tmp / "203.usdz"
            r = self.run_bob(
                "eval", "--scene", "--compact", "--json",
                "--out", str(out_glb), "--out", str(out_usdz),
                str(CASE_203),
            )
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            self.assertEqual(set(rep["parts"].keys()), {"feather_card", "leg_scales_cyl", "comb_skin_orb", "moss_rock_orb"})
            for solid in ("leg_scales_cyl", "comb_skin_orb", "moss_rock_orb"):
                self.assertTrue(rep["parts"][solid]["watertight"], f"{solid} not watertight")

            errs, _ = check_glb(str(out_glb))
            self.assertEqual(errs, [], f"compact GLB errors: {errs}")
            doc, bin_ = parse_glb(out_glb.read_bytes())
            self.assertEqual(len(doc["materials"]), 4)
            self.assertGreaterEqual(len(doc.get("images", [])), 12)

            mask_mats = 0
            for mat in doc["materials"]:
                pbr = mat["pbrMetallicRoughness"]
                self.assertIn("baseColorTexture", pbr)
                self.assertIn("metallicRoughnessTexture", pbr)
                self.assertIn("normalTexture", mat)
                alb_bv = doc["bufferViews"][doc["images"][doc["textures"][pbr["baseColorTexture"]["index"]]["source"]]["bufferView"]]
                mr_bv = doc["bufferViews"][doc["images"][doc["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]]["bufferView"]]
                alb_png = bin_[alb_bv.get("byteOffset", 0) : alb_bv.get("byteOffset", 0) + alb_bv["byteLength"]]
                mr_png = bin_[mr_bv.get("byteOffset", 0) : mr_bv.get("byteOffset", 0) + mr_bv["byteLength"]]
                self.assertEqual(png_ihdr(mr_png), (256, 256, 8, 0), "MR PNG must be grayscale ct=0")
                if mat.get("alphaMode") == "MASK":
                    mask_mats += 1
                    self.assertAlmostEqual(mat.get("alphaCutoff", 0.0), 0.5, places=3)
                    self.assertTrue(mat.get("doubleSided", False))
                    self.assertEqual(png_ihdr(alb_png), (256, 256, 8, 6), "feather albedo must be RGBA ct=6")
                    w, h, rgba = read_png_rgba(alb_png)
                    self.assertEqual((w, h), (256, 256))
                    alphas = rgba[3::4]
                    opaque = sum(1 for a in alphas if a >= 128)
                    trans = sum(1 for a in alphas if a < 128)
                    self.assertGreater(opaque, 8000, "feather cutout too empty")
                    self.assertGreater(trans, 8000, "feather cutout missing transparent background")
            self.assertEqual(mask_mats, 1, "expected exactly 1 alpha-cutout material (feather_card)")

            # USDZ validation: valid zip, 64B alignment for every file, UsdUVTexture + PNGs.
            raw = out_usdz.read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                self.assertIsNone(zf.testzip())
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "model.usda")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                tex_files = [i for i in infos[1:] if i.filename.startswith("tex_") and i.filename.endswith(".png")]
                self.assertEqual(len(tex_files), 12)
                for info in infos:
                    self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                    payload = zf.read(info)
                    self.assertEqual(raw.index(payload) % 64, 0, f"{info.filename} not 64B aligned")
                    if info.filename.endswith(".png"):
                        self.assertEqual(png_ihdr(payload)[:2], (256, 256))
                usda = zf.read(infos[0]).decode("utf-8")
            self.assertTrue(usda.startswith("#usda 1.0\n"))
            self.assertIn("UsdPrimvarReader_float2", usda)
            self.assertEqual(usda.count('"UsdUVTexture"'), 12)

    def test_four_distinct_renders_and_seed_determinism_variance(self):
        macros = [
            ("feather", 'plane(1.0, 1.4) | mat_feather_card(res=64, seed=1) | rot(90, 0, 0)'),
            ("scales", 'sphere(0.75, segs=24, rings=12) | mat_leg_scales(res=64, seed=2)'),
            ("comb", 'sphere(0.75, segs=24, rings=12) | mat_comb_skin(res=64, seed=3)'),
            ("moss", 'sphere(0.75, segs=24, rings=12) | mat_moss_rock(res=64, seed=4)'),
        ]
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            renders = {}
            for name, expr in macros:
                sc = (
                    'include("stdlib/materials/organic_pbr.pipe")\n'
                    f'p = {expr}\n'
                    'camera((0, -2.5, 0.3), (0, 0, 0), fov=36)\n'
                    'light("area", at=(-1.5, -2, 2.5), look=(0, 0, 0), size=2, power=160)\n'
                    'render(size=(96, 72), spp=4, denoise=false)\n'
                )
                out = tmp / f"{name}.png"
                r = self.run_bob("eval", "--render", str(out), "-", script=sc)
                self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")
                renders[name] = out.read_bytes()
            self.assertEqual(len(set(renders.values())), 4, "4 organic recipes must render distinctly")

            # Seed determinism & variance (and coverage-mip feather distance render stability).
            def run_seed(seed: int, tag: str):
                sc = (
                    'include("stdlib/materials/organic_pbr.pipe")\n'
                    f'p = sphere(0.75, segs=24, rings=12) | mat_leg_scales(res=64, seed={seed})\n'
                    'camera((0, -2.5, 0.3), (0, 0, 0), fov=36)\n'
                    'light("area", at=(-1.5, -2, 2.5), look=(0, 0, 0), size=2, power=160)\n'
                    'render(size=(96, 72), spp=4, denoise=false)\n'
                )
                g, r_p = tmp / f"s_{tag}.glb", tmp / f"s_{tag}.png"
                res = self.run_bob("eval", "--out", str(g), "--render", str(r_p), "-", script=sc)
                self.assertEqual(res.returncode, 0, res.stderr)
                return g.read_bytes(), r_p.read_bytes()

            g1, r1 = run_seed(17, "a")
            g2, r2 = run_seed(17, "b")
            g3, r3 = run_seed(91, "c")
            self.assertEqual(g1, g2)
            self.assertEqual(r1, r2)
            self.assertNotEqual(g1, g3)
            self.assertNotEqual(r1, r3)

            # Feather distance render exercises shrink_alpha_coverage mipmaps without vanishing.
            far_png = tmp / "feather_far.png"
            far_sc = (
                'include("stdlib/materials/organic_pbr.pipe")\n'
                'p = plane(0.8, 1.3) | mat_feather_card(res=128, seed=1) | rot(90, 0, 0)\n'
                'world(color=(0.95, 0.95, 0.95))\n'
                'camera((0, -7.5, 0.0), (0, 0, 0), fov=36)\n'
                'render(size=(96, 96), spp=4, ground=false, denoise=false, bloom=0)\n'
            )
            rf = self.run_bob("eval", "--render", str(far_png), "-", script=far_sc)
            self.assertEqual(rf.returncode, 0, rf.stderr)
            w, h, rgba = read_png_rgba(far_png.read_bytes())
            # Center region should contain visible dark/warm feather pixels against bright white sky.
            dark = sum(
                1
                for y in range(24, 72)
                for x in range(28, 68)
                if rgba[(y * w + x) * 4] < 210
            )
            self.assertGreater(dark, 35, "feather card vanished at distance (coverage mip failure)")

    def test_disk_texture_coexistence_and_alpha_op_form(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "disk.png").write_bytes(make_solid_png(16, 16, (210, 45, 35)))
            sc = (
                'a = box(1, 1, 1, at=(-1.3, 0, 0)) | unwrap() | mat(texture="disk.png")\n'
                'b = plane(1.0, 1.0, at=(0, 0, 0.5)) | pbr_graph("r0=radial(0.5,0.5,0.45,0.45);c0=ramp(r0,#224488,#eecc66);h=r0;rgb=c0;alpha(r0)", res=64, alpha_cutoff=0.5, double_sided=true)\n'
                'c = box(1, 1, 1, at=(1.3, 0, 0)) | unwrap() | mat(texture="disk.png")\n'
                'camera((0, -4, 1.5), (0, 0, 0.3), fov=36)\n'
                'render(size=(64, 48), spp=2, denoise=false)\n'
            )
            g, u, p = tmp / "mix.glb", tmp / "mix.usdz", tmp / "mix.png"
            r = self.run_bob("eval", "--scene", "--out", str(g), "--out", str(u), "--render", str(p), "-", script=sc, cwd=tmp)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            self.assertEqual(check_glb(str(g))[0], [])
            self.assertTrue(p.is_file() and p.read_bytes().startswith(b"\x89PNG"))

    def test_invalid_dsl_and_bounds_rejected(self):
        too_long = "r0=fbm(4,4,2);" * 320
        too_many_ops = ";".join(["r0=add(r0,0.01)"] * 65) + ";h=r0"
        bad_scripts = [
            'p = box(1) | pbr_graph("")',
            'p = box(1) | pbr_graph("   ;  ")',
            'p = box(1) | pbr_graph(123)',
            f'p = box(1) | pbr_graph("{too_long}")',
            f'p = box(1) | pbr_graph("{too_many_ops}")',
            'p = box(1) | pbr_graph("r0=unknown(1,2)")',
            'p = box(1) | pbr_graph("r16=fbm(4,4,2)")',
            'p = box(1) | pbr_graph("c4=ramp(r0,#000000,#ffffff)")',
            'p = box(1) | pbr_graph("c0=fbm(4,4,2)")',
            'p = box(1) | pbr_graph("r0=ramp(r0,#000000,#ffffff)")',
            'p = box(1) | pbr_graph("r0=fbm(4,4,7)")',
            'p = box(1) | pbr_graph("r0=fbm(4,4,0)")',
            'p = box(1) | pbr_graph("r0=fbm(0.05,4,2)")',
            'p = box(1) | pbr_graph("r0=fbm(300,4,2)")',
            'p = box(1) | pbr_graph("r0=voronoi(4,4,4,0)")',
            'p = box(1) | pbr_graph("r0=voronoi(4,4,0,2)")',
            'p = box(1) | pbr_graph("r0=grad(4,1,0)")',
            'p = box(1) | pbr_graph("r0=barb(60,0.5,0.02,2)")',
            'p = box(1) | pbr_graph("c0=ramp(r0,#zzzzzz,#ffffff);rgb=c0")',
            'p = box(1) | pbr_graph("rgb=r0")',
            'p = box(1) | pbr_graph("h=c0")',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", res=8)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", res=2048)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", res=64.5)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", rough=-0.1)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", rough=1.2)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", alpha_cutoff=-0.1)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", alpha_cutoff=1.5)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", bump=-0.2)',
        ]
        for s in bad_scripts:
            r = self.run_bob("eval", "-", script=s + "\n")
            self.assertEqual(r.returncode, 1, f"expected failure for: {s[:80]}\nstdout={r.stdout}\nstderr={r.stderr}")

    def test_bake_256_performance(self):
        base_s = "p = box(1) | unwrap()\n"
        graph_s = (
            'include("stdlib/materials/organic_pbr.pipe")\n'
            "p = box(1) | unwrap() | mat_comb_skin(res=256, seed=3)\n"
        )
        self.run_bob("eval", "--full", "-", script=base_s)
        t_base = json.loads(self.run_bob("eval", "--full", "-", script=base_s).stdout)["eval_ms"]
        times = []
        for _ in range(3):
            r = self.run_bob("eval", "--full", "-", script=graph_s)
            self.assertEqual(r.returncode, 0, r.stderr)
            times.append(json.loads(r.stdout)["eval_ms"])
        bake_ms = max(0.0, min(times) - t_base)
        self.assertLess(bake_ms, 50.0, f"256x256 pbr_graph bake took {bake_ms:.1f} ms (>= 50 ms)")


if __name__ == "__main__":
    unittest.main()
