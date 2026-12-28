"""Alpha cutout (MASK), double_sided, and procedural sprig/bark tests across GLB, USDZ, CPU RT & Metal RT."""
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
CASE_199 = Path(__file__).resolve().parent / "cases" / "199_alpha_sprig_bark.pipe"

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


def make_rgba_png(w: int, h: int) -> bytes:
    """Center disc opaque green, outer border fully transparent."""
    rows = bytearray()
    cx, cy, r2 = (w - 1) * 0.5, (h - 1) * 0.5, (min(w, h) * 0.28) ** 2
    for y in range(h):
        rows.append(0)
        for x in range(w):
            inside = (x - cx) ** 2 + (y - cy) ** 2 <= r2
            rows.extend((40, 190, 50, 255) if inside else (0, 0, 0, 0))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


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


class AlphaCutoutTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd,
            timeout=120,
        )

    def test_glb_and_usdz_sprig_bark(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            glb = tmp / "foliage.glb"
            usdz = tmp / "foliage.usdz"
            res = self.run_bob(
                "eval", "--scene", "--json",
                "--out", str(glb), "--out", str(usdz),
                str(CASE_199),
            )
            self.assertEqual(res.returncode, 0, res.stderr or res.stdout)
            rep = json.loads(res.stdout)
            self.assertTrue(rep["ok"])

            # GLB checks: 0 errors, sprig has alphaMode=MASK, alphaCutoff=0.5, doubleSided=True, RGBA PNG (type 6).
            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"GLB errors: {errs}")
            doc, bin_ = parse_glb(glb.read_bytes())
            self.assertEqual(len(doc["materials"]), 3)
            masked = [m for m in doc["materials"] if m.get("alphaMode") == "MASK"]
            self.assertEqual(len(masked), 2)
            for m in masked:
                self.assertAlmostEqual(m.get("alphaCutoff", 0.0), 0.5, places=3)
                self.assertTrue(m.get("doubleSided", False))
                idx = m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                src = doc["textures"][idx]["source"]
                bv = doc["bufferViews"][doc["images"][src]["bufferView"]]
                png_data = bin_[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
                w, h, bd, ct = png_ihdr(png_data)
                self.assertEqual((w, h, bd, ct), (512, 512, 8, 6))
                # Verify real transparent and opaque pixels exist (not all 0 or all 255).
                _, _, rgba = read_png_rgba(png_data)
                alphas = rgba[3::4]
                n_trans = sum(1 for a in alphas if a < 128)
                n_opaq = sum(1 for a in alphas if a >= 128)
                self.assertGreater(n_trans, len(alphas) * 0.25)
                self.assertGreater(n_opaq, len(alphas) * 0.15)

            # Bark material stays opaque (no alphaMode MASK) and has RGB PNG (type 2).
            bark_mats = [m for m in doc["materials"] if "alphaMode" not in m]
            self.assertEqual(len(bark_mats), 1)
            b_idx = bark_mats[0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            b_src = doc["textures"][b_idx]["source"]
            b_bv = doc["bufferViews"][doc["images"][b_src]["bufferView"]]
            b_png = bin_[b_bv.get("byteOffset", 0) : b_bv.get("byteOffset", 0) + b_bv["byteLength"]]
            self.assertEqual(png_ihdr(b_png), (512, 512, 8, 2))

            # USDZ checks: doubleSided = 1, outputs:a -> inputs:opacity, inputs:opacityThreshold.
            raw_usdz = usdz.read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw_usdz)) as zf:
                self.assertIsNone(zf.testzip())
                usda = zf.read("model.usda").decode("utf-8")
            self.assertIn("uniform bool doubleSided = 1", usda)
            self.assertIn("float outputs:a", usda)
            self.assertIn("inputs:opacity.connect=", usda)
            self.assertIn("float inputs:opacityThreshold=0.5", usda)

    def test_cutout_shadow_and_backface_cpu_and_metal(self):
        # Test 1: Alpha-masked disc quad (loaded via OBJ with exact [0,1]^2 UVs) in front of red wall ->
        #         corners show red wall through transparent alpha, center shows opaque green disc;
        # Test 2: Cutout shadow on white floor -> bright outside disc under transparent quad corners, dark inside disc shadow;
        # Test 3: Back-facing double_sided emissive card -> visible from behind.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "disc.png").write_bytes(make_rgba_png(64, 64))
            (tmp / "quad.obj").write_text(
                "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\n"
                "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                "f 1/1 2/2 3/3 4/4\n",
                encoding="utf-8",
            )

            cutout_script = """
wall = box(6, 0.1, 6, at=(0, 1.5, 0)) | mat(color=(0, 0, 0), emissive=(1.0, 0.02, 0.02), emission=3.0)
card = load("quad.obj") | mat(texture="disc.png", alpha_cutoff=0.5, double_sided=true, roughness=0.8)
world(color=(0.8, 0.8, 0.8))
camera((0, -3.2, 0), (0, 0, 0), fov=38)
render(size=(96, 96), spp=8, ground=false, denoise=false, bloom=0)
"""
            shadow_script = """
floor = box(6, 6, 0.1, at=(0, 0, -0.05)) | mat(color=(0.85, 0.85, 0.85), roughness=1)
card = load("quad.obj") | mat(texture="disc.png", alpha_cutoff=0.5, double_sided=true) | rot(-90, 0, 0) | move(0, 0, 1.2)
world(color=(0, 0, 0))
sun((0, 0, -1), strength=4)
camera((0, -3.2, 0.9), (0, 0, 0), fov=40)
render(size=(96, 96), spp=8, ground=false, denoise=false, bloom=0)
"""
            backface_script = """
card = load("quad.obj") | mat(emissive=(0.2, 0.9, 0.3), emission=2, double_sided=true)
world(color=(0, 0, 0))
camera((0, 3.0, 0), (0, 0, 0), fov=36)
render(size=(64, 64), spp=4, ground=false, denoise=false, bloom=0)
"""
            backends = [["--cpu"], []] if BOB.name.endswith("-metal") else [["--cpu"]]
            for extra in backends:
                tag = "cpu" if extra else "metal"
                p_cut = tmp / f"cut_{tag}.png"
                r1 = self.run_bob("eval", *extra, "--render", str(p_cut), "-", script=cutout_script, cwd=tmp)
                self.assertEqual(r1.returncode, 0, f"{tag} cutout: {r1.stderr}")
                # Card corners (outside disc): must see the red emissive wall (R >> G).
                corner = mean_rgb(p_cut.read_bytes(), 24, 24, 34, 34)
                center = mean_rgb(p_cut.read_bytes(), 42, 42, 54, 54)
                self.assertGreater(corner[0], corner[1] + 50, f"{tag} corner not transparent: {corner}")
                self.assertGreater(center[1], center[0] + 25, f"{tag} center not green disc: {center}")

                p_sh = tmp / f"sh_{tag}.png"
                r2 = self.run_bob("eval", *extra, "--render", str(p_sh), "-", script=shadow_script, cwd=tmp)
                self.assertEqual(r2.returncode, 0, f"{tag} shadow: {r2.stderr}")
                # On the floor at (0,0,0), center is shadowed by the opaque disc, while left/right of the card's
                # transparent margin under the quad is brightly lit by the sun!
                # Check center bottom (shadowed) vs mid-edge (under transparent quad corner).
                sh_center = mean_rgb(p_sh.read_bytes(), 44, 52, 52, 60)
                sh_margin = mean_rgb(p_sh.read_bytes(), 24, 52, 32, 60)
                self.assertGreater(sum(sh_margin), sum(sh_center) + 120, f"{tag} shadow not cutout: margin={sh_margin} center={sh_center}")

                p_bf = tmp / f"bf_{tag}.png"
                r3 = self.run_bob("eval", *extra, "--render", str(p_bf), "-", script=backface_script, cwd=tmp)
                self.assertEqual(r3.returncode, 0, f"{tag} backface: {r3.stderr}")
                bf_mid = mean_rgb(p_bf.read_bytes(), 26, 26, 38, 38)
                self.assertGreater(bf_mid[1], 100, f"{tag} double_sided backface not emissive: {bf_mid}")

    def test_invalid_alpha_cutoff_rejected(self):
        for bad in ('p = box(1) | mat(alpha_cutoff=-0.1)', 'p = box(1) | mat(alpha_cutoff=1.5)', 'p = box(1) | mat(alpha_cutoff="x")'):
            r = self.run_bob("eval", "-", script=bad)
            self.assertNotEqual(r.returncode, 0, f"expected error for: {bad}")


if __name__ == "__main__":
    unittest.main()
