"""P0 Blocker 2 relief + POM + 3D macro regression & parity suite.

Verifies:
1. POM parameter bounds validation in `mat()` and `pbr_graph()`.
2. Deterministic oblique POM UV shift (pure parallax with bump=0).
3. `bump=0` vs `bump=1` normal relief delta at res=256 (res/128 fix).
4. `pom=0` vs `pom>0` delta + raking soft self-shadow luminance drop.
5. CPU vs Metal RT parity on POM + normal + raking light.
6. GLB (`check_glb == 0`, normal PNG `ct == 2`) & USDZ (clean RGB normal PNG, 64B align).
7. Real 3D macro scenes `204_relief_masonry_wall.pipe` and `205_relief_tarsus_rock.pipe`
   evaluate cleanly with `z0=0` and render non-flat images.
"""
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
CASE_204 = Path(__file__).resolve().parent / "cases" / "204_relief_masonry_wall.pipe"
CASE_205 = Path(__file__).resolve().parent / "cases" / "205_relief_tarsus_rock.pipe"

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


def rgb_bytes(png_path: Path):
    w, h, rgba = read_png_rgba(png_path.read_bytes())
    rgb = bytearray(w * h * 3)
    rgb[0::3] = rgba[0::4]
    rgb[1::3] = rgba[1::4]
    rgb[2::3] = rgba[2::4]
    return w, h, bytes(rgb)


def metrics(a: bytes, b: bytes):
    abs_sum = sq_sum = 0
    for x, y in zip(a, b):
        d = x - y
        abs_sum += abs(d)
        sq_sum += d * d
    n = max(1, len(a))
    mae = abs_sum / n
    psnr = 10.0 * math.log10((255.0 ** 2) * n / sq_sum) if sq_sum else math.inf
    return mae, psnr


def mean_std_luma(rgb: bytes):
    vals = [0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2] for i in range(0, len(rgb), 3)]
    mean = sum(vals) / max(1, len(vals))
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals)))
    return mean, std


class ReliefPomTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd or ROOT,
            timeout=120,
        )

    def render_rgb(self, tmp: Path, name: str, script: str, backend: str = "gpu"):
        out = tmp / f"{name}_{backend}.png"
        flag = "--gpu" if backend == "gpu" else "--cpu"
        r = self.run_bob("eval", flag, "--render", str(out), "-", script=script)
        self.assertEqual(r.returncode, 0, f"{name} ({backend}): {r.stderr or r.stdout}")
        return rgb_bytes(out)

    def test_pom_bounds_validation(self):
        bad_scripts = [
            'p = box(1) | mat(pom=-0.01)',
            'p = box(1) | mat(pom=0.26)',
            'p = box(1) | mat(pom="deep")',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", pom=-0.05)',
            'p = box(1) | pbr_graph("r0=fbm(4,4,2);h=r0", pom=0.30)',
        ]
        for sc in bad_scripts:
            r = self.run_bob("eval", "-", script=sc + "\n")
            self.assertEqual(r.returncode, 1, f"expected error for: {sc}")

    def test_oblique_pom_uv_shift(self):
        # Step heightfield with bump=0 isolates pure POM UV displacement at oblique view.
        def scene(pom_val: float) -> str:
            return (
                'p = plane(2.4, 2.4) | pbr_graph('
                '"r0=grad(0,1,0);r1=remap(r0,0.48,0.52,0.0,1.0);'
                'c0=ramp(r1,#16202e,#f0cc44);h=r1;rgb=c0",'
                f'res=128, rough=0.8, bump=0.0, pom={pom_val})\n'
                'world(color=(0.9, 0.9, 0.9))\n'
                'camera((2.6, 0.0, 1.45), (0.0, 0.0, 0.0), fov=32)\n'
                'render(size=(96, 96), spp=4, ground=false, denoise=false, bloom=0)\n'
            )

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for backend in ("cpu", "gpu"):
                _, _, img0 = self.render_rgb(tmp, "shift0", scene(0.0), backend)
                _, _, img1 = self.render_rgb(tmp, "shift1", scene(0.14), backend)
                mae, _ = metrics(img0, img1)
                self.assertGreater(mae, 6.0, f"{backend}: oblique POM did not shift UVs (MAE={mae:.2f})")

    def test_bump_zero_vs_one_res256_delta(self):
        # Uniform albedo + raking light isolates normal-map relief at res=256 (res/128 fix).
        def scene(bump_val: float) -> str:
            return (
                'p = plane(2.0, 2.0) | pbr_graph('
                '"r0=fbm(6,6,3);c0=ramp(0.5,#8c8c8c,#8c8c8c);h=r0;rgb=c0",'
                f'res=256, seed=7, rough=0.45, bump={bump_val}, pom=0.0)\n'
                'world(color=(0.04, 0.04, 0.05))\n'
                'sun((-0.92, -0.25, -0.30), strength=4.5)\n'
                'camera((0.0, -0.2, 2.6), (0.0, 0.0, 0.0), fov=34)\n'
                'render(size=(96, 96), spp=8, ground=false, denoise=false, bloom=0)\n'
            )

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, _, b0 = self.render_rgb(tmp, "bump0", scene(0.0), "gpu")
            _, _, b1 = self.render_rgb(tmp, "bump1", scene(1.0), "gpu")
            mae, _ = metrics(b0, b1)
            _, std0 = mean_std_luma(b0)
            _, std1 = mean_std_luma(b1)
            self.assertGreater(mae, 8.0, f"bump=0 vs bump=1 pixel delta too small (MAE={mae:.2f})")
            self.assertGreater(std1, std0 + 8.0, f"bump=1 relief contrast too flat (std0={std0:.2f}, std1={std1:.2f})")

    def test_pom_delta_and_raking_self_shadow_drop(self):
        # Uniform albedo + bump=0 + deep ridges + raking sun isolates POM self-shadow darkening.
        def scene(pom_val: float) -> str:
            return (
                'p = plane(2.2, 2.2) | pbr_graph('
                '"r0=grad(3,5,0);r1=remap(r0,0.35,0.65,0.0,1.0);'
                'c0=ramp(0.5,#b8b8b8,#b8b8b8);h=r1;rgb=c0",'
                f'res=128, rough=0.85, bump=0.0, pom={pom_val})\n'
                'world(color=(0.0, 0.0, 0.0))\n'
                'sun((0.0, -0.94, -0.34), strength=5.0)\n'
                'camera((0.0, -0.15, 2.8), (0.0, 0.0, 0.0), fov=32)\n'
                'render(size=(96, 96), spp=4, ground=false, denoise=false, bloom=0)\n'
            )

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for backend in ("cpu", "gpu"):
                _, _, p0 = self.render_rgb(tmp, "pom0", scene(0.0), backend)
                _, _, p1 = self.render_rgb(tmp, "pom1", scene(0.12), backend)
                mae, _ = metrics(p0, p1)
                m0, _ = mean_std_luma(p0)
                m1, _ = mean_std_luma(p1)
                self.assertGreater(mae, 6.0, f"{backend}: pom=0 vs pom>0 delta too small (MAE={mae:.2f})")
                self.assertLess(m1, m0 - 6.0, f"{backend}: raking POM self-shadow did not darken (m0={m0:.2f}, m1={m1:.2f})")

    def test_cpu_metal_pom_parity(self):
        sc = (
            'p = plane(2.2, 2.2) | pbr_graph('
            '"r0=grad(3,4,0);r1=fbm(8,8,3);r2=mix(r0,r1,0.35);r3=remap(r2,0.2,0.8,0.0,1.0);'
            'c0=ramp(r3,#3a3228,#a8967c);r4=remap(r3,0.1,0.9,0.90,0.55);'
            'h=r3;rough=r4;rgb=c0",'
            'res=128, seed=11, rough=0.72, bump=0.85, pom=0.06)\n'
            'world(color=(0.08, 0.09, 0.11))\n'
            'sun((0.35, -0.86, -0.36), strength=4.2)\n'
            'camera((1.35, -1.65, 1.55), (0.0, 0.0, 0.0), fov=34)\n'
            'render(size=(128, 96), spp=16, ground=false, denoise=false, bloom=0)\n'
        )
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, _, cpu = self.render_rgb(tmp, "par", sc, "cpu")
            _, _, gpu = self.render_rgb(tmp, "par", sc, "gpu")
            mae, psnr = metrics(cpu, gpu)
            self.assertLess(mae, 3.0, f"CPU/Metal POM MAE too high: {mae:.3f}")
            self.assertGreater(psnr, 30.0, f"CPU/Metal POM PSNR too low: {psnr:.2f} dB")

    def test_glb_and_usdz_normal_png_rgb_clean(self):
        sc = (
            'p = box(1.0, 1.0, 1.0, z0=0) | pbr_graph('
            '"r0=ridged(8,8,4);c0=ramp(r0,#44403a,#9e9688);h=r0;rgb=c0",'
            'res=128, seed=5, rough=0.75, bump=0.85, pom=0.05)\n'
        )
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            glb = tmp / "pom_clean.glb"
            usdz = tmp / "pom_clean.usdz"
            r = self.run_bob("eval", "--scene", "--compact", "--out", str(glb), "--out", str(usdz), "-", script=sc)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"GLB errors: {errs}")
            doc, bin_ = parse_glb(glb.read_bytes())
            nrm_tex = doc["materials"][0]["normalTexture"]["index"]
            nrm_bv = doc["bufferViews"][doc["images"][doc["textures"][nrm_tex]["source"]]["bufferView"]]
            nrm_png = bin_[nrm_bv.get("byteOffset", 0) : nrm_bv.get("byteOffset", 0) + nrm_bv["byteLength"]]
            self.assertEqual(png_ihdr(nrm_png), (128, 128, 8, 2), "GLB normal PNG must strip height alpha (ct=2 RGB)")

            raw_u = usdz.read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw_u)) as zf:
                self.assertIsNone(zf.testzip())
                nrm_infos = [i for i in zf.infolist() if i.filename.endswith("_n.png")]
                self.assertEqual(len(nrm_infos), 1, "USDZ missing normal PNG")
                payload = zf.read(nrm_infos[0])
                self.assertEqual(raw_u.index(payload) % 64, 0, "USDZ normal PNG not 64B aligned")
                self.assertEqual(png_ihdr(payload), (128, 128, 8, 2), "USDZ normal PNG must be RGB ct=2")

    def test_macro_cases_204_205_z0_and_render(self):
        for path in (CASE_204, CASE_205):
            self.assertTrue(path.is_file(), f"missing case {path}")
            with tempfile.TemporaryDirectory() as d:
                tmp = Path(d)
                out_png = tmp / f"{path.stem}.png"
                r = self.run_bob("eval", "--full", "--render", str(out_png), "--size", "128x128", "--spp", "4", str(path))
                self.assertEqual(r.returncode, 0, f"{path.name}: {r.stderr or r.stdout}")
                rep = json.loads(r.stdout)
                self.assertTrue(rep["ok"], f"{path.name}: eval ok=false")
                parts = rep["parts"]
                self.assertGreaterEqual(len(parts), 3, f"{path.name}: too few parts")
                min_z = min(p["bbox_min"][2] for p in parts.values())
                self.assertAlmostEqual(min_z, 0.0, delta=0.005, msg=f"{path.name}: min_z={min_z} != 0")
                _, _, rgb = rgb_bytes(out_png)
                _, std = mean_std_luma(rgb)
                self.assertGreater(std, 8.0, f"{path.name}: rendered image looks flat (std={std:.2f})")


if __name__ == "__main__":
    unittest.main()
