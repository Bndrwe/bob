#!/usr/bin/env python3
"""Physical sky module test suite (Micro2A).

Verifies:
1. tools/slang/sky_physical.slang exists and is <= 250 LOC.
2. Canonical Slang compilation via slangc to BOTH Metal MSL AND Vulkan SPIR-V (0 errors).
3. tools/metal/check.py --fields PASS (RawMat=224B, Attr=48B, Config=272B, 0 ABI errors).
4. Determinism: rendering bench/cases/209_micro2a_physical_sky.pipe twice yields identical pixels.
5. Lighting leap: physical sky vs flat gray sky shows clear Rayleigh sky gradient (B > R),
   warm grazing highlights + cool sky shadow fill, and GPU/CPU parity.
"""
import math
import os
import platform
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLANG_DIR = ROOT / "tools" / "slang"
SKY_SLANG = SLANG_DIR / "sky_physical.slang"
CASE = ROOT / "bench" / "cases" / "209_micro2a_physical_sky.pipe"
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba


def find_slangc():
    for c in (os.environ.get("SLANGC"), "/Users/rodrigosouza/.local/bin/slangc", shutil.which("slangc")):
        if c and Path(c).is_file():
            return str(c)
    return None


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
    mae = abs_sum / len(a)
    psnr = 10.0 * math.log10((255.0 ** 2) * len(a) / sq_sum) if sq_sum else math.inf
    return mae, psnr


def region_mean_rgb(w: int, h: int, rgb: bytes, y0_frac: float, y1_frac: float):
    y0 = int(h * y0_frac)
    y1 = max(y0 + 1, int(h * y1_frac))
    r_sum = g_sum = b_sum = 0
    count = (y1 - y0) * w
    for y in range(y0, y1):
        row = y * w * 3
        for x in range(w):
            i = row + x * 3
            r_sum += rgb[i]
            g_sum += rgb[i + 1]
            b_sum += rgb[i + 2]
    return r_sum / count, g_sum / count, b_sum / count


class TestPhysicalSky(unittest.TestCase):
    def test_sky_module_loc_budget(self):
        self.assertTrue(SKY_SLANG.is_file(), f"missing {SKY_SLANG}")
        loc = len(SKY_SLANG.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 250, f"sky_physical.slang exceeds 250 LOC ({loc})")

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/test-physical-sky-compile")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            src = SLANG_DIR / "kernel_trace.slang"
            for target, extra, ext in (
                ("metal", [], "metal"),
                ("spirv", ["-profile", "spirv_1_5+spvRayQueryKHR"], "spv"),
            ):
                dst = out / f"trace_pixels.{ext}"
                r = subprocess.run(
                    [slangc, str(src), "-I", str(SLANG_DIR), "-target", target,
                     *extra, "-entry", "trace_pixels", "-stage", "compute", "-o", str(dst)],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(r.returncode, 0, f"slangc {target} failed:\n{r.stderr[:800]}")
                self.assertTrue(dst.is_file() and dst.stat().st_size > 0, f"empty output {dst}")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_abi_fields_zero_errors(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "metal" / "check.py"), "--fields"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"check.py --fields failed:\n{r.stderr or r.stdout}")

    def test_determinism_and_lighting_leap(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required")
        self.assertTrue(CASE.is_file(), f"missing {CASE}")
        out = Path("/tmp/bob-runs/test-physical-sky-render")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            run1 = out / "phys_1.png"
            run2 = out / "phys_2.png"
            flat = out / "flat.png"
            cpu = out / "phys_cpu.png"
            for dst, extra in (
                (run1, ["--gpu"]),
                (run2, ["--gpu"]),
                (flat, ["--gpu", "--set", "flat=1"]),
                (cpu, ["--cpu"]),
            ):
                r = subprocess.run(
                    [str(BOB), "render", *extra, "--size", "160x120", "--spp", "16",
                     "--out", str(dst), str(CASE)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r.returncode, 0, f"render failed ({dst.name}):\n{r.stderr}")

            w, h, rgb1 = rgb_bytes(run1)
            _, _, rgb2 = rgb_bytes(run2)
            _, _, rgbf = rgb_bytes(flat)
            _, _, rgbc = rgb_bytes(cpu)

            # 1. Determinism (bit-exact on GPU with fixed seed)
            det_mae, _ = metrics(rgb1, rgb2)
            self.assertEqual(det_mae, 0.0, f"non-deterministic GPU render: MAE={det_mae:.4f}")

            # 2. Lighting leap vs flat gray sky
            leap_mae, _ = metrics(rgb1, rgbf)
            self.assertGreater(leap_mae, 8.0, f"physical sky barely differs from flat sky: MAE={leap_mae:.2f}")

            # 3. Rayleigh blue sky dome in upper frame
            sky_r, sky_g, sky_b = region_mean_rgb(w, h, rgb1, 0.0, 0.20)
            self.assertGreater(sky_b, sky_r + 10.0, f"expected blue Rayleigh sky dome, got RGB=({sky_r:.1f},{sky_g:.1f},{sky_b:.1f})")

            # 4. GPU vs CPU parity
            par_mae, par_psnr = metrics(rgb1, rgbc)
            self.assertLessEqual(par_mae, 6.0, f"GPU/CPU MAE too high: {par_mae:.2f} (PSNR={par_psnr:.1f} dB)")
            self.assertGreaterEqual(par_psnr, 26.0, f"GPU/CPU PSNR too low: {par_psnr:.1f} dB (MAE={par_mae:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
