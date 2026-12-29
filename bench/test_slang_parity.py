#!/usr/bin/env python3
"""Slang GPU migration parity & cross-platform compilation test suite.

Verifies:
1. Canonical tools/slang/*.slang (every file <= 500 LOC) compiles cleanly via slangc to BOTH
   Metal MSL (macOS) AND SPIR-V (Vulkan Win/Linux) in /tmp/bob-runs/slang-check/ (cleaned on exit).
2. tools/metal/check.py --fields PASS (RawMat=224B, Attr=48B bit-exact).
3. target/bob-metal <= 1,600,000 B with 0 runtime libslang dependency.
4. Visual parity: renders 199_alpha_sprig_bark, 201_oak_canopy_real, 204_relief_masonry_wall,
   206_chicken_anatomy_base with Slang-compiled Metal GPU vs CPU baseline (tight MAE/PSNR).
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
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba

KERNELS = (
    ("kernel_trace.slang", "trace_pixels"),
    ("kernel_denoise_prepare.slang", "denoise_prepare"),
    ("kernel_denoise_paint.slang", "denoise_paint"),
    ("kernel_denoise_atrous.slang", "denoise_atrous"),
    ("kernel_resolve_color.slang", "resolve_color"),
    ("kernel_bloom_start.slang", "bloom_start"),
    ("kernel_bloom_pass.slang", "bloom_pass"),
    ("kernel_finish_image.slang", "finish_image"),
)

PARITY_CASES = (
    "bench/cases/199_alpha_sprig_bark.pipe",
    "bench/cases/201_oak_canopy_real.pipe",
    "bench/cases/204_relief_masonry_wall.pipe",
    "bench/cases/206_chicken_anatomy_base.pipe",
)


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


class TestSlangParity(unittest.TestCase):
    def test_slang_file_loc_budget(self):
        files = sorted(SLANG_DIR.glob("*.slang"))
        self.assertGreaterEqual(len(files), 8, "expected canonical tools/slang/*.slang modules")
        for f in files:
            loc = len(f.read_text(encoding="utf-8").splitlines())
            self.assertLessEqual(loc, 500, f"{f.name} exceeds 500 LOC ({loc})")

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/slang-check")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for filename, entry in KERNELS:
                src = SLANG_DIR / filename
                msl = out / f"{entry}.metal"
                spv = out / f"{entry}.spv"
                for target, extra, dst in (
                    ("metal", [], msl),
                    ("spirv", ["-profile", "spirv_1_5+spvRayQueryKHR"], spv),
                ):
                    r = subprocess.run(
                        [slangc, str(src), "-I", str(SLANG_DIR), "-target", target,
                         *extra, "-entry", entry, "-stage", "compute", "-o", str(dst)],
                        capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"slangc {target} {entry} failed:\n{r.stderr[:800]}")
                    self.assertTrue(dst.is_file() and dst.stat().st_size > 0, f"empty output {dst}")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_metal_fields_and_binary_budget(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "metal" / "check.py"), "--fields"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"check.py --fields failed:\n{r.stderr or r.stdout}")
        if BOB.is_file() and platform.system() == "Darwin":
            size = BOB.stat().st_size
            self.assertLessEqual(size, 1_600_000, f"target/bob-metal too large: {size}B > 1,600,000B")
            ot = subprocess.run(["otool", "-L", str(BOB)], capture_output=True, text=True, check=True)
            self.assertNotIn("slang", ot.stdout.lower(), f"unexpected runtime libslang:\n{ot.stdout}")

    def test_visual_parity_gpu_vs_cpu(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required for GPU/CPU visual parity")
        out = Path("/tmp/bob-runs/slang-parity")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for rel in PARITY_CASES:
                case = ROOT / rel
                stem = case.stem
                gpu_png = out / f"{stem}_gpu.png"
                cpu_png = out / f"{stem}_cpu.png"
                r_gpu = subprocess.run(
                    [str(BOB), "render", "--gpu", "--size", "160x120", "--spp", "16",
                     "--out", str(gpu_png), str(case)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_gpu.returncode, 0, f"GPU render failed for {rel}:\n{r_gpu.stderr}")
                self.assertIn("backend=metal", r_gpu.stderr + r_gpu.stdout, f"expected metal backend for {rel}")
                r_cpu = subprocess.run(
                    [str(BOB), "render", "--cpu", "--size", "160x120", "--spp", "16",
                     "--out", str(cpu_png), str(case)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_cpu.returncode, 0, f"CPU render failed for {rel}:\n{r_cpu.stderr}")
                _, _, g_rgb = rgb_bytes(gpu_png)
                _, _, c_rgb = rgb_bytes(cpu_png)
                mae, psnr = metrics(g_rgb, c_rgb)
                self.assertGreater(max(g_rgb) - min(g_rgb), 20, f"flat GPU render on {rel}")
                self.assertLessEqual(mae, 6.0, f"MAE too high on {rel}: {mae:.2f} (PSNR={psnr:.1f} dB)")
                self.assertGreaterEqual(psnr, 26.0, f"PSNR too low on {rel}: {psnr:.1f} dB (MAE={mae:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
