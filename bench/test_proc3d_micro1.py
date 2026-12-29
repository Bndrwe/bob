#!/usr/bin/env python3
"""Micro-Avanco 1 test suite: Infinite-Resolution 3D Procedural Granite in Slang + CPU parity.

Verifies:
1. tools/slang/proc_layers.slang <= 350 LOC with all mandatory 3D primitives.
2. slangc compiles kernel_trace.slang (with proc_layers.slang) to BOTH Metal MSL AND Vulkan SPIR-V.
3. Zero ABI drift: tools/metal/check.py --fields PASS (RawMat=224B exact).
4. .pipe parser accepts proc3d="granite" (scale/strength/seed) and rejects unknown proc3d names.
5. CPU vs GPU Slang visual parity on 208_micro1_granite_proc3d.pipe (medium view=0 & closeup view=1).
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
PROC_SLANG = SLANG_DIR / "proc_layers.slang"
CASE = ROOT / "bench" / "cases" / "208_micro1_granite_proc3d.pipe"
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


def edge_energy(w: int, h: int, rgb: bytes) -> float:
    """Mean horizontal/vertical luma gradient magnitude (proves crisp detail, not flat/blurry)."""
    luma = [0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2] for i in range(0, len(rgb), 3)]
    total = 0.0
    count = (w - 1) * (h - 1)
    for y in range(h - 1):
        row = y * w
        nxt = row + w
        for x in range(w - 1):
            c = luma[row + x]
            total += abs(luma[row + x + 1] - c) + abs(luma[nxt + x] - c)
    return total / max(count, 1)


class TestProc3DMicro1(unittest.TestCase):
    def test_proc_layers_contract_and_loc(self):
        self.assertTrue(PROC_SLANG.is_file(), "missing tools/slang/proc_layers.slang")
        src = PROC_SLANG.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 350, f"proc_layers.slang exceeds 350 LOC ({loc})")
        for sym in (
            "hash3",
            "value_noise_3d",
            "fbm_3d_grad",
            "voronoi_3d_f2_f1",
            "domain_warp_3d",
            "rnm_blend",
            "perturb_normal_3d",
            "eval_proc3d_granite",
        ):
            self.assertIn(sym, src, f"missing required symbol {sym} in proc_layers.slang")

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/proc3d-check")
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
                self.assertTrue(dst.is_file() and dst.stat().st_size > 0)
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_abi_rawmat_unchanged(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "metal" / "check.py"), "--fields"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"check.py --fields failed:\n{r.stderr or r.stdout}")
        gpu_rs = (ROOT / "tools" / "metal" / "gpu.rs").read_text(encoding="utf-8")
        self.assertIn("assert!(std::mem::size_of::<RawMat>() == 224);", gpu_rs)

    def test_proc3d_pipe_validation(self):
        if not BOB.is_file():
            self.skipTest("bob binary not built")
        good = 'r = box(0.4, 0.4, 0.3, z0=0) | mat("g", proc3d="granite", scale=1.2, strength=0.85, seed=7)\n'
        r_ok = subprocess.run([str(BOB), "eval", "-"], input=good, capture_output=True, text=True, timeout=30)
        self.assertEqual(r_ok.returncode, 0, f"valid proc3d failed:\n{r_ok.stderr}")
        bad = 'r = box(0.4, 0.4, 0.3, z0=0) | mat("g", proc3d="invalid_mat")\n'
        r_bad = subprocess.run([str(BOB), "eval", "-"], input=bad, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r_bad.returncode, 0, "unknown proc3d should fail")
        self.assertIn("proc3d", r_bad.stderr)

    def test_cpu_gpu_parity_and_closeup_sharpness(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required for GPU/CPU parity")
        out = Path("/tmp/bob-runs/proc3d-parity")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for view, label in ((0, "medium"), (1, "closeup")):
                gpu_png = out / f"{label}_gpu.png"
                cpu_png = out / f"{label}_cpu.png"
                r_gpu = subprocess.run(
                    [str(BOB), "render", "--gpu", "--set", f"view={view}", "--size", "160x120",
                     "--spp", "16", "--out", str(gpu_png), str(CASE)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_gpu.returncode, 0, f"GPU render failed ({label}):\n{r_gpu.stderr}")
                self.assertIn("backend=metal", r_gpu.stderr + r_gpu.stdout)
                r_cpu = subprocess.run(
                    [str(BOB), "render", "--cpu", "--set", f"view={view}", "--size", "160x120",
                     "--spp", "16", "--out", str(cpu_png), str(CASE)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_cpu.returncode, 0, f"CPU render failed ({label}):\n{r_cpu.stderr}")
                w, h, g_rgb = rgb_bytes(gpu_png)
                _, _, c_rgb = rgb_bytes(cpu_png)
                mae, psnr = metrics(g_rgb, c_rgb)
                self.assertGreater(max(g_rgb) - min(g_rgb), 40, f"flat GPU render on {label}")
                self.assertLessEqual(mae, 6.0, f"MAE too high on {label}: {mae:.2f} (PSNR={psnr:.1f} dB)")
                self.assertGreaterEqual(psnr, 26.0, f"PSNR too low on {label}: {psnr:.1f} dB (MAE={mae:.2f})")
                if view == 1:
                    ee = edge_energy(w, h, g_rgb)
                    self.assertGreater(ee, 6.0, f"closeup lacks crisp micro-detail (edge_energy={ee:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
