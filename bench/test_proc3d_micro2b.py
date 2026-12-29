#!/usr/bin/env python3
"""Micro-Avanco 2B test suite: Proc3D Soil/Gravel, Raymarched Shell Moss/Turf, height_lerp, Slope Gate & AgX.

Verifies:
1. tools/slang/proc_layers.slang <= 500 LOC with all mandatory Micro-2B symbols.
2. slangc compiles kernel_trace.slang & kernel_finish_image.slang to BOTH Metal MSL AND Vulkan SPIR-V.
3. Zero ABI drift: RawMat=224B exact (tools/metal/check.py --fields PASS).
4. .pipe parser accepts granite, soil_gravel, granite_moss, meadow_turf and rejects unknown proc3d names.
5. Slope gate proof: granite_moss puts ZERO moss on vertical faces (N.z = 0) and visible moss on top (N.z = 1).
6. CPU vs GPU Slang visual parity (AgX + Shell + Soil/Gravel + Granite Moss) on 211_micro2b_rock_moss_turf.pipe.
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
FINISH_SLANG = SLANG_DIR / "finish_common.slang"
CASE = ROOT / "bench" / "cases" / "211_micro2b_rock_moss_turf.pipe"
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


def mean_rgb_roi(w: int, h: int, rgb: bytes, x0: float, y0: float, x1: float, y1: float):
    ix0, ix1 = int(w * x0), int(w * x1)
    iy0, iy1 = int(h * y0), int(h * y1)
    sr = sg = sb = n = 0
    for y in range(iy0, iy1):
        row = y * w * 3
        for x in range(ix0, ix1):
            i = row + x * 3
            sr += rgb[i]
            sg += rgb[i + 1]
            sb += rgb[i + 2]
            n += 1
    n = max(n, 1)
    return sr / n, sg / n, sb / n


class TestProc3DMicro2B(unittest.TestCase):
    def test_proc_layers_and_agx_symbols(self):
        src = PROC_SLANG.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 500, f"proc_layers.slang exceeds 500 LOC ({loc})")
        for sym in (
            "height_lerp",
            "eval_proc3d_granite_ex",
            "eval_proc3d_soil_gravel_ex",
            "eval_shell_groundcover",
            "eval_proc3d_granite_moss_ex",
            "eval_proc3d_meadow_turf_ex",
            "eval_proc3d_layer",
        ):
            self.assertIn(sym, src, f"missing required symbol {sym} in proc_layers.slang")
        fin = FINISH_SLANG.read_text(encoding="utf-8")
        self.assertIn("finish_agx", fin)

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/proc3d-micro2b-check")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for src_name, entry in (("kernel_trace.slang", "trace_pixels"), ("kernel_finish_image.slang", "finish_image")):
                src = SLANG_DIR / src_name
                for target, extra, ext in (
                    ("metal", [], "metal"),
                    ("spirv", ["-profile", "spirv_1_5+spvRayQueryKHR"], "spv"),
                ):
                    dst = out / f"{entry}.{ext}"
                    r = subprocess.run(
                        [slangc, str(src), "-I", str(SLANG_DIR), "-target", target,
                         *extra, "-entry", entry, "-stage", "compute", "-o", str(dst)],
                        capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"slangc {target} {entry} failed:\n{r.stderr[:800]}")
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

    def test_proc3d_pipe_names(self):
        if not BOB.is_file():
            self.skipTest("bob binary not built")
        for name in ("granite", "soil_gravel", "granite_moss", "meadow_turf"):
            src = f'r = box(0.4, 0.4, 0.3, z0=0) | mat("m", proc3d="{name}", scale=1.1, strength=0.85, seed=7)\n'
            r = subprocess.run([str(BOB), "eval", "-"], input=src, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"proc3d={name} failed:\n{r.stderr}")
        bad = 'r = box(0.4, 0.4, 0.3, z0=0) | mat("m", proc3d="unknown_layer")\n'
        r_bad = subprocess.run([str(BOB), "eval", "-"], input=bad, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r_bad.returncode, 0, "unknown proc3d should fail")

    def test_slope_gate_zero_vertical_moss(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required")
        out = Path("/tmp/bob-runs/proc3d-micro2b-slope")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            # Render side (vertical face, N.z=0) of granite vs granite_moss: must be identical (ZERO vertical moss).
            scene_tpl = (
                'b = box(0.8, 0.8, 0.8, z0=0) | mat("m", proc3d="{mat}", scale=1.2, strength=0.85, seed=9)\n'
                'world(color=(0.7, 0.7, 0.7))\n'
                'camera({cam}, (0.0, 0.0, 0.4), fov=35)\n'
                'render(size=(96, 96), spp=16, denoise=false, ground=false, tonemap="agx", round=0)\n'
            )
            p_g_v = out / "granite_vert.png"
            p_m_v = out / "moss_vert.png"
            p_g_t = out / "granite_top.png"
            p_m_t = out / "moss_top.png"
            for mat, cam, dst in (
                ("granite", "(0.0, -1.4, 0.4)", p_g_v),
                ("granite_moss", "(0.0, -1.4, 0.4)", p_m_v),
                ("granite", "(0.0, -0.01, 1.8)", p_g_t),
                ("granite_moss", "(0.0, -0.01, 1.8)", p_m_t),
            ):
                sc = out / f"{dst.stem}.pipe"
                sc.write_text(scene_tpl.format(mat=mat, cam=cam), encoding="utf-8")
                r = subprocess.run([str(BOB), "render", "--gpu", "--out", str(dst), str(sc)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"slope test render failed:\n{r.stderr}")
            _, _, gv = rgb_bytes(p_g_v)
            _, _, mv = rgb_bytes(p_m_v)
            mae_vert, _ = metrics(gv, mv)
            self.assertLessEqual(mae_vert, 1.0, f"vertical wall has moss leakage! MAE={mae_vert:.2f}")

            w, h, gt = rgb_bytes(p_g_t)
            _, _, mt = rgb_bytes(p_m_t)
            mae_top, _ = metrics(gt, mt)
            self.assertGreater(mae_top, 4.0, f"horizontal top has no moss! MAE={mae_top:.2f}")
            gr, gg, gb = mean_rgb_roi(w, h, gt, 0.25, 0.25, 0.75, 0.75)
            mr, mg, mb = mean_rgb_roi(w, h, mt, 0.25, 0.25, 0.75, 0.75)
            # Olive moss shifts green-minus-blue balance upward compared to neutral grey granite.
            self.assertGreater((mg - mb), (gg - gb) + 1.5, f"top moss lacks olive shift: moss=({mr:.1f},{mg:.1f},{mb:.1f}) granite=({gr:.1f},{gg:.1f},{gb:.1f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_cpu_gpu_parity_agx_and_shells(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required for GPU/CPU parity")
        out = Path("/tmp/bob-runs/proc3d-micro2b-parity")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for view, label in ((0, "hero"), (1, "moss_closeup"), (2, "turf_closeup")):
                gpu_png = out / f"{label}_gpu.png"
                cpu_png = out / f"{label}_cpu.png"
                r_gpu = subprocess.run(
                    [str(BOB), "render", "--gpu", "--set", f"view={view}", "--size", "160x90",
                     "--spp", "16", "--out", str(gpu_png), str(CASE)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_gpu.returncode, 0, f"GPU render failed ({label}):\n{r_gpu.stderr}")
                self.assertIn("backend=metal", r_gpu.stderr + r_gpu.stdout)
                r_cpu = subprocess.run(
                    [str(BOB), "render", "--cpu", "--set", f"view={view}", "--size", "160x90",
                     "--spp", "16", "--out", str(cpu_png), str(CASE)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(r_cpu.returncode, 0, f"CPU render failed ({label}):\n{r_cpu.stderr}")
                _, _, g_rgb = rgb_bytes(gpu_png)
                _, _, c_rgb = rgb_bytes(cpu_png)
                mae, psnr = metrics(g_rgb, c_rgb)
                self.assertGreater(max(g_rgb) - min(g_rgb), 40, f"flat GPU render on {label}")
                self.assertLessEqual(mae, 6.5, f"MAE too high on {label}: {mae:.2f} (PSNR={psnr:.1f} dB)")
                self.assertGreaterEqual(psnr, 25.0, f"PSNR too low on {label}: {psnr:.1f} dB (MAE={mae:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
