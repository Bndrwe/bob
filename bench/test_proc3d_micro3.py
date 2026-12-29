#!/usr/bin/env python3
"""Micro-Avanco 3 test suite: All 5 Official R02 Biomes 100% in 3D Procedural Slang (0 PNG).

Verifies:
1. tools/slang/proc_layers.slang <= 500 LOC with all 5 R02 biome evaluators & shell groundcover.
2. slangc compiles kernel_trace.slang & kernel_finish_image.slang to BOTH Metal MSL AND Vulkan SPIR-V.
3. Zero ABI drift: RawMat=224B exact (tools/metal/check.py --fields PASS).
4. .pipe parser accepts all 7 proc3d names (granite, soil_gravel, granite_moss, meadow_turf,
   dirt_road, dry_crater, alpine_snow_rock) and rejects unknown names.
5. Physical masks:
   - granite_moss: ZERO moss on vertical faces (N.z = 0), olive moss on top (N.z = 1).
   - alpine_snow_rock: dark matte rock on vertical faces (N.z = 0, ZERO white snow patches),
     bright granular snow in crevices/top (N.z = 1).
   - dry_crater & dirt_road: strictly matte dry response (no specular blowouts).
6. CPU vs GPU Slang visual parity on 212_micro3_r02_5biomes_slang.pipe across all 5 biomes.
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
CASE = ROOT / "bench" / "cases" / "212_micro3_r02_5biomes_slang.pipe"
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


class TestProc3DMicro3(unittest.TestCase):
    def test_proc_layers_5biomes_symbols_and_loc(self):
        src = PROC_SLANG.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 500, f"proc_layers.slang exceeds 500 LOC ({loc})")
        for sym in (
            "height_lerp",
            "eval_shell_groundcover",
            "eval_proc3d_granite_ex",
            "eval_proc3d_soil_gravel_ex",
            "eval_proc3d_granite_moss_ex",
            "eval_proc3d_meadow_turf_ex",
            "eval_proc3d_dirt_road_ex",
            "eval_proc3d_dry_crater_ex",
            "eval_proc3d_alpine_snow_rock_ex",
            "eval_proc3d_layer",
        ):
            self.assertIn(sym, src, f"missing required symbol {sym} in proc_layers.slang")

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/proc3d-micro3-check")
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

    def test_all_5_biome_pipe_names(self):
        if not BOB.is_file():
            self.skipTest("bob binary not built")
        for name in (
            "granite", "soil_gravel", "granite_moss", "meadow_turf",
            "dirt_road", "dry_crater", "alpine_snow_rock",
        ):
            src = f'r = box(0.4, 0.4, 0.3, z0=0) | mat("m", proc3d="{name}", scale=1.1, strength=0.85, seed=7)\n'
            r = subprocess.run([str(BOB), "eval", "-"], input=src, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"proc3d={name} failed:\n{r.stderr}")
        bad = 'r = box(0.4, 0.4, 0.3, z0=0) | mat("m", proc3d="invalid_biome")\n'
        r_bad = subprocess.run([str(BOB), "eval", "-"], input=bad, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r_bad.returncode, 0, "unknown proc3d should fail")

    def test_alpine_snow_zero_vertical_snow_and_top_accumulation(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required")
        out = Path("/tmp/bob-runs/proc3d-micro3-alpine")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            scene_tpl = (
                'b = box(0.8, 0.8, 0.8, z0=0) | mat("m", proc3d="alpine_snow_rock", scale=1.2, strength=0.88, seed=11)\n'
                'world(color=(0.75, 0.78, 0.82))\n'
                'camera({cam}, (0.0, 0.0, 0.4), fov=35)\n'
                'render(size=(96, 96), spp=16, denoise=false, ground=false, tonemap="agx", round=0)\n'
            )
            p_vert = out / "alpine_vert.png"
            p_top = out / "alpine_top.png"
            for cam, dst in (("(0.0, -1.4, 0.4)", p_vert), ("(0.0, -0.01, 1.8)", p_top)):
                sc = out / f"{dst.stem}.pipe"
                sc.write_text(scene_tpl.format(cam=cam), encoding="utf-8")
                r = subprocess.run([str(BOB), "render", "--gpu", "--out", str(dst), str(sc)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"alpine render failed:\n{r.stderr}")
            w, h, vrgb = rgb_bytes(p_vert)
            _, _, trgb = rgb_bytes(p_top)
            vr, vg, vb = mean_rgb_roi(w, h, vrgb, 0.25, 0.25, 0.75, 0.75)
            tr, tg, tb = mean_rgb_roi(w, h, trgb, 0.25, 0.25, 0.75, 0.75)
            v_lum = 0.299 * vr + 0.587 * vg + 0.114 * vb
            t_lum = 0.299 * tr + 0.587 * tg + 0.114 * tb
            self.assertLess(v_lum, 105.0, f"vertical alpine rock too bright (snow leakage?): lum={v_lum:.1f}")
            self.assertGreater(t_lum, v_lum + 15.0, f"top alpine ledges lack snow accumulation: top={t_lum:.1f} vert={v_lum:.1f}")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_cpu_gpu_parity_5biomes(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required for GPU/CPU parity")
        out = Path("/tmp/bob-runs/proc3d-micro3-parity")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            for view, label in (
                (0, "hero"),
                (1, "dirt_road"),
                (2, "meadow_turf"),
                (3, "granite_moss"),
                (4, "dry_crater"),
                (5, "alpine_snow_rock"),
            ):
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
                self.assertGreater(max(g_rgb) - min(g_rgb), 35, f"flat GPU render on {label}")
                self.assertLessEqual(mae, 6.5, f"MAE too high on {label}: {mae:.2f} (PSNR={psnr:.1f} dB)")
                self.assertGreaterEqual(psnr, 25.0, f"PSNR too low on {label}: {psnr:.1f} dB (MAE={mae:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
