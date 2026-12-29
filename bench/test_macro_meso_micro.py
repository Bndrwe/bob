#!/usr/bin/env python3
"""Frente B test suite: Macro -> Meso -> Micro PBR AAA (Band-Limiting + Specular AA + SurfaceContext).

Verifies:
1. tools/slang/proc_layers.slang <= 500 LOC with Pillar 1 & 2 symbols
   (band_weight, specular_aa_roughness, SurfaceContext, make_surface_context).
2. slangc compiles kernel_trace.slang to BOTH Metal MSL AND Vulkan SPIR-V.
3. Zero ABI drift: RawMat=224B exact (tools/metal/check.py --fields PASS).
4. .pipe parser accepts weathering=, moisture=, strata_angle= on proc3d materials
   and remains 100% retrocompatible when omitted.
5. Physical cascade verification:
   - moisture=0.85 darkens linear albedo vs moisture=0.0 (porous absorption).
   - weathering=0.8 alters weathered rock vs weathering=0.1.
   - strata_angle rotates bedding plane cleanly.
6. Band-limiting & Specular AA verification:
   - 30cm close-up preserves high micro-frequency detail (high local Laplacian/gradient variance).
   - 5m vs 40m view remains clean and non-flat with CPU/GPU parity.
7. CPU vs GPU Slang parity on 214_frente_b_macro_meso_micro.pipe across all 3 views.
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
CASE = ROOT / "bench" / "cases" / "214_frente_b_macro_meso_micro.pipe"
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


def mean_luma_roi(w: int, h: int, rgb: bytes, x0: float, y0: float, x1: float, y1: float) -> float:
    ix0, ix1 = int(w * x0), int(w * x1)
    iy0, iy1 = int(h * y0), int(h * y1)
    total = 0.0
    n = 0
    for y in range(iy0, iy1):
        row = y * w * 3
        for x in range(ix0, ix1):
            i = row + x * 3
            total += 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2]
            n += 1
    return total / max(n, 1)


def hf_energy(w: int, h: int, rgb: bytes) -> float:
    """Mean absolute horizontal+vertical luminance gradient (proxy for micro-detail sharpness)."""
    s = 0.0
    n = 0
    for y in range(h - 1):
        r0 = y * w * 3
        r1 = (y + 1) * w * 3
        for x in range(w - 1):
            i = r0 + x * 3
            l00 = 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2]
            j = i + 3
            l10 = 0.299 * rgb[j] + 0.587 * rgb[j + 1] + 0.114 * rgb[j + 2]
            k = r1 + x * 3
            l01 = 0.299 * rgb[k] + 0.587 * rgb[k + 1] + 0.114 * rgb[k + 2]
            s += abs(l10 - l00) + abs(l01 - l00)
            n += 1
    return s / max(n, 1)


class TestMacroMesoMicro(unittest.TestCase):
    def test_slang_symbols_and_loc(self):
        src = PROC_SLANG.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 500, f"proc_layers.slang exceeds 500 LOC ({loc})")
        for sym in (
            "struct SurfaceContext",
            "band_weight",
            "specular_aa_roughness",
            "make_surface_context",
            "apply_surface_context",
        ):
            self.assertIn(sym, src, f"missing required symbol {sym} in proc_layers.slang")

    def test_slang_compile_metal_and_spirv(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")
        out = Path("/tmp/bob-runs/frente-b-slang-check")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            src = SLANG_DIR / "kernel_trace.slang"
            for target, extra, ext in (
                ("metal", [], "metal"),
                ("spirv", ["-profile", "spirv_1_5+spvRayQueryKHR"], "spv"),
            ):
                dst = out / f"trace.{ext}"
                r = subprocess.run(
                    [slangc, str(src), "-I", str(SLANG_DIR), "-target", target,
                     *extra, "-entry", "trace_pixels", "-stage", "compute", "-o", str(dst)],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(r.returncode, 0, f"slangc {target} failed:\n{r.stderr[:800]}")
                self.assertTrue(dst.is_file() and dst.stat().st_size > 0)
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_abi_rawmat_224b(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "metal" / "check.py"), "--fields"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"check.py --fields failed:\n{r.stderr or r.stdout}")

    def test_pipe_params_parse_and_defaults(self):
        if not BOB.is_file():
            self.skipTest("bob binary not built")
        cases = (
            'r = box(0.5, 0.5, 0.4, z0=0) | mat("m", proc3d="granite")\n',
            'r = box(0.5, 0.5, 0.4, z0=0) | mat("m", proc3d="granite", weathering=0.8, moisture=0.85, strata_angle=25)\n',
            'r = box(0.5, 0.5, 0.4, z0=0) | mat("m", proc3d="dry_crater", weathering=0.5, moisture=0.2, strata_angle=-15)\n',
        )
        for src in cases:
            r = subprocess.run([str(BOB), "eval", "-"], input=src, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"eval failed for:\n{src}\n{r.stderr}")

    def test_moisture_darkening_and_weathering_response(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required")
        out = Path("/tmp/bob-runs/frente-b-cascade-unit")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            tpl = (
                'b = box(0.9, 0.9, 0.5, z0=0) | mat("m", proc3d="granite", scale=1.4, strength=0.85, seed=7, {params})\n'
                'world(color=(0.75, 0.78, 0.82))\n'
                'light("area", at=(-1.5, -2.0, 2.2), look=(0, 0, 0.25), size=(1.0, 1.0), power=160)\n'
                'camera((0.0, -1.6, 0.9), (0.0, 0.0, 0.25), fov=35)\n'
                'render(size=(96, 96), spp=16, denoise=false, ground=false, tonemap="agx", round=0)\n'
            )
            pngs = {}
            for tag, params in (
                ("dry", "weathering=0.1, moisture=0.0, strata_angle=0"),
                ("weathered", "weathering=0.8, moisture=0.2, strata_angle=0"),
                ("wet", "weathering=0.8, moisture=0.85, strata_angle=0"),
                ("tilted", "weathering=0.1, moisture=0.0, strata_angle=35"),
            ):
                sc = out / f"{tag}.pipe"
                dst = out / f"{tag}.png"
                sc.write_text(tpl.format(params=params), encoding="utf-8")
                r = subprocess.run([str(BOB), "render", "--gpu", "--out", str(dst), str(sc)],
                                   cwd=ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f"render {tag} failed:\n{r.stderr}")
                pngs[tag] = rgb_bytes(dst)
            w, h, dry_rgb = pngs["dry"]
            _, _, wea_rgb = pngs["weathered"]
            _, _, wet_rgb = pngs["wet"]
            _, _, tilt_rgb = pngs["tilted"]
            dry_l = mean_luma_roi(w, h, dry_rgb, 0.30, 0.30, 0.70, 0.70)
            wea_l = mean_luma_roi(w, h, wea_rgb, 0.30, 0.30, 0.70, 0.70)
            wet_l = mean_luma_roi(w, h, wet_rgb, 0.30, 0.30, 0.70, 0.70)
            self.assertLess(wet_l, dry_l * 0.90, f"wet rock did not darken via porous absorption: wet={wet_l:.1f} dry={dry_l:.1f}")
            self.assertLess(wet_l, wea_l * 0.92, f"wet rock did not darken vs weathered rock: wet={wet_l:.1f} wea={wea_l:.1f}")
            mae_wea, _ = metrics(dry_rgb, wea_rgb)
            mae_tilt, _ = metrics(dry_rgb, tilt_rgb)
            self.assertGreater(mae_wea, 2.5, f"weathering=0.8 had negligible visual effect (MAE={mae_wea:.2f})")
            self.assertGreater(mae_tilt, 1.5, f"strata_angle=35 had negligible visual effect (MAE={mae_tilt:.2f})")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_cpu_gpu_parity_and_closeup_detail(self):
        if platform.system() != "Darwin" or not BOB.is_file():
            self.skipTest("macOS target/bob-metal required")
        out = Path("/tmp/bob-runs/frente-b-parity")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            hf_close = 0.0
            for view, label in (
                (0, "closeup_30cm"),
                (1, "bandlimit_5m_40m"),
                (2, "cascade_dry_wea_wet"),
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
                w, h, g_rgb = rgb_bytes(gpu_png)
                _, _, c_rgb = rgb_bytes(cpu_png)
                mae, psnr = metrics(g_rgb, c_rgb)
                self.assertGreater(max(g_rgb) - min(g_rgb), 35, f"flat GPU render on {label}")
                self.assertLessEqual(mae, 6.5, f"MAE too high on {label}: {mae:.2f} (PSNR={psnr:.1f} dB)")
                self.assertGreaterEqual(psnr, 25.0, f"PSNR too low on {label}: {psnr:.1f} dB (MAE={mae:.2f})")
                if view == 0:
                    hf_close = hf_energy(w, h, g_rgb)
            self.assertGreater(hf_close, 4.0, f"30cm close-up lacks sharp micro-grain detail: hf={hf_close:.2f}")
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
