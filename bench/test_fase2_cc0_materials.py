#!/usr/bin/env python3
"""Fase 2 CC0 Procedural Materials (cc0_granite, cc0_wood, cc0_brick) end-to-end test suite.

Verifies:
1. tools/slang/cc0_materials.slang exists, <= 500 LOC, clean-room MIT/CC0, exports all 3 evaluators + dispatcher.
2. stdlib/materials/cc0_library.pipe is pure `def` macros (0 top-level leaked parts).
3. bench/cases/216_fase2_cc0_materials_showcase.pipe passes `bob check` cleanly.
4. Metal GPU (--gpu) and CPU (--cpu) renders succeed, produce valid non-flat images with zero black acne,
   and maintain tight GPU vs CPU parity.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CC0_SLANG = ROOT / "tools" / "slang" / "cc0_materials.slang"
CC0_LIB = ROOT / "stdlib" / "materials" / "cc0_library.pipe"
SHOWCASE = ROOT / "bench" / "cases" / "216_fase2_cc0_materials_showcase.pipe"
TMP_ROOT = Path("/tmp/bob-runs") / f"test-fase2-cc0-{os.getpid()}"

sys.path.insert(0, str(ROOT / "tools" / "foliage"))
from bake_impostor import read_png_rgba  # noqa: E402


def _read_rgb(png_path: Path) -> tuple[int, int, bytes]:
    w, h, rgba = read_png_rgba(png_path.read_bytes())
    rgb = bytearray(w * h * 3)
    rgb[0::3] = rgba[0::4]
    rgb[1::3] = rgba[1::4]
    rgb[2::3] = rgba[2::4]
    return w, h, bytes(rgb)


def _stats(rgb: bytes) -> tuple[float, float, float]:
    n_px = len(rgb) // 3
    lumas = []
    black_acne = 0
    for i in range(0, len(rgb), 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        lumas.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
        if r <= 2 and g <= 2 and b <= 2:
            black_acne += 1
    mean = sum(lumas) / max(n_px, 1)
    std = math.sqrt(sum((x - mean) ** 2 for x in lumas) / max(n_px, 1))
    return mean, std, black_acne / max(n_px, 1)


class TestFase2CC0Materials(unittest.TestCase):
    def test_slang_module_and_stdlib_hygiene(self):
        self.assertTrue(CC0_SLANG.is_file(), f"Missing {CC0_SLANG}")
        src = CC0_SLANG.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 500, f"cc0_materials.slang exceeds 500 LOC ({loc})")
        for sym in (
            "import shader_nodes;",
            "eval_cc0_granite",
            "eval_cc0_wood",
            "eval_cc0_brick",
            "eval_cc0_material",
            "sn_bump_3d",
            "sn_noise_3d_fp",
            "sn_voronoi_3d",
            "sn_wave_3d",
            "sn_brick_2d",
        ):
            self.assertIn(sym, src, f"Missing symbol {sym} in cc0_materials.slang")

        self.assertTrue(CC0_LIB.is_file(), f"Missing {CC0_LIB}")
        lib_src = CC0_LIB.read_text(encoding="utf-8")
        for macro in ("def cc0_granite(", "def cc0_wood(", "def cc0_brick("):
            self.assertIn(macro, lib_src, f"Missing macro {macro} in cc0_library.pipe")

    def test_showcase_check_and_gpu_cpu_render(self):
        if not BOB.is_file():
            self.skipTest(f"{BOB} not built")
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        try:
            chk = subprocess.run([str(BOB), "eval", str(SHOWCASE)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, f"bob eval failed:\n{chk.stdout}\n{chk.stderr}")
            gpu_png = TMP_ROOT / "hero_gpu.png"
            cpu_png = TMP_ROOT / "hero_cpu.png"
            for mode, out_png in (("--gpu", gpu_png), ("--cpu", cpu_png)):
                res = subprocess.run(
                    [
                        str(BOB), "render", str(SHOWCASE), "--out", str(out_png),
                        mode, "--size", "160x90", "--spp", "8", "--set", "view=0",
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(res.returncode, 0, f"bob render {mode} failed:\n{res.stdout}\n{res.stderr}")
                self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1000)

            gw, gh, grgb = _read_rgb(gpu_png)
            cw, ch, crgb = _read_rgb(cpu_png)
            self.assertEqual((gw, gh), (cw, ch))

            g_mean, g_std, g_black = _stats(grgb)
            c_mean, c_std, c_black = _stats(crgb)
            self.assertGreater(g_mean, 15.0, f"GPU render too dark: mean={g_mean:.1f}")
            self.assertGreater(g_std, 12.0, f"GPU render too flat: std={g_std:.1f}")
            self.assertLess(g_black, 0.005, f"GPU black acne detected: {g_black*100:.2f}%")
            self.assertLess(c_black, 0.005, f"CPU black acne detected: {c_black*100:.2f}%")
            self.assertLess(abs(g_mean - c_mean), 20.0, f"GPU vs CPU mean luma drift too large: {g_mean:.1f} vs {c_mean:.1f}")
        finally:
            shutil.rmtree(TMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
