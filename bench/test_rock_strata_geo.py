"""Tests for stdlib/geo/rock_strata.pipe, bench/cases/210_rock_strata_geo.pipe,
and tools/shader_agent/analyze_ref.py (determinism, WT=ok, lint=0, 3 distinct seeds,
strata/scale/talus params, and ShaderAgent reference/render analysis)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_210 = ROOT / "bench" / "cases" / "210_rock_strata_geo.pipe"
ANALYZE_REF = ROOT / "tools" / "shader_agent" / "analyze_ref.py"


def _write_rgb_png(path: Path, w: int, h: int, rgb: bytes) -> None:
    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(rgb[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class RockStrataGeoTests(unittest.TestCase):
    def run_bob(self, *args: str, script: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=str(ROOT),
            timeout=120,
        )

    def test_determinism_identical_glb_and_metrics(self) -> None:
        script = (
            'include("stdlib/geo/rock_strata.pipe")\n'
            "r = rock_outcrop(seed=47, strata=4, scale=1.0, talus=12)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            glb1 = Path(td) / "r1.glb"
            glb2 = Path(td) / "r2.glb"
            p1 = self.run_bob("eval", "--json", "--out", str(glb1), "-", script=script)
            p2 = self.run_bob("eval", "--json", "--out", str(glb2), "-", script=script)
            self.assertEqual(p1.returncode, 0, p1.stderr or p1.stdout)
            self.assertEqual(p2.returncode, 0, p2.stderr or p2.stdout)
            d1 = json.loads(p1.stdout)["parts"]["r"]
            d2 = json.loads(p2.stdout)["parts"]["r"]
            self.assertEqual(d1["faces"], d2["faces"])
            self.assertEqual(d1["volume"], d2["volume"])
            self.assertEqual(d1["bbox_min"], d2["bbox_min"])
            self.assertEqual(d1["bbox_max"], d2["bbox_max"])
            self.assertEqual(
                hashlib.sha256(glb1.read_bytes()).hexdigest(),
                hashlib.sha256(glb2.read_bytes()).hexdigest(),
                "rock_outcrop(seed=47) must be byte-deterministic",
            )

    def test_single_outcrop_watertight_grounded_and_lint_zero(self) -> None:
        script = (
            'include("stdlib/geo/rock_strata.pipe")\n'
            "r = rock_outcrop(seed=47, strata=4, scale=1.0, talus=12)\n"
        )
        r = self.run_bob("eval", "--json", "--lint", "-", script=script)
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        doc = json.loads(r.stdout)
        self.assertTrue(doc["ok"])
        part = doc["parts"]["r"]
        self.assertTrue(part["watertight"], "rock_outcrop must be watertight (WT=ok)")
        self.assertAlmostEqual(part["bbox_min"][2], 0.0, places=3)
        self.assertGreater(part["volume"], 0.05)
        self.assertTrue(doc["lint"]["ok"], f"expected lint=0, got: {doc['lint']}")
        self.assertEqual(doc["lint"]["issues"], [], f"expected 0 lint issues, got: {doc['lint']['issues']}")

    def test_three_seeds_produce_distinct_geometries(self) -> None:
        hashes: set[str] = set()
        sigs: set[tuple] = set()
        with tempfile.TemporaryDirectory() as td:
            for sd in (11, 47, 89):
                glb = Path(td) / f"s{sd}.glb"
                script = (
                    'include("stdlib/geo/rock_strata.pipe")\n'
                    f"r = rock_outcrop(seed={sd}, strata=4, scale=1.0, talus=12)\n"
                )
                r = self.run_bob("eval", "--json", "--out", str(glb), "-", script=script)
                self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
                part = json.loads(r.stdout)["parts"]["r"]
                self.assertTrue(part["watertight"], f"seed={sd} not watertight")
                self.assertAlmostEqual(part["bbox_min"][2], 0.0, places=3)
                hashes.add(hashlib.sha256(glb.read_bytes()).hexdigest())
                sigs.add((part["faces"], part["volume"], tuple(part["bbox_min"]), tuple(part["bbox_max"])))
        self.assertEqual(len(hashes), 3, "3 different seeds must produce 3 distinct GLBs")
        self.assertEqual(len(sigs), 3, "3 different seeds must produce 3 distinct geometries")

    def test_parameters_strata_scale_and_talus(self) -> None:
        script = (
            'include("stdlib/geo/rock_strata.pipe")\n'
            "no_talus = rock_outcrop(seed=47, strata=4, scale=1.0, talus=0)\n"
            "with_talus = rock_outcrop(seed=47, strata=4, scale=1.0, talus=12)\n"
            "scaled = rock_outcrop(seed=47, strata=4, scale=1.5, talus=0)\n"
            "low_strata = rock_outcrop(seed=47, strata=2, scale=1.0, talus=0)\n"
            "hi_strata = rock_outcrop(seed=47, strata=5, scale=1.0, talus=0)\n"
        )
        r = self.run_bob("eval", "--json", "-", script=script)
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        parts = json.loads(r.stdout)["parts"]
        for name, p in parts.items():
            self.assertTrue(p["watertight"], f"{name} must be watertight")
            self.assertAlmostEqual(p["bbox_min"][2], 0.0, places=3)
        self.assertGreater(parts["with_talus"]["faces"], parts["no_talus"]["faces"])
        self.assertGreater(parts["with_talus"]["components"], parts["no_talus"]["components"])
        ratio_h = parts["scaled"]["bbox_max"][2] / parts["no_talus"]["bbox_max"][2]
        self.assertAlmostEqual(ratio_h, 1.5, delta=0.12)
        self.assertGreater(parts["hi_strata"]["faces"], parts["low_strata"]["faces"])

    def test_showcase_210_wt_and_lint_zero(self) -> None:
        r = self.run_bob("eval", "--json", "--lint", str(CASE_210))
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        doc = json.loads(r.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual(set(doc["parts"].keys()), {"outcrop_s11", "outcrop_s47", "outcrop_s89"})
        for name, p in doc["parts"].items():
            self.assertTrue(p["watertight"], f"{name} not watertight")
            self.assertAlmostEqual(p["bbox_min"][2], 0.0, places=3)
        self.assertTrue(doc["lint"]["ok"], f"showcase 210 lint failed: {doc['lint']}")
        self.assertEqual(doc["lint"]["issues"], [], f"showcase 210 lint issues: {doc['lint']['issues']}")

    def test_analyze_ref_cli_and_metrics(self) -> None:
        w = h = 64
        # Image A: horizontal sedimentary stripes (warm stone palette)
        rgb_h = bytearray(w * h * 3)
        # Image B: vertical stripes (cool dark slate palette)
        rgb_v = bytearray(w * h * 3)
        for y in range(h):
            band_h = 175 if (y // 8) % 2 == 0 else 58
            for x in range(w):
                off = (y * w + x) * 3
                rgb_h[off] = min(255, band_h + (x % 5))
                rgb_h[off + 1] = min(255, int(band_h * 0.90))
                rgb_h[off + 2] = min(255, int(band_h * 0.78))

                band_v = 150 if (x // 8) % 2 == 0 else 36
                rgb_v[off] = int(band_v * 0.75)
                rgb_v[off + 1] = int(band_v * 0.85)
                rgb_v[off + 2] = band_v

        with tempfile.TemporaryDirectory() as td:
            img_h = Path(td) / "horiz.png"
            img_v = Path(td) / "vert.png"
            out_self = Path(td) / "self.json"
            out_diff = Path(td) / "diff.json"
            _write_rgb_png(img_h, w, h, bytes(rgb_h))
            _write_rgb_png(img_v, w, h, bytes(rgb_v))

            r_self = subprocess.run(
                [sys.executable, str(ANALYZE_REF), "--ref", str(img_h), "--render", str(img_h), "--size", "64", "--out", str(out_self)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_self.returncode, 0, r_self.stderr or r_self.stdout)
            d_self = json.loads(out_self.read_text(encoding="utf-8"))
            self.assertEqual(d_self["comparison"]["perceptual_distance"], 0.0)
            self.assertEqual(d_self["comparison"]["similarity_score"], 100.0)

            fft = d_self["ref"]["fft_bands"]
            self.assertAlmostEqual(fft["macro_frac"] + fft["meso_frac"] + fft["micro_frac"], 1.0, places=3)
            self.assertEqual(set(d_self["ref"]["palette_quantiles"].keys()), {"p05", "p25", "p50", "p75", "p95"})
            self.assertLess(abs(d_self["ref"]["sobel_strata"]["dominant_strata_deg"]), 15.0)
            self.assertGreater(d_self["ref"]["sobel_strata"]["horizontal_ratio"], 0.70)

            r_diff = subprocess.run(
                [sys.executable, str(ANALYZE_REF), "--ref", str(img_h), "--render", str(img_v), "--size", "64", "--out", str(out_diff)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_diff.returncode, 0, r_diff.stderr or r_diff.stdout)
            d_diff = json.loads(out_diff.read_text(encoding="utf-8"))
            self.assertGreater(d_diff["comparison"]["perceptual_distance"], 0.15)
            self.assertGreater(d_diff["comparison"]["strata_angle_delta_deg"], 60.0)
            self.assertLess(d_diff["render"]["sobel_strata"]["horizontal_ratio"], 0.30)


if __name__ == "__main__":
    unittest.main()
