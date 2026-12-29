#!/usr/bin/env python3
"""Strict AAA visual judge calibration & unit test suite (<3s, offline, zero external deps).

Validates:
  1. New detectors (coarse_bristle_shell, synthetic_noise_contour, missing_contact_ao)
     with synthetic positive & negative PNG fixtures.
  2. --ref mode via tools/shader_agent/analyze_ref.py (palette dE > 12, fft_micro_deficit,
     perceptual_distance > 0.30 penalties & self-ref zero-penalty baseline).
  3. Recalibrated CG/old-game/plastic/bristle composite ceiling (<= 6.0/10, guaranteed FAIL).
  4. JSON schema compatibility (score, composite, vision, flags, ref_metrics, exit code 2).

Usage: python3 bench/test_visual_judge_strict.py
License: MIT.
"""

from __future__ import annotations

import json
import math
import platform
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUDGE_PY = ROOT / "tools" / "visual_judge" / "judge.py"
sys.path.insert(0, str(JUDGE_PY.parent))
import judge  # noqa: E402


def write_rgb_png(path: Path, width: int, height: int, pixels_rgb: list[tuple[int, int, int]]) -> None:
    """Write an 8-bit RGB PNG using only Python stdlib."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows = []
    for y in range(height):
        row = bytearray([0])
        base = y * width
        for x in range(width):
            r, g, b = pixels_rgb[base + x]
            row.extend((r & 0xFF, g & 0xFF, b & 0xFF))
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def make_bristle_shell_png(path: Path, w: int = 256, h: int = 192) -> None:
    """Synthetic sparse vertical dark bristles on flat soil (scrub-brush shell artifact)."""
    px: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            # Soil background with sparse 1px vertical dark bristles spaced 5px apart in lower half
            base = (128, 114, 92)
            if y >= h // 3 and (x % 5 == 0) and ((y + (x * 3) % 7) % 14 < 10):
                px.append((58, 52, 40))
            else:
                px.append(base)
    write_rgb_png(path, w, h, px)


def make_synthetic_contour_png(path: Path, w: int = 256, h: int = 192) -> None:
    """Synthetic smooth rock faces with thin dark procedural contour/Voronoi lines."""
    px: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            # Smooth stone base with thin 1px dark contour bands every 14px + diagonal cracks
            v = 148
            contour_h = (y + int(3.0 * math.sin(x * 0.08))) % 14 == 0
            contour_d = (x + y) % 19 == 0
            if contour_h or contour_d:
                v = 72
            px.append((v, v, v - 4))
    write_rgb_png(path, w, h, px)


def make_contact_ao_png(path: Path, with_ao: bool, w: int = 256, h: int = 192) -> None:
    """Synthetic bright rock block sitting on midtone ground, with or without dark contact AO."""
    px: list[tuple[int, int, int]] = []
    seam_y = int(h * 0.62)
    for y in range(h):
        for x in range(w):
            in_block_x = int(w * 0.12) <= x <= int(w * 0.88)
            if in_block_x and int(h * 0.25) <= y < seam_y:
                # Bright rock face
                v = 175
                if with_ao and seam_y - y <= 3:
                    v = 16
                px.append((v, v - 2, v - 5))
            elif y >= seam_y:
                # Midtone ground
                v = 108
                if with_ao and in_block_x and (y - seam_y) <= 3:
                    v = 14
                px.append((v, v - 4, v - 12))
            else:
                # Sky
                px.append((135, 148, 162))
    write_rgb_png(path, w, h, px)


def make_highfreq_ref_png(path: Path, w: int = 128, h: int = 128) -> None:
    """Synthetic high-frequency rich photographic-like multi-scale texture reference."""
    px: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            # Deterministic pseudo-random micro-grain + macro variation
            hval = ((x * 374761393 + y * 668265263) ^ (x * y * 1274126177)) & 0xFFFFFFFF
            hval = ((hval ^ (hval >> 13)) * 1274126177) & 0xFFFFFFFF
            micro = ((hval >> 16) & 0xFF) / 255.0
            macro = 0.5 + 0.35 * math.sin(x * 0.08) * math.cos(y * 0.07)
            r = int(max(10, min(245, 55 + 95 * macro + 85 * micro)))
            g = int(max(10, min(245, 65 + 90 * macro + 80 * micro)))
            b = int(max(10, min(245, 45 + 70 * macro + 70 * micro)))
            px.append((r, g, b))
    write_rgb_png(path, w, h, px)


def make_blurry_lowfreq_png(path: Path, w: int = 128, h: int = 128) -> None:
    """Smooth low-frequency blurry render (same general green-brown tone, zero micro FFT)."""
    px: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            macro = 0.5 + 0.35 * math.sin(x * 0.08) * math.cos(y * 0.07)
            r = int(max(10, min(245, 95 + 85 * macro)))
            g = int(max(10, min(245, 102 + 80 * macro)))
            b = int(max(10, min(245, 78 + 65 * macro)))
            px.append((r, g, b))
    write_rgb_png(path, w, h, px)


def make_off_palette_png(path: Path, w: int = 128, h: int = 128) -> None:
    """High-frequency image with completely wrong magenta/cyan palette (palette_dE >> 12)."""
    px: list[tuple[int, int, int]] = []
    for y in range(h):
        for x in range(w):
            hval = ((x * 374761393 + y * 668265263) ^ (x * y * 1274126177)) & 0xFFFFFFFF
            micro = ((hval >> 16) & 0xFF) / 255.0
            r = int(max(10, min(245, 180 + 60 * micro)))
            g = int(max(10, min(245, 25 + 45 * micro)))
            b = int(max(10, min(245, 195 + 50 * micro)))
            px.append((r, g, b))
    write_rgb_png(path, w, h, px)


def test_detector_registry_and_cg_cap() -> None:
    """Verify new detector registrations, JSON compatibility, and <= 6.0 CG cap."""
    new_flags = ("coarse_bristle_shell", "synthetic_noise_contour", "missing_contact_ao")
    for flag in new_flags:
        assert flag in judge.RELIEF_SLOP_FLAGS, flag
        assert flag in judge.CG_SLOP_FLAGS, flag
        assert flag in judge.SLOP_PROMPTS, flag
        assert flag in judge.FLAG_THRESHOLDS, flag
        assert flag in judge.FIX_HINTS, flag

    ok_vis = {"overall_score": 0.80, "aesthetic_10": 9.0, "is_utility": False, "elapsed_ms": 15.0}
    ok_vlm = {
        "model": "test",
        "axes": {
            "organic_realism": 8.6,
            "anatomy_silhouette": 8.5,
            "material_microdetail": 8.4,
            "lighting_composition": 8.7,
        },
        "slop_flags": [],
        "flag_probs": {},
        "elapsed_ms": 90.0,
    }

    # Clean AAA photorealistic render must PASS and expose all JSON compatibility fields
    res_ok = judge.evaluate_gate(ok_vis, ok_vlm)
    assert res_ok["passed"] is True and res_ok["verdict"] == "PASS", res_ok
    for key in ("score", "composite", "composite_10", "vision", "flags", "slop_flags", "ref_metrics", "deterministic_detectors"):
        assert key in res_ok, f"missing key {key}"
    assert res_ok["score"] == res_ok["composite"] == res_ok["composite_10"] >= 7.5
    assert res_ok["flags"] == res_ok["slop_flags"] == []

    # ANY CG/old-game/plastic/bristle/contour/AO flag MUST cap composite <= 6.0 and FAIL
    for flag in ("clay_look", "coarse_bristle_shell", "synthetic_noise_contour", "missing_contact_ao"):
        bad_vlm = dict(ok_vlm, slop_flags=[flag])
        res = judge.evaluate_gate(ok_vis, bad_vlm)
        assert res["passed"] is False and res["verdict"] == "FAIL", res
        assert res["composite"] <= 6.0, f"{flag} did not cap composite <= 6.0: {res['composite']}"
        assert flag in res["flags"], res

    # Low organic_realism (<6.0) or material_microdetail (<6.0) must cap composite <= 6.0 even without flags
    cg_axis_vlm = dict(ok_vlm, axes={
        "organic_realism": 5.8,
        "anatomy_silhouette": 9.0,
        "material_microdetail": 9.0,
        "lighting_composition": 9.0,
    })
    res_cg = judge.evaluate_gate(ok_vis, cg_axis_vlm)
    assert res_cg["passed"] is False and res_cg["composite"] <= 6.0, res_cg


def test_deterministic_detectors() -> None:
    """Verify deterministic image detectors on synthetic positive and negative fixtures."""
    with tempfile.TemporaryDirectory(prefix="bob-judge-strict-") as tmp:
        td = Path(tmp)

        bristle_img = td / "bristle.png"
        make_bristle_shell_png(bristle_img)
        d_bristle = judge.compute_deterministic_detectors(bristle_img)
        assert d_bristle["coarse_bristle_shell"]["triggered"] is True, d_bristle
        assert "coarse_bristle_shell" in d_bristle["triggered_flags"], d_bristle

        contour_img = td / "contour.png"
        make_synthetic_contour_png(contour_img)
        d_contour = judge.compute_deterministic_detectors(contour_img)
        assert d_contour["synthetic_noise_contour"]["triggered"] is True, d_contour
        assert "synthetic_noise_contour" in d_contour["triggered_flags"], d_contour

        no_ao_img = td / "block_no_ao.png"
        make_contact_ao_png(no_ao_img, with_ao=False)
        d_no_ao = judge.compute_deterministic_detectors(no_ao_img)
        assert d_no_ao["missing_contact_ao"]["triggered"] is True, d_no_ao
        assert "missing_contact_ao" in d_no_ao["triggered_flags"], d_no_ao

        with_ao_img = td / "block_with_ao.png"
        make_contact_ao_png(with_ao_img, with_ao=True)
        d_with_ao = judge.compute_deterministic_detectors(with_ao_img)
        assert d_with_ao["missing_contact_ao"]["triggered"] is False, d_with_ao
        assert "missing_contact_ao" not in d_with_ao["triggered_flags"], d_with_ao

        # Natural high-frequency textured reference should NOT trigger coarse_bristle_shell or missing_contact_ao
        ref_img = td / "natural_ref.png"
        make_highfreq_ref_png(ref_img)
        d_ref = judge.compute_deterministic_detectors(ref_img)
        assert d_ref["coarse_bristle_shell"]["triggered"] is False, d_ref
        assert d_ref["missing_contact_ao"]["triggered"] is False, d_ref


def test_ref_mode_penalties() -> None:
    """Verify --ref integration via tools/shader_agent/analyze_ref.py."""
    with tempfile.TemporaryDirectory(prefix="bob-judge-ref-") as tmp:
        td = Path(tmp)
        ref_img = td / "ref_photo.png"
        blur_img = td / "blur_render.png"
        offpal_img = td / "offpal_render.png"
        make_highfreq_ref_png(ref_img)
        make_blurry_lowfreq_png(blur_img)
        make_off_palette_png(offpal_img)

        # 1. Self-reference: zero drift, zero penalty
        rm_self = judge.compute_ref_metrics(ref_img, ref_img)
        assert rm_self["palette_dE"] == 0.0, rm_self
        assert rm_self["fft_micro_deficit"] is False, rm_self
        assert rm_self["perceptual_distance"] == 0.0, rm_self
        assert rm_self["total_penalty"] == 0.0 and rm_self["violations"] == [], rm_self

        # 2. Blurry render vs sharp ref: must detect fft_micro_deficit and penalize composite <= 6.0
        rm_blur = judge.compute_ref_metrics(blur_img, ref_img)
        assert rm_blur["fft_micro_deficit"] is True, rm_blur
        assert rm_blur["penalties"]["fft_micro"] > 0.0, rm_blur
        assert rm_blur["total_penalty"] > 0.0, rm_blur

        ok_vis = {"overall_score": 0.70, "aesthetic_10": 8.5, "is_utility": False, "elapsed_ms": 15.0}
        ok_vlm = {
            "model": "test",
            "axes": {
                "organic_realism": 8.4,
                "anatomy_silhouette": 8.4,
                "material_microdetail": 8.4,
                "lighting_composition": 8.4,
            },
            "slop_flags": [],
            "flag_probs": {},
            "elapsed_ms": 50.0,
        }
        gate_blur = judge.evaluate_gate(ok_vis, ok_vlm, ref_metrics=rm_blur)
        assert gate_blur["passed"] is False and gate_blur["composite"] <= 6.0, gate_blur
        assert gate_blur["ref_metrics"]["fft_micro_deficit"] is True

        # 3. Off-palette render: palette_dE > 12 and perceptual_distance > 0.30
        rm_pal = judge.compute_ref_metrics(offpal_img, ref_img)
        assert rm_pal["palette_dE"] > 12.0, rm_pal
        assert rm_pal["perceptual_distance"] > 0.30, rm_pal
        assert rm_pal["penalties"]["palette"] > 0.0, rm_pal
        assert rm_pal["penalties"]["perceptual"] > 0.0, rm_pal
        gate_pal = judge.evaluate_gate(ok_vis, ok_vlm, ref_metrics=rm_pal)
        assert gate_pal["passed"] is False and gate_pal["composite"] <= 6.0, gate_pal


def test_cli_ref_and_exit_code() -> None:
    """Verify end-to-end CLI with --ref, JSON keys, and exit code 2 on FAIL."""
    if platform.system() != "Darwin":
        print("SKIP CLI --ref test (requires macOS 15+)")
        return

    with tempfile.TemporaryDirectory(prefix="bob-judge-cli-") as tmp:
        td = Path(tmp)
        ref_img = td / "ref.png"
        bristle_img = td / "bristle.png"
        make_highfreq_ref_png(ref_img)
        make_bristle_shell_png(bristle_img)

        proc = subprocess.run(
            [sys.executable, str(JUDGE_PY), str(bristle_img), "--ref", str(ref_img), "--vision-only", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 2, f"expected exit code 2 on FAIL, got {proc.returncode}: {proc.stderr}"
        data = json.loads(proc.stdout)
        for key in ("score", "composite", "composite_10", "vision", "flags", "slop_flags", "ref_metrics", "deterministic_detectors"):
            assert key in data, f"missing JSON key {key}"
        assert data["passed"] is False and data["verdict"] == "FAIL", data
        assert data["composite"] <= 6.0, data
        assert "coarse_bristle_shell" in data["flags"], data["flags"]
        assert data["ref_metrics"] is not None and data["ref_metrics"]["total_penalty"] > 0.0, data["ref_metrics"]


def main() -> int:
    test_detector_registry_and_cg_cap()
    test_deterministic_detectors()
    test_ref_mode_penalties()
    test_cli_ref_and_exit_code()
    print("PASS test_visual_judge_strict")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
