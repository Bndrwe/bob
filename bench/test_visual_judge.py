#!/usr/bin/env python3
"""Fast offline regression test (<1s) for tools/visual_judge/judge.py (--vision-only + gate logic).

Usage: python3 bench/test_visual_judge.py
License: MIT.
"""

from __future__ import annotations

import json
import platform
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUDGE_PY = ROOT / "tools" / "visual_judge" / "judge.py"
sys.path.insert(0, str(JUDGE_PY.parent))
import judge  # noqa: E402


def write_solid_png(path: Path, width: int = 128, height: int = 128, rgb: tuple[int, int, int] = (128, 128, 128)) -> None:
    """Write a minimal valid RGB PNG using only Python stdlib (no Pillow required)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def test_gate_logic() -> None:
    ok_vis = {"overall_score": 0.75, "aesthetic_10": 8.75, "is_utility": False, "elapsed_ms": 20.0}
    ok_vlm = {
        "model": "test",
        "axes": {
            "organic_realism": 8.2,
            "anatomy_silhouette": 8.0,
            "material_microdetail": 7.8,
            "lighting_composition": 8.4,
        },
        "slop_flags": [],
        "flag_probs": {},
        "elapsed_ms": 100.0,
    }
    res_pass = judge.evaluate_gate(ok_vis, ok_vlm)
    assert res_pass["passed"] is True and res_pass["verdict"] == "PASS", res_pass
    assert res_pass["composite_10"] >= 7.5 and res_pass["min_axis"] >= 6.5

    # Any slop flag must FAIL even with high axis scores.
    slop_vlm = dict(ok_vlm, slop_flags=["clay_look"])
    res_slop = judge.evaluate_gate(ok_vis, slop_vlm)
    assert res_slop["passed"] is False and res_slop["verdict"] == "FAIL", res_slop
    assert any("clay_look" in f for f in res_slop["fixes"])

    # min_axis < 6.5 must FAIL even if composite >= 7.5.
    low_axis_vlm = dict(ok_vlm, axes={
        "organic_realism": 6.4,
        "anatomy_silhouette": 9.0,
        "material_microdetail": 9.0,
        "lighting_composition": 9.0,
    })
    res_axis = judge.evaluate_gate(ok_vis, low_axis_vlm)
    assert res_axis["passed"] is False and res_axis["verdict"] == "FAIL", res_axis

    # is_utility == True must FAIL even with high scores.
    util_vis = dict(ok_vis, is_utility=True)
    res_util = judge.evaluate_gate(util_vis, ok_vlm)
    assert res_util["passed"] is False and res_util["verdict"] == "FAIL", res_util


def test_vision_only_cli() -> None:
    if platform.system() != "Darwin":
        print("SKIP vision-only CLI check (requires macOS 15+)")
        return

    with tempfile.TemporaryDirectory(prefix="bob-judge-test-") as tmp:
        img = Path(tmp) / "flat_gray.png"
        write_solid_png(img)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(JUDGE_PY), str(img), "--vision-only", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        assert proc.returncode in (0, 2), f"unexpected exit {proc.returncode}: {proc.stderr}"
        data = json.loads(proc.stdout)

        for key in ("mode", "verdict", "passed", "composite_10", "min_axis", "thresholds", "vision", "slop_flags", "fixes", "image"):
            assert key in data, f"missing key {key}"
        assert data["mode"] == "vision_only"
        assert data["vlm"] is None
        vis = data["vision"]
        assert -1.0 <= vis["overall_score"] <= 1.0, vis
        assert 0.0 <= vis["aesthetic_10"] <= 10.0, vis
        assert isinstance(vis["is_utility"], bool), vis
        assert vis["elapsed_ms"] > 0.0, vis
        # A flat 128x128 gray square must not pass the strict aesthetics gate.
        assert proc.returncode == 2 and data["verdict"] == "FAIL" and data["passed"] is False, data
        assert elapsed < 5.0, f"--vision-only took too long: {elapsed:.2f}s"

        # Missing file must exit 1 cleanly.
        missing = subprocess.run(
            [sys.executable, str(JUDGE_PY), str(Path(tmp) / "missing.png"), "--vision-only"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert missing.returncode == 1, missing.returncode
        print(f"OK vision_only ({elapsed*1000:.0f}ms): flat_gray aesthetic_10={vis['aesthetic_10']} is_utility={vis['is_utility']} verdict={data['verdict']} exit={proc.returncode}")


def main() -> int:
    test_gate_logic()
    test_vision_only_cli()
    print("PASS test_visual_judge")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
