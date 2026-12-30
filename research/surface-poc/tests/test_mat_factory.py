#!/usr/bin/env python3
"""Validation suite for Bob F_v2 Express Material Factory (MIT).

Checks:
  1. Cross-target compilation of material_kit.slang (Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0).
  2. Pilot shader (/tmp/bob-runs/mat-factory-test/pilot_sandstone.slang, <= 95 LOC)
     using #include "material_kit.slang" executed via mat_bench.py --skip-vps twice
     (cold + warm), proving warm cycle < 15.0s with 4x 1080p renders + real GPU ms.
  3. Reference-anchored critic (--ref) smoke check.
  4. Deterministic organic anti-slop detector (voronoi_crack_mud_slop):
     - Synthetic cracked Voronoi network -> FAIL (flagged)
     - Synthetic continuous organic fBm/cushion -> PASS (not flagged)
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
KIT_PATH = SCRIPT_DIR / "material_kit.slang"
BENCH_PATH = SCRIPT_DIR / "mat_bench.py"
TEST_DIR = Path("/tmp/bob-runs/mat-factory-test")

sys.path.insert(0, str(SCRIPT_DIR))
import mat_bench  # noqa: E402


PILOT_SANDSTONE_SLANG = """\
// Pilot Express Material: Stratified Warm Sandstone (<= 95 LOC, MIT)
#include "material_kit.slang"

MaterialEvalOut evalPilotSandstone(float2 uv01, MaterialEcoTraits eco) {
    float2 uvw = mk_domain_warp_tile(uv01, int2(4, 4), 0.045f, eco.seed + 11u);
    // Horizontal sedimentary bedding strata (periodic in Y)
    float strata_wave = sin(uvw.y * MK_TAU * 8.0f + mk_fbm_tile(uvw, int2(4, 4), 3, 0.5f, eco.seed + 23u) * 2.8f);
    float strata = 0.5f + 0.5f * strata_wave;
    float macro_h = mk_fbm_tile(uvw, int2(3, 3), 4, 0.52f, eco.seed + 37u);
    float ridge_h = mk_ridged_tile(uvw, int2(6, 6), 3, 0.48f, eco.seed + 53u);
    float micro_grain = mk_fbm_tile(uv01, int2(32, 32), 3, 0.55f, eco.seed + 71u);

    // Subtle natural weathered rock joints (wide soft bedding grooves)
    MkVoronoiResult v = mk_voronoi_tile(uvw, int2(3, 5), 0.72f, eco.seed + 89u);
    float seam = 1.0f - smoothstep(0.015f, 0.085f, v.edge_dist);

    float h_mm = (macro_h * 7.5f + strata * 3.2f + ridge_h * 2.4f + micro_grain * 0.9f)
               - 7.0f - seam * 4.5f;

    float3 warm_ochre = float3(0.46f, 0.31f, 0.19f);
    float3 pale_buff  = float3(0.58f, 0.45f, 0.31f);
    float3 iron_band  = float3(0.32f, 0.17f, 0.10f);
    float3 dust_col   = float3(0.52f, 0.44f, 0.34f);

    float3 alb = lerp(warm_ochre, pale_buff, smoothstep(0.25f, 0.80f, strata));
    alb = lerp(alb, iron_band, smoothstep(0.68f, 0.92f, ridge_h) * 0.45f);
    alb *= lerp(0.86f, 1.12f, v.cell_id.x);
    alb = lerp(alb, dust_col, eco.dust * (0.25f + 0.55f * seam));
    alb *= lerp(1.0f, 0.42f, seam);

    MaterialEvalOut o = mk_zero_eval_out();
    o.height_mm = h_mm;
    o.albedo    = alb;
    o.roughness = lerp(0.76f, 0.94f, saturate(micro_grain * 0.6f + seam * 0.5f - eco.wear * 0.2f));
    o.metallic  = 0.0f;
    o.ao        = saturate(1.0f - seam * 0.52f - (1.0f - macro_h) * 0.18f);
    o.cavity    = saturate(seam * 0.85f + (1.0f - ridge_h) * 0.15f);
    o.porosity  = 0.78f;
    mk_apply_porosity(o, eco.wetness);
    return mk_clamp_pbr(o);
}
"""


def test_cross_target_compilation(work_dir: Path) -> None:
    print("[1/4] Testing cross-target compilation of material_kit.slang (Metal MSL+AIR, SPIR-V, HLSL SM 6.0)...")
    ct_dir = work_dir / "cross_target"
    ct_dir.mkdir(parents=True, exist_ok=True)
    slangc = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")

    cmds = [
        ("Metal MSL", [slangc, str(KIT_PATH), "-DMK_SELFTEST_ENTRY", "-target", "metal", "-entry", "cs_mk_selftest", "-stage", "compute", "-o", str(ct_dir / "mk.metal")]),
        ("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(ct_dir / "mk.metal"), "-o", str(ct_dir / "mk.air")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(KIT_PATH), "-DMK_SELFTEST_ENTRY", "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_mk_selftest", "-stage", "compute", "-o", str(ct_dir / "mk.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(KIT_PATH), "-DMK_SELFTEST_ENTRY", "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_mk_selftest", "-stage", "compute", "-o", str(ct_dir / "mk.hlsl")]),
    ]
    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
    for fname in ("mk.metal", "mk.air", "mk.spv", "mk.hlsl"):
        p = ct_dir / fname
        assert p.is_file() and p.stat().st_size > 128, f"Missing or empty output: {p}"
    print("  PASS: Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0 all compiled cleanly.")


def _assert_valid_png_1080p(path: Path) -> None:
    assert path.is_file() and path.stat().st_size > 10_000, f"Invalid PNG: {path}"
    hdr = path.read_bytes()[:24]
    assert hdr[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path}"
    w, h = struct.unpack(">II", hdr[16:24])
    assert (w, h) == (1920, 1080), f"Expected 1920x1080, got {w}x{h} for {path}"


def test_pilot_cold_and_warm(work_dir: Path) -> tuple[dict, dict]:
    print("[2/4] Testing pilot_sandstone.slang (<= 95 LOC) via mat_bench.py cold + warm...")
    pilot_path = work_dir / "pilot_sandstone.slang"
    pilot_path.write_text(PILOT_SANDSTONE_SLANG, encoding="utf-8")
    loc = len(PILOT_SANDSTONE_SLANG.strip().splitlines())
    assert loc <= 95, f"Pilot shader exceeded 95 LOC limit: {loc}"
    print(f"  Pilot shader LOC: {loc} (limit <= 95)")

    # Force a true cold run by clearing the cached host binary first
    if mat_bench.HOST_BIN.is_file():
        mat_bench.HOST_BIN.unlink()
    if mat_bench.HOST_HASH_FILE.is_file():
        mat_bench.HOST_HASH_FILE.unlink()

    out_cold = work_dir / "out_cold"
    out_warm = work_dir / "out_warm"

    def run_bench(out_dir: Path, extra: list[str] | None = None) -> dict:
        cmd = [
            sys.executable, str(BENCH_PATH),
            "--slang", str(pilot_path),
            "--entry", "evalPilotSandstone",
            "--out", str(out_dir),
            "--organic",
            "--skip-vps",
        ] + (extra or [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"mat_bench.py failed:\nSTDERR:\n{r.stderr}\nSTDOUT:\n{r.stdout}"
        return json.loads(r.stdout)

    cold = run_bench(out_cold)
    assert cold["host_rebuilt"] is True, "Cold run should have compiled cached arena_host"
    assert cold["gpu_avg_ms"] > 0.0 and cold["gpu_p95_ms"] > 0.0
    for angle in ("closeup", "grazing_15", "oblique_45", "silhouette_edge"):
        _assert_valid_png_1080p(Path(cold["renders"][angle]))

    warm = run_bench(out_warm)
    assert warm["host_rebuilt"] is False, "Warm run should reuse cached arena_host (0s host rebuild)"
    assert warm["gpu_avg_ms"] > 0.1 and warm["gpu_p95_ms"] > 0.1, f"Suspiciously low GPU ms (blank render?): {warm}"
    assert warm["organic_slop_metrics"]["res_std"] > 0.015, f"Rendered closeup appears blank/flat: {warm['organic_slop_metrics']}"
    assert warm["wall_time_s"] < 15.0, f"Warm cycle too slow: {warm['wall_time_s']}s (must be < 15.0s)"
    for angle in ("closeup", "grazing_15", "oblique_45", "silhouette_edge"):
        _assert_valid_png_1080p(Path(warm["renders"][angle]))

    print(
        f"  PASS: cold={cold['wall_time_s']:.2f}s (host_rebuilt=True) | "
        f"warm={warm['wall_time_s']:.2f}s (< 15s, compile={warm['compile_time_s']:.2f}s, "
        f"bake={warm['bake_ms']:.2f}ms, gpu_avg={warm['gpu_avg_ms']:.3f}ms, gpu_p95={warm['gpu_p95_ms']:.3f}ms)"
    )

    print("[3/4] Testing reference-anchored critic (--ref)...")
    out_ref = work_dir / "out_ref"
    ref_res = run_bench(out_ref, extra=["--ref", warm["renders"]["closeup"]])
    assert ref_res["ref_distance"] is not None
    assert ref_res["ref_distance"]["perceptual_distance"] < 0.05
    assert ref_res["ref_distance"]["similarity_score"] > 95.0
    print(f"  PASS: self-ref perceptual_distance={ref_res['ref_distance']['perceptual_distance']}, similarity={ref_res['ref_distance']['similarity_score']}")
    return cold, warm


def _hash2(ix: int, iy: int, seed: int) -> tuple[float, float]:
    h1 = ((ix * 374761393 + iy * 668265263 + seed * 1442695041) ^ 0x5BF03635) & 0xFFFFFFFF
    h1 = ((h1 ^ (h1 >> 13)) * 1274126177) & 0xFFFFFFFF
    h2 = ((ix * 668265263 + iy * 2246822519 + seed * 3266489917) ^ 0x27D4EB2D) & 0xFFFFFFFF
    h2 = ((h2 ^ (h2 >> 15)) * 2246822519) & 0xFFFFFFFF
    return ((h1 & 0xFFFFFF) / 16777216.0, (h2 & 0xFFFFFF) / 16777216.0)


def _synth_voronoi_cracks_grid(n: int = 128, period: int = 7, seed: int = 17) -> list[list[float]]:
    """Synthetic dark polygonal Voronoi crack network (mud-crack slop)."""
    grid = [[0.0] * n for _ in range(n)]
    for y in range(n):
        v = (y + 0.5) / n * period
        by, fy = int(math.floor(v)), v - math.floor(v)
        for x in range(n):
            u = (x + 0.5) / n * period
            bx, fx = int(math.floor(u)), u - math.floor(u)
            d1 = d2 = 1e9
            best_c = 0.5
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    cx = (bx + dx) % period
                    cy = (by + dy) % period
                    rx, ry = _hash2(cx, cy, seed)
                    px, py = dx + 0.15 + 0.70 * rx, dy + 0.15 + 0.70 * ry
                    d = math.hypot(fx - px, fy - py)
                    if d < d1:
                        d2 = d1
                        d1 = d
                        best_c = rx
                    elif d < d2:
                        d2 = d
            edge = d2 - d1
            # Uniform-width dark polygonal cracks separating flat/brighter cells
            crack = max(0.0, min(1.0, (edge - 0.02) / 0.09))
            cell_tone = 0.62 + 0.10 * best_c
            grid[y][x] = 0.10 + (cell_tone - 0.10) * crack
    return grid


def _synth_organic_fbm_grid(n: int = 128, seed: int = 42) -> list[list[float]]:
    """Synthetic continuous organic fBm + Gaussian cushion mounds (no Voronoi cracks)."""
    def vnoise_tile(u: float, v: float, per: int, s: int) -> float:
        qx, qy = (u % 1.0) * per, (v % 1.0) * per
        ix, iy = int(math.floor(qx)), int(math.floor(qy))
        fx, fy = qx - ix, qy - iy
        ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        v00 = _hash2(ix % per, iy % per, s)[0]
        v10 = _hash2((ix + 1) % per, iy % per, s)[0]
        v01 = _hash2(ix % per, (iy + 1) % per, s)[0]
        v11 = _hash2((ix + 1) % per, (iy + 1) % per, s)[0]
        return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + (v01 * (1.0 - ux) + v11 * ux) * uy

    grid = [[0.0] * n for _ in range(n)]
    for y in range(n):
        v = (y + 0.5) / n
        for x in range(n):
            u = (x + 0.5) / n
            val = 0.0
            amp = 0.55
            norm = 0.0
            per = 4
            for oct_i in range(4):
                val += amp * vnoise_tile(u, v, per, seed + oct_i * 31)
                norm += amp
                per *= 2
                amp *= 0.52
            grid[y][x] = 0.22 + 0.56 * (val / norm)
    return grid


def test_organic_slop_detector() -> None:
    print("[4/4] Testing voronoi_crack_mud_slop detector (cracked Voronoi vs organic fBm)...")
    vor_metrics = mat_bench.detect_voronoi_crack_mud_slop_grid(_synth_voronoi_cracks_grid())
    fbm_metrics = mat_bench.detect_voronoi_crack_mud_slop_grid(_synth_organic_fbm_grid())

    assert vor_metrics["voronoi_crack_mud_slop"] is True, f"Expected FAIL on Voronoi cracks, got: {vor_metrics}"
    assert fbm_metrics["voronoi_crack_mud_slop"] is False, f"Expected PASS on organic fBm, got: {fbm_metrics}"
    print(f"  PASS: Voronoi cracks flagged (skew={vor_metrics['res_skew']}, thin={vor_metrics['thin_crack_frac']}, iso={vor_metrics['crack_isotropy']})")
    print(f"  PASS: Organic fBm clean      (skew={fbm_metrics['res_skew']}, thin={fbm_metrics['thin_crack_frac']}, iso={fbm_metrics['crack_isotropy']})")


def main() -> int:
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    try:
        test_cross_target_compilation(TEST_DIR)
        test_pilot_cold_and_warm(TEST_DIR)
        test_organic_slop_detector()
        print("\nALL MATERIAL FACTORY TESTS PASSED.")
        return 0
    finally:
        if TEST_DIR.exists():
            shutil.rmtree(TEST_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
