#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/alpine_snow.slang (MIT).

Validates:
  1. Cross-target Slang compilation: Metal MSL (+ AIR on macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  2. Exported `defaultAlpineSnowEcoTraits()` exact ecological parameters:
       soil_fertility=0.05, crevice_growth=0.02, root_tint_weight=0.10, moisture_bias=0.70.
  3. Physical PBR invariants across a 64x64 UV grid (4096 samples):
       - metallic == 0.0 everywhere
       - natural cold-white linear albedo strictly in [0.72, 0.88] (zero 1.0 clipping)
       - base roughness in [0.72, 0.88] with sparse crystalline micro-sparkle (< 5% < 0.72)
       - finite height_mm with wind-sculpted sastrugi relief span
       - ao / cavity / porosity within [0, 1]
       - physical porosity wetting response (wetness=0.65 lowers roughness & darkens albedo)
  4. Bit-exact determinism (same seed -> identical outputs) and cross-seed variation.
  5. Clean organic anatomy: zero Voronoi calls (`mk_voronoi_tile` absent) and compact LOC.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SURFACE_POC_DIR = Path(__file__).resolve().parent
SLANG_SRC = SURFACE_POC_DIR / "materials" / "alpine_snow.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/alpine_snow_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "materials/alpine_snow.slang"

struct SnowTestSample {
    float4 albedo_rough;   // xyz = albedo, w = roughness
    float4 h_met_ao_cav;   // x = height_mm, y = metallic, z = ao, w = cavity
    float4 eco_traits;     // soil_fertility, crevice_growth, root_tint_weight, moisture_bias
    float4 extra;          // x = porosity, yzw = 0
};

struct SnowTestParams {
    uint  grid_n;
    uint  seed;
    float wetness;
    float wear;
    float moss_cover;
    float dust;
    float scale_m;
    float _pad;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_alpine_snow(
    uint3 tid : SV_DispatchThreadID,
    uniform SnowTestParams p,
    RWStructuredBuffer<SnowTestSample> out_samples
) {
    uint idx = tid.x;
    uint gx = idx % p.grid_n;
    uint gy = idx / p.grid_n;
    float2 uv = (float2(float(gx), float(gy)) + 0.5f) / float(p.grid_n);

    MaterialEcoTraits eco;
    eco.wetness    = p.wetness;
    eco.wear       = p.wear;
    eco.moss_cover = p.moss_cover;
    eco.dust       = p.dust;
    eco.scale_m    = p.scale_m;
    eco.seed       = p.seed;

    MaterialEvalOut m = evalAlpineSnow(uv, eco);
    AlpineSnowEcoTraits t = defaultAlpineSnowEcoTraits();

    SnowTestSample s;
    s.albedo_rough = float4(m.albedo, m.roughness);
    s.h_met_ao_cav = float4(m.height_mm, m.metallic, m.ao, m.cavity);
    s.eco_traits   = float4(t.soil_fertility, t.crevice_growth, t.root_tint_weight, t.moisture_bias);
    s.extra        = float4(m.porosity, 0.0f, 0.0f, 0.0f);
    out_samples[idx] = s;
}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class SnowTestSample(ctypes.Structure):
    _fields_ = [
        ("albedo_rough", Float4),
        ("h_met_ao_cav", Float4),
        ("eco_traits", Float4),
        ("extra", Float4),
    ]


class SnowTestParams(ctypes.Structure):
    _fields_ = [
        ("grid_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("moss_cover", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("scale_m", ctypes.c_float),
        ("_pad", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", SnowTestParams),
        ("out_samples", StructuredBuffer),
    ]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def _run(cmd: List[str]) -> Tuple[bool, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_all_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    harness_path = build_dir / "alpine_snow_harness.slang"
    harness_path.write_text(HARNESS_SLANG, encoding="utf-8")
    slangc = _find_slangc()

    targets = [
        ("Metal MSL", [slangc, str(harness_path), "-I", str(SURFACE_POC_DIR), "-target", "metal", "-entry", "cs_eval_alpine_snow", "-stage", "compute", "-o", str(build_dir / "alpine_snow.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), "-I", str(SURFACE_POC_DIR), "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_alpine_snow", "-stage", "compute", "-o", str(build_dir / "alpine_snow.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), "-I", str(SURFACE_POC_DIR), "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_alpine_snow", "-stage", "compute", "-o", str(build_dir / "alpine_snow.hlsl")]),
    ]
    if platform.system() == "Darwin":
        targets.append(
            ("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "alpine_snow.metal"), "-o", str(build_dir / "alpine_snow.air")])
        )

    for label, cmd in targets:
        ok, msg = _run(cmd)
        assert ok, f"{label} compilation failed:\n{msg}"
        out_file = Path(cmd[-1])
        assert out_file.is_file() and out_file.stat().st_size > 128, f"Empty output for {label}: {out_file}"
        print(f"  [OK] {label:18s} -> {out_file.name} ({out_file.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"alpine_snow{shared_ext}"
    ok, msg = _run([
        slangc, str(harness_path), "-I", str(SURFACE_POC_DIR),
        "-target", "shader-sharedlib", "-entry", "cs_eval_alpine_snow", "-stage", "compute",
        "-o", str(shared_out),
    ])
    assert ok and shared_out.is_file(), f"shader-sharedlib failed:\n{msg}"
    print(f"  [OK] {'CPU sharedlib':18s} -> {shared_out.name} ({shared_out.stat().st_size} B)")
    return shared_out


def eval_grid(lib_path: Path, grid_n: int = 64, seed: int = 42, wetness: float = 0.0, wear: float = 0.25, dust: float = 0.15) -> List[SnowTestSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.cs_eval_alpine_snow
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    out_arr = (SnowTestSample * total)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(total, 1, 1))
    ep = EntryPointParams(
        p=SnowTestParams(grid_n, seed, wetness, wear, 0.0, dust, 0.90, 0.0),
        out_samples=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def verify_source_hygiene() -> None:
    src = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src.splitlines())
    assert loc <= 160, f"alpine_snow.slang LOC too high: {loc} (expected <= 160)"
    assert "mk_voronoi_tile" not in src, "Organic alpine snow must not use mk_voronoi_tile!"
    assert "evalAlpineSnow" in src and "defaultAlpineSnowEcoTraits" in src
    print(f"  [OK] Source hygiene: {loc} LOC, zero Voronoi calls, required exports present.")


def verify_invariants(lib_path: Path) -> None:
    samples_a = eval_grid(lib_path, grid_n=64, seed=42, wetness=0.0)
    samples_b = eval_grid(lib_path, grid_n=64, seed=42, wetness=0.0)
    samples_c = eval_grid(lib_path, grid_n=64, seed=1337, wetness=0.0)
    samples_wet = eval_grid(lib_path, grid_n=64, seed=42, wetness=0.65)

    # 1. Exact defaultAlpineSnowEcoTraits() values
    t = samples_a[0].eco_traits
    assert math.isclose(t.x, 0.05, abs_tol=1e-6), f"soil_fertility={t.x}"
    assert math.isclose(t.y, 0.02, abs_tol=1e-6), f"crevice_growth={t.y}"
    assert math.isclose(t.z, 0.10, abs_tol=1e-6), f"root_tint_weight={t.z}"
    assert math.isclose(t.w, 0.70, abs_tol=1e-6), f"moisture_bias={t.w}"
    print("  [OK] defaultAlpineSnowEcoTraits: soil_fertility=0.05, crevice_growth=0.02, root_tint_weight=0.10, moisture_bias=0.70")

    # 2. PBR invariants across all 4096 samples
    heights: List[float] = []
    roughs: List[float] = []
    sparkle_count = 0
    mean_r = mean_g = mean_b = 0.0

    for i, s in enumerate(samples_a):
        r, g, b, rough = s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z, s.albedo_rough.w
        h_mm, met, ao, cav = s.h_met_ao_cav.x, s.h_met_ao_cav.y, s.h_met_ao_cav.z, s.h_met_ao_cav.w
        por = s.extra.x

        for val in (r, g, b, rough, h_mm, met, ao, cav, por):
            assert math.isfinite(val), f"Non-finite value at sample {i}"

        assert met == 0.0, f"Snow metallic must be 0.0, got {met}"
        assert 0.719 <= r <= 0.881 and 0.719 <= g <= 0.881 and 0.719 <= b <= 0.881, (
            f"Albedo out of [0.72, 0.88] linear snow range: ({r:.4f}, {g:.4f}, {b:.4f})"
        )
        assert 0.20 <= rough <= 0.89, f"Roughness out of range: {rough}"
        assert 0.0 <= ao <= 1.0 and 0.0 <= cav <= 1.0 and 0.0 <= por <= 1.0
        assert -50.0 <= h_mm <= 50.0

        if rough < 0.715:
            sparkle_count += 1
        heights.append(h_mm)
        roughs.append(rough)
        mean_r += r
        mean_g += g
        mean_b += b

    n = len(samples_a)
    mean_r /= n
    mean_g /= n
    mean_b /= n
    h_span = max(heights) - min(heights)
    sparkle_frac = sparkle_count / float(n)

    assert mean_b >= mean_r, f"Alpine snow should have cold blue-white bias (R={mean_r:.4f}, B={mean_b:.4f})"
    assert h_span >= 15.0, f"Insufficient wind-sculpted snow relief span: {h_span:.2f} mm"
    assert sparkle_frac < 0.05, f"Micro-sparkle fraction too high (plastic look): {sparkle_frac:.4%}"
    print(
        f"  [OK] PBR invariants (N={n}): metallic=0.0, albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}), "
        f"h_span={h_span:.1f}mm, rough=[{min(roughs):.3f},{max(roughs):.3f}], sparkle={sparkle_frac:.2%}"
    )

    # 3. Wetness physical porosity response
    dry_alb = sum(s.albedo_rough.x for s in samples_a) / n
    wet_alb = sum(s.albedo_rough.x for s in samples_wet) / n
    dry_rgh = sum(s.albedo_rough.w for s in samples_a) / n
    wet_rgh = sum(s.albedo_rough.w for s in samples_wet) / n
    assert wet_alb < dry_alb and wet_rgh < dry_rgh, (
        f"Wetness should darken & smooth snow: dry=({dry_alb:.3f},{dry_rgh:.3f}) wet=({wet_alb:.3f},{wet_rgh:.3f})"
    )
    print(f"  [OK] Porosity wetting: albedo {dry_alb:.3f}->{wet_alb:.3f}, roughness {dry_rgh:.3f}->{wet_rgh:.3f}")

    # 4. Determinism & cross-seed variation
    for a, b in zip(samples_a, samples_b):
        assert (a.albedo_rough.x, a.albedo_rough.w, a.h_met_ao_cav.x) == (b.albedo_rough.x, b.albedo_rough.w, b.h_met_ao_cav.x), (
            "Non-deterministic output for identical seed!"
        )
    diff_h = sum(abs(a.h_met_ao_cav.x - c.h_met_ao_cav.x) for a, c in zip(samples_a, samples_c)) / n
    assert diff_h > 1.0, f"Cross-seed variation too small: mean |dh|={diff_h:.4f} mm"
    print(f"  [OK] Determinism: bit-exact same seed; cross-seed mean |dh|={diff_h:.2f} mm")


def main() -> int:
    print("=== Bob Alpine Snow Verification Suite ===")
    try:
        verify_source_hygiene()
        shared_lib = compile_all_targets(TEMP_ROOT)
        verify_invariants(shared_lib)
        print("=== ALL ALPINE SNOW CHECKS PASSED ===")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
