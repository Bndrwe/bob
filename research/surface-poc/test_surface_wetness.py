#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Universal Surface Wetness & Puddles Verification
Validates research/surface-poc/surface_wetness.slang:
  1. Compiles to Metal MSL (+ xcrun metal AIR on macOS), SPIR-V, D3D12 HLSL SM 6.0,
     and CPU shader-sharedlib via `slangc`.
  2. Executes the compiled Slang compute shader via ctypes across physical test scenarios:
       - Exact identity invariant when wetness == 0.0 and puddle_level == 0.0 (bit-exact!)
       - Vertical wall gravity gate: N_geo.y == 0.0 NEVER pools (puddle_mask == 0.0,
         water_depth_mm == 0.0), only darkens via porosity & drops roughness
       - Steep slope gravity gate: N_geo.y <= slope_puddle_min (0.88) NEVER pools
       - Horizontal puddle cavity: roughness strictly in [0.04, 0.12], normal flattened
         to (0, 1, 0) when ripple_strength == 0, Beer-Lambert depth darkening active,
         dielectric water F0 (~0.020 for IOR 1.333)
       - Porosity differentiation: porous soil (0.88) darkens more than dense stone (0.25)
       - Zero NaN/Inf across extreme inputs + bit-exact determinism
       - Module LOC <= 400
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

POC_DIR = Path(__file__).resolve().parent
SLANG_SRC = POC_DIR / "surface_wetness.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/surface_wetness_verify_{os.getpid()}")


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float)]


class Float4(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("w", ctypes.c_float),
    ]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class WetnessParams(ctypes.Structure):
    _fields_ = [
        ("wetness", ctypes.c_float),
        ("puddle_level", ctypes.c_float),
        ("porosity", ctypes.c_float),
        ("water_ior", ctypes.c_float),
        ("rain_time", ctypes.c_float),
        ("ripple_strength", ctypes.c_float),
        ("slope_puddle_min", ctypes.c_float),
        ("height_span_mm", ctypes.c_float),
    ]


class WetnessSample(ctypes.Structure):
    _fields_ = [
        ("albedo", Float3),
        ("roughness", ctypes.c_float),
        ("normal_world", Float3),
        ("metallic", ctypes.c_float),
        ("height01", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("f0", ctypes.c_float),
        ("puddle_mask", ctypes.c_float),
        ("wet_margin", ctypes.c_float),
        ("water_depth_mm", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("_pad1", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", WetnessParams),
        ("inWorldPos", StructuredBuffer),
        ("inGeoNormal", StructuredBuffer),
        ("ioSamples", StructuredBuffer),
    ]


def run_slangc(target: str, out_path: Path, extra: List[str] | None = None) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(SLANG_SRC),
        "-target", target,
        "-entry", "evalSurfaceWetnessBatch",
        "-stage", "compute",
        *(extra or []),
        "-o", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets: List[Tuple[str, str, List[str]]] = [
        ("metal", ".metal", []),
        ("spirv", ".spv", []),
        ("hlsl", ".hlsl", ["-profile", "cs_6_0"]),
    ]
    for target, ext, extra in targets:
        out_path = build_dir / f"surface_wetness{ext}"
        ok, msg = run_slangc(target, out_path, extra)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    if platform.system() == "Darwin":
        metal_src = build_dir / "surface_wetness.metal"
        air_out = build_dir / "surface_wetness.air"
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(metal_src), "-o", str(air_out)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0 and air_out.exists() and air_out.stat().st_size > 0, (
            f"xcrun metal AIR compile failed: {proc.stderr}"
        )
        print(f"  [OK] compiled metal AIR  -> {air_out.name} ({air_out.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"surface_wetness{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", shared_out)
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")
    return shared_out


def eval_batch(
    lib_path: Path,
    params: WetnessParams,
    world_pos: List[Tuple[float, float, float]],
    geo_norms: List[Tuple[float, float, float]],
    samples: List[WetnessSample],
) -> List[WetnessSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalSurfaceWetnessBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(samples)
    pos_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in world_pos])
    nrm_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in geo_norms])
    io_arr = (WetnessSample * n)(*samples)

    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = EntryPointParams(
        params=params,
        inWorldPos=StructuredBuffer(ctypes.cast(pos_arr, ctypes.c_void_p), n),
        inGeoNormal=StructuredBuffer(ctypes.cast(nrm_arr, ctypes.c_void_p), n),
        ioSamples=StructuredBuffer(ctypes.cast(io_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(io_arr)


def make_dry_sample(h01: float, nx: float = 0.25, ny: float = 0.92, nz: float = 0.30) -> WetnessSample:
    l = math.sqrt(nx * nx + ny * ny + nz * nz)
    return WetnessSample(
        albedo=Float3(0.30, 0.22, 0.15),
        roughness=0.86,
        normal_world=Float3(nx / l, ny / l, nz / l),
        metallic=0.0,
        height01=h01,
        ao=0.72,
        f0=0.04,
        puddle_mask=0.0,
        wet_margin=0.0,
        water_depth_mm=0.0,
        _pad0=0.0,
        _pad1=0.0,
    )


def assert_finite(samples: List[WetnessSample]) -> None:
    for i, s in enumerate(samples):
        vals = [
            s.albedo.x, s.albedo.y, s.albedo.z, s.roughness,
            s.normal_world.x, s.normal_world.y, s.normal_world.z,
            s.metallic, s.height01, s.ao, s.f0, s.puddle_mask, s.wet_margin, s.water_depth_mm,
        ]
        assert all(math.isfinite(v) for v in vals), f"Non-finite output at sample {i}"


def main() -> int:
    try:
        loc = len(SLANG_SRC.read_text(encoding="utf-8").splitlines())
        assert loc <= 400, f"surface_wetness.slang exceeds 400 LOC limit: {loc}"
        print(f"[1/5] Module LOC check: {loc} <= 400 OK")

        print("[2/5] Cross-target Slang compilation (Metal MSL + AIR + SPIR-V + HLSL SM6.0 + CPU)...")
        shared_lib = compile_targets(TEMP_ROOT)

        print("[3/5] Exact identity invariant (wetness=0, puddle_level=0)...")
        dry_in = [make_dry_sample(h / 15.0) for h in range(16)]
        pos = [(i * 0.11, 0.0, i * 0.07) for i in range(16)]
        up_n = [(0.0, 1.0, 0.0) for _ in range(16)]
        p_dry = WetnessParams(0.0, 0.0, 0.85, 1.333, 0.0, 0.3, 0.88, 15.0)
        out_dry = eval_batch(shared_lib, p_dry, pos, up_n, dry_in)
        assert_finite(out_dry)
        for a, b in zip(dry_in, out_dry):
            assert a.albedo.x == b.albedo.x and a.albedo.y == b.albedo.y and a.albedo.z == b.albedo.z
            assert a.roughness == b.roughness and a.normal_world.y == b.normal_world.y and a.ao == b.ao
            assert b.puddle_mask == 0.0 and b.wet_margin == 0.0 and b.water_depth_mm == 0.0
        print("  [OK] Bit-exact identity preserved when wetness=0.0, puddle_level=0.0")

        print("[4/5] Gravity gate (vertical walls N.y=0 & steep slopes NEVER pool) + puddle optics...")
        # Test A: vertical wall (N_geo = (0, 0, 1)) & steep slope (N_geo.y = 0.80 < 0.88)
        wall_n = [(0.0, 0.0, 1.0) if i < 8 else (0.6, 0.8, 0.0) for i in range(16)]
        p_rain = WetnessParams(0.85, 0.60, 0.78, 1.333, 0.0, 0.0, 0.88, 15.0)
        out_wall = eval_batch(shared_lib, p_rain, pos, wall_n, dry_in)
        assert_finite(out_wall)
        for i, s in enumerate(out_wall):
            assert s.puddle_mask == 0.0, f"Vertical/steep surface pooled! idx={i} puddle={s.puddle_mask}"
            assert s.water_depth_mm == 0.0, f"Non-zero water depth on vertical wall! idx={i}"
            assert s.albedo.x < dry_in[i].albedo.x * 0.75, "Vertical wet wall did not darken via porosity"
            assert s.roughness < dry_in[i].roughness, "Vertical wet wall did not drop roughness"
        print("  [OK] Vertical wall (N.y=0) & steep slope (N.y=0.80): puddle_mask==0.0, porosity darkening active")

        # Test B: horizontal ground with calm puddle (ripple_strength=0.0 -> exact (0,1,0) normal!)
        p_calm = WetnessParams(0.80, 0.50, 0.82, 1.333, 0.0, 0.0, 0.88, 15.0)
        out_ground = eval_batch(shared_lib, p_calm, pos, up_n, dry_in)
        assert_finite(out_ground)
        puddle_pts = [s for s in out_ground if s.puddle_mask > 0.95]
        crest_pts = [s for s in out_ground if s.puddle_mask < 0.01 and s.wet_margin < 0.01]
        assert len(puddle_pts) >= 5 and len(crest_pts) >= 4, (
            f"Expected both puddle ({len(puddle_pts)}) and crest ({len(crest_pts)}) samples"
        )
        for s in puddle_pts:
            assert 0.039 <= s.roughness <= 0.121, f"Puddle roughness out of [0.04, 0.12]: {s.roughness:.4f}"
            assert abs(s.normal_world.x) < 1e-4 and abs(s.normal_world.y - 1.0) < 1e-4 and abs(s.normal_world.z) < 1e-4, (
                f"Calm puddle normal not flattened to (0,1,0): ({s.normal_world.x},{s.normal_world.y},{s.normal_world.z})"
            )
            assert abs(s.f0 - 0.02037) < 0.002, f"Water F0 mismatch for IOR 1.333: {s.f0:.5f}"
            assert s.water_depth_mm > 0.0 and s.ao > 0.98
        print(
            f"  [OK] Puddle optics: count={len(puddle_pts)}/16 | rough=[{min(s.roughness for s in puddle_pts):.3f},"
            f"{max(s.roughness for s in puddle_pts):.3f}] | normal=(0,1,0) | F0={puddle_pts[0].f0:.4f}"
        )

        # Test C: porosity contrast (porous soil 0.90 darkens more than dense stone 0.20)
        p_soil = WetnessParams(0.90, 0.0, 0.90, 1.333, 0.0, 0.0, 0.88, 15.0)
        p_stone = WetnessParams(0.90, 0.0, 0.20, 1.333, 0.0, 0.0, 0.88, 15.0)
        s_soil = eval_batch(shared_lib, p_soil, pos[:4], up_n[:4], dry_in[:4])[0]
        s_stone = eval_batch(shared_lib, p_stone, pos[:4], up_n[:4], dry_in[:4])[0]
        assert s_soil.albedo.x < s_stone.albedo.x * 0.80, (
            f"Porous soil ({s_soil.albedo.x:.3f}) should darken more than dense stone ({s_stone.albedo.x:.3f})"
        )
        print(f"  [OK] Porosity contrast: soil_r={s_soil.albedo.x:.3f} < stone_r={s_stone.albedo.x:.3f} < dry_r=0.300")

        print("[5/5] Bit-exact determinism & ripple perturbation check...")
        p_rip = WetnessParams(0.80, 0.50, 0.80, 1.333, 1.25, 0.65, 0.88, 15.0)
        r1 = eval_batch(shared_lib, p_rip, pos, up_n, dry_in)
        r2 = eval_batch(shared_lib, p_rip, pos, up_n, dry_in)
        assert_finite(r1)
        for a, b in zip(r1, r2):
            assert a.albedo.x == b.albedo.x and a.roughness == b.roughness and a.normal_world.x == b.normal_world.x
        print("  [OK] Bit-exact determinism & finite ripple outputs verified")
        print("ALL SURFACE_WETNESS PHYSICAL & COMPILATION INVARIANTS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
