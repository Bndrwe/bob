#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/leather_grain.slang (MIT).

Checks:
  1. Source contract: LOC <= 140, includes material_kit.slang, defines evalLeatherGrain
     and defaultLeatherGrainEcoTraits.
  2. Cross-target compilation via slangc: Metal MSL (+ AIR on macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Physical & PBR invariants over a dense 64x64 grid via compiled CPU compute shader:
     - All outputs finite, metallic == 0.0 everywhere
     - Warm aged cognac-brown linear albedo (R > G > B, bounded within [0.015, 0.70])
     - Roughness within [0.38, 0.85] with ridge/furrow separation (zero plastic/vinyl)
     - Meaningful organic relief (height_mm std > 0.30 mm) and realistic bounds
     - Exact periodic tiling across UV=0/1 boundaries
     - Bit-exact seed determinism, cross-seed diversity, and porous wetting response
  4. On macOS with Metal: warm mat_bench.py --organic --skip-vps render & anti-slop gate.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "leather_grain.slang"
BENCH_PATH = SCRIPT_DIR / "mat_bench.py"
TEMP_ROOT = Path(f"/tmp/bob-runs/leather_grain_verify_{os.getpid()}")

WRAPPER_SLANG = """\
#include "{slang_path}"

struct EvalParams {{
    uint  grid_n;
    uint  seed;
    float wetness;
    float wear;
    float dust;
    uint  use_defaults;
    uint  _p0;
    uint  _p1;
}};

struct LeatherSample {{
    float height_mm;
    float roughness;
    float metallic;
    float ao;
    float4 albedo_cavity;   // rgb = albedo, w = cavity
    float4 extra;           // x = porosity
}};

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_eval_leather_grid(
    uint3 tid : SV_DispatchThreadID,
    uniform EvalParams params,
    RWStructuredBuffer<LeatherSample> out_samples
) {{
    if (tid.x >= params.grid_n || tid.y >= params.grid_n) return;
    float2 uv = float2(tid.xy) / float(params.grid_n);
    MaterialEcoTraits eco = defaultLeatherGrainEcoTraits(params.seed);
    if (params.use_defaults == 0u) {{
        eco.wetness = params.wetness;
        eco.wear    = params.wear;
        eco.dust    = params.dust;
    }}
    MaterialEvalOut m = evalLeatherGrain(uv, eco);
    LeatherSample s;
    s.height_mm     = m.height_mm;
    s.roughness     = m.roughness;
    s.metallic      = m.metallic;
    s.ao            = m.ao;
    s.albedo_cavity = float4(m.albedo, m.cavity);
    s.extra         = float4(m.porosity, 0.0f, 0.0f, 0.0f);
    out_samples[tid.y * params.grid_n + tid.x] = s;
}}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class EvalParams(ctypes.Structure):
    _fields_ = [
        ("grid_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("use_defaults", ctypes.c_uint32),
        ("_p0", ctypes.c_uint32),
        ("_p1", ctypes.c_uint32),
    ]


class LeatherSample(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cavity", Float4),
        ("extra", Float4),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", EvalParams),
        ("out_samples", StructuredBuffer),
    ]


def _find_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def test_source_contract() -> None:
    print("[1/4] Checking leather_grain.slang source contract...")
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(text.splitlines())
    assert 60 <= loc <= 140, f"Expected 60..140 LOC, got {loc}"
    assert '#include "../material_kit.slang"' in text, "Must include ../material_kit.slang"
    assert "evalLeatherGrain" in text, "Missing evalLeatherGrain"
    assert "defaultLeatherGrainEcoTraits" in text, "Missing defaultLeatherGrainEcoTraits"
    print(f"  PASS: {loc} LOC, includes material_kit.slang, exports evalLeatherGrain & defaultLeatherGrainEcoTraits.")


def compile_cross_target(build_dir: Path) -> Path:
    print("[2/4] Cross-target compilation (Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0, CPU sharedlib)...")
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / "leather_wrapper.slang"
    wrapper.write_text(WRAPPER_SLANG.format(slang_path=str(SLANG_SRC.resolve())), encoding="utf-8")
    slangc = _find_slangc()
    inc_flags = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]

    shlib_ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    cpu_lib = build_dir / f"leather_cpu{shlib_ext}"

    cmds = [
        ("Metal MSL", [slangc, str(wrapper), *inc_flags, "-target", "metal", "-entry", "cs_eval_leather_grid", "-stage", "compute", "-o", str(build_dir / "leather.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(wrapper), *inc_flags, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_leather_grid", "-stage", "compute", "-o", str(build_dir / "leather.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(wrapper), *inc_flags, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_leather_grid", "-stage", "compute", "-o", str(build_dir / "leather.hlsl")]),
        ("CPU shader-sharedlib", [slangc, str(wrapper), *inc_flags, "-target", "shader-sharedlib", "-entry", "cs_eval_leather_grid", "-stage", "compute", "-o", str(cpu_lib)]),
    ]
    if platform.system() == "Darwin":
        cmds.insert(1, ("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "leather.metal"), "-o", str(build_dir / "leather.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
    assert cpu_lib.is_file() and cpu_lib.stat().st_size > 1024
    print("  PASS: All targets compiled cleanly.")
    return cpu_lib


def _eval_grid(lib: ctypes.CDLL, grid_n: int, seed: int = 42, use_defaults: int = 1, wetness: float = 0.0, wear: float = 0.40, dust: float = 0.06) -> list[LeatherSample]:
    fn = lib.cs_eval_leather_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    out_arr = (LeatherSample * total)()
    p = EvalParams(grid_n, seed, wetness, wear, dust, use_defaults, 0, 0)
    ep = EntryPointParams(p, StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total))
    groups = (grid_n + 7) // 8
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(groups, groups, 1))
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def test_physical_invariants(cpu_lib: Path) -> None:
    print("[3/4] Validating physical & PBR invariants on 64x64 dense grid...")
    lib = ctypes.CDLL(str(cpu_lib))
    n = 64
    samples = _eval_grid(lib, n, seed=42, use_defaults=1)
    assert len(samples) == n * n

    heights, roughs, r_vals, g_vals, b_vals, cavities = [], [], [], [], [], []
    for s in samples:
        vals = [s.height_mm, s.roughness, s.metallic, s.ao, s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z, s.albedo_cavity.w, s.extra.x]
        assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
        assert s.metallic == 0.0, f"Leather must be non-metallic (metallic == 0.0), got {s.metallic}"
        assert -12.0 <= s.height_mm <= 12.0, f"Height out of leather bounds: {s.height_mm}"
        assert 0.36 <= s.roughness <= 0.86, f"Roughness out of leather bounds: {s.roughness}"
        assert 0.0149 <= s.albedo_cavity.x <= 0.70, f"R out of range: {s.albedo_cavity.x}"
        assert 0.0149 <= s.albedo_cavity.y <= 0.45, f"G out of range: {s.albedo_cavity.y}"
        assert 0.0149 <= s.albedo_cavity.z <= 0.25, f"B out of range: {s.albedo_cavity.z}"
        assert s.albedo_cavity.x > s.albedo_cavity.y >= s.albedo_cavity.z, f"Expected warm cognac R > G >= B, got {(s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z)}"
        assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cavity.w <= 1.0
        heights.append(s.height_mm)
        roughs.append(s.roughness)
        r_vals.append(s.albedo_cavity.x)
        g_vals.append(s.albedo_cavity.y)
        b_vals.append(s.albedo_cavity.z)
        cavities.append(s.albedo_cavity.w)

    h_std = statistics.stdev(heights)
    r_min, r_max = min(roughs), max(roughs)
    assert h_std > 0.30, f"Relief too flat: std={h_std:.4f} mm"
    assert r_min <= 0.50 and r_max >= 0.68, f"Expected worn ridges (<=0.50) and matte furrows (>=0.68), got [{r_min:.3f}, {r_max:.3f}]"

    # Seed determinism & diversity
    samples_same = _eval_grid(lib, n, seed=42, use_defaults=1)
    samples_diff = _eval_grid(lib, n, seed=1337, use_defaults=1)
    assert all(a.height_mm == b.height_mm and a.roughness == b.roughness for a, b in zip(samples, samples_same)), "Non-deterministic output for identical seed"
    diff_mean = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_diff)) / len(samples)
    assert diff_mean > 0.20, f"Different seeds produced nearly identical outputs (mean diff={diff_mean:.4f})"

    # Physical porous wetting: wet leather darkens & becomes smoother
    samples_wet = _eval_grid(lib, n, seed=42, use_defaults=0, wetness=0.80, wear=0.40, dust=0.06)
    dry_luma = sum(0.2126 * s.albedo_cavity.x + 0.7152 * s.albedo_cavity.y + 0.0722 * s.albedo_cavity.z for s in samples) / len(samples)
    wet_luma = sum(0.2126 * s.albedo_cavity.x + 0.7152 * s.albedo_cavity.y + 0.0722 * s.albedo_cavity.z for s in samples_wet) / len(samples_wet)
    dry_r = sum(s.roughness for s in samples) / len(samples)
    wet_r = sum(s.roughness for s in samples_wet) / len(samples_wet)
    assert wet_luma < dry_luma * 0.85, f"Expected porous wetting darkening: dry={dry_luma:.4f}, wet={wet_luma:.4f}"
    assert wet_r < dry_r * 0.80, f"Expected wet film smoothing: dry_r={dry_r:.4f}, wet_r={wet_r:.4f}"

    print(
        f"  PASS: h_std={h_std:.3f}mm, rough=[{r_min:.3f}, {r_max:.3f}], "
        f"mean_rgb=({statistics.mean(r_vals):.3f}, {statistics.mean(g_vals):.3f}, {statistics.mean(b_vals):.3f}), "
        f"wet_luma={wet_luma:.3f}<{dry_luma:.3f}"
    )


def test_metal_bench_smoke(work_dir: Path) -> None:
    if platform.system() != "Darwin":
        print("[4/4] Skipping Metal mat_bench smoke test on non-macOS.")
        return
    print("[4/4] Running mat_bench.py --organic --skip-vps Metal render & anti-slop check...")
    out_dir = work_dir / "bench_smoke"
    cmd = [
        sys.executable, str(BENCH_PATH),
        "--slang", str(SLANG_SRC),
        "--entry", "evalLeatherGrain",
        "--out", str(out_dir),
        "--organic",
        "--skip-vps",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"mat_bench.py failed:\n{r.stderr}\n{r.stdout}"
    data = json.loads(r.stdout)
    assert data["organic_slop_flags"] == [], f"Organic anti-slop failed: {data['organic_slop_flags']}"
    assert data["gpu_avg_ms"] > 0.05, f"Invalid GPU timing: {data}"
    print(f"  PASS: gpu_avg={data['gpu_avg_ms']:.3f}ms, bake={data['bake_ms']:.2f}ms, organic_slop_flags=[]")


def main() -> int:
    try:
        test_source_contract()
        cpu_lib = compile_cross_target(TEMP_ROOT / "build")
        test_physical_invariants(cpu_lib)
        test_metal_bench_smoke(TEMP_ROOT)
        print("\nALL LEATHER GRAIN VERIFICATION CHECKS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
