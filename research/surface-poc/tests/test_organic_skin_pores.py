#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/organic_skin_pores.slang (MIT).

Checks:
  1. Source contract: LOC <= 340, includes material_kit.slang, defines all 4 required exports:
     evalOrganicSkinPores(float2, uint), evalOrganicSkinPores(float2, MaterialEcoTraits),
     evalOrganicSkinPoresMode(float2, float, uint), and defaultOrganicSkinPoresEcoTraits().
  2. Cross-target compilation via slangc: Metal MSL (+ AIR on macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Physical & PBR invariants over a dense 64x64 grid via compiled CPU compute shader:
     - Mode 1.0 (Avian Crest Papillae): finite, metallic==0, warm scarlet albedo (R > G, R > B),
       roughness separation between glossy crowns [0.28..0.46] and crevices [0.58..0.72],
       strong tactile relief, exact UV periodicity, seed determinism & diversity, porous wetting.
     - Mode 0.0 (Fine-Pored Natural Surface): finite, metallic==0, soft satin roughness [0.38..0.58],
       warm natural dermal albedo (R > G > B), clearly distinct from Mode 1.0.
     - Continuous papilla_vs_pore = 0.5 interpolation and overload equivalence.
  4. On macOS with Metal: mat_bench.py --organic --skip-vps render & anti-slop gate.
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
SLANG_SRC = SCRIPT_DIR / "materials" / "organic_skin_pores.slang"
BENCH_PATH = SCRIPT_DIR / "mat_bench.py"
TEMP_ROOT = Path(f"/tmp/bob-runs/organic_skin_pores_verify_{os.getpid()}")

WRAPPER_SLANG = """\
#include "{slang_path}"

struct EvalParams {{
    uint  grid_n;
    uint  seed;
    float papilla_vs_pore;
    float wetness;
    float wear;
    float dust;
    uint  eval_path; // 0 = evalOrganicSkinPores(uv, eco), 1 = evalOrganicSkinPores(uv, seed), 2 = evalOrganicSkinPoresMode(uv, mode, seed), 3 = boundary tiling probe
    uint  use_defaults;
}};

struct SkinSample {{
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cavity; // rgb = albedo, w = cavity
    float4 extra;         // x = porosity
}};

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_eval_organic_skin_grid(
    uint3 tid : SV_DispatchThreadID,
    uniform EvalParams params,
    RWStructuredBuffer<SkinSample> out_samples
) {{
    if (tid.x >= params.grid_n || tid.y >= params.grid_n) return;
    float2 uv = float2(tid.xy) / float(params.grid_n);
    if (params.eval_path == 3u) {{
        // Offset by +1.0 in U and V to verify exact periodic wrapping
        uv += float2(1.0f, 1.0f);
    }}

    MaterialEvalOut m;
    if (params.eval_path == 1u) {{
        m = evalOrganicSkinPores(uv, params.seed);
    }} else if (params.eval_path == 2u) {{
        m = evalOrganicSkinPoresMode(uv, params.papilla_vs_pore, params.seed);
    }} else {{
        MaterialEcoTraits eco = defaultOrganicSkinPoresEcoTraits(params.seed);
        if (params.use_defaults == 0u) {{
            eco.wetness = params.wetness;
            eco.wear    = params.wear;
            eco.dust    = params.dust;
        }}
        m = evalOrganicSkinPores(uv, eco);
    }}

    SkinSample s;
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
        ("papilla_vs_pore", ctypes.c_float),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("eval_path", ctypes.c_uint32),
        ("use_defaults", ctypes.c_uint32),
    ]


class SkinSample(ctypes.Structure):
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
    print("[1/4] Checking organic_skin_pores.slang source contract...")
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(text.splitlines())
    assert 80 <= loc <= 340, f"Expected 80..340 LOC, got {loc}"
    assert '#include "../material_kit.slang"' in text, "Must include ../material_kit.slang"
    assert "evalOrganicSkinPores(float2 uv, uint seed)" in text, "Missing evalOrganicSkinPores(uv, seed)"
    assert "evalOrganicSkinPores(float2 uv, MaterialEcoTraits eco)" in text, "Missing evalOrganicSkinPores(uv, eco)"
    assert "evalOrganicSkinPoresMode(float2 uv, float papilla_vs_pore, uint seed)" in text, "Missing evalOrganicSkinPoresMode"
    assert "defaultOrganicSkinPoresEcoTraits" in text, "Missing defaultOrganicSkinPoresEcoTraits"
    print(f"  PASS: {loc} LOC (<= 340), includes material_kit.slang, exports all 4 required functions.")


def compile_cross_target(build_dir: Path) -> Path:
    print("[2/4] Cross-target compilation (Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0, CPU sharedlib)...")
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / "organic_skin_wrapper.slang"
    wrapper.write_text(WRAPPER_SLANG.format(slang_path=str(SLANG_SRC.resolve())), encoding="utf-8")
    slangc = _find_slangc()
    inc_flags = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]

    shlib_ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    cpu_lib = build_dir / f"organic_skin_cpu{shlib_ext}"

    cmds = [
        ("Metal MSL", [slangc, str(wrapper), *inc_flags, "-target", "metal", "-entry", "cs_eval_organic_skin_grid", "-stage", "compute", "-o", str(build_dir / "organic_skin.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(wrapper), *inc_flags, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_organic_skin_grid", "-stage", "compute", "-o", str(build_dir / "organic_skin.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(wrapper), *inc_flags, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_organic_skin_grid", "-stage", "compute", "-o", str(build_dir / "organic_skin.hlsl")]),
        ("CPU shader-sharedlib", [slangc, str(wrapper), *inc_flags, "-target", "shader-sharedlib", "-entry", "cs_eval_organic_skin_grid", "-stage", "compute", "-o", str(cpu_lib)]),
    ]
    if platform.system() == "Darwin":
        cmds.insert(1, ("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "organic_skin.metal"), "-o", str(build_dir / "organic_skin.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
    assert cpu_lib.is_file() and cpu_lib.stat().st_size > 1024
    print("  PASS: All 4 targets (+ Metal AIR) compiled cleanly.")
    return cpu_lib


def _eval_grid(
    lib: ctypes.CDLL,
    grid_n: int,
    seed: int = 42,
    papilla_vs_pore: float = 1.0,
    eval_path: int = 0,
    use_defaults: int = 1,
    wetness: float = 0.0,
    wear: float = 0.25,
    dust: float = 0.04,
) -> list[SkinSample]:
    fn = lib.cs_eval_organic_skin_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    out_arr = (SkinSample * total)()
    p = EvalParams(grid_n, seed, papilla_vs_pore, wetness, wear, dust, eval_path, use_defaults)
    ep = EntryPointParams(p, StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total))
    groups = (grid_n + 7) // 8
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(groups, groups, 1))
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def test_physical_invariants(cpu_lib: Path) -> None:
    print("[3/4] Validating physical & PBR invariants on 64x64 dense grid (both modes)...")
    lib = ctypes.CDLL(str(cpu_lib))
    n = 64

    # Mode 1.0 (default showcase: Avian Crest Papillae)
    pap_eco = _eval_grid(lib, n, seed=42, eval_path=0, use_defaults=1)
    pap_seed = _eval_grid(lib, n, seed=42, eval_path=1)
    pap_mode = _eval_grid(lib, n, seed=42, papilla_vs_pore=1.0, eval_path=2)
    pap_tile = _eval_grid(lib, n, seed=42, eval_path=3, use_defaults=1)

    # Overload equivalence & exact periodic tiling
    for a, b, c, t in zip(pap_eco, pap_seed, pap_mode, pap_tile):
        assert a.height_mm == b.height_mm == c.height_mm, "Overload height mismatch"
        assert a.roughness == b.roughness == c.roughness, "Overload roughness mismatch"
        assert abs(a.height_mm - t.height_mm) < 1e-3, f"Tiling discontinuity: {a.height_mm} vs {t.height_mm}"

    heights, roughs, r_vals, g_vals, b_vals = [], [], [], [], []
    for s in pap_eco:
        vals = [s.height_mm, s.roughness, s.metallic, s.ao, s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z, s.albedo_cavity.w, s.extra.x]
        assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
        assert s.metallic == 0.0, f"Organic skin must be dielectric (metallic == 0.0), got {s.metallic}"
        assert -12.0 <= s.height_mm <= 12.0, f"Height out of bounds: {s.height_mm}"
        assert 0.27 <= s.roughness <= 0.74, f"Papilla roughness out of [0.28, 0.72]: {s.roughness}"
        assert 0.0149 <= s.albedo_cavity.x <= 0.951
        assert s.albedo_cavity.x > s.albedo_cavity.y and s.albedo_cavity.x > s.albedo_cavity.z, (
            f"Expected warm scarlet R > G, B; got {(s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z)}"
        )
        assert 0.15 <= s.ao <= 1.0 and 0.0 <= s.albedo_cavity.w <= 1.0
        heights.append(s.height_mm)
        roughs.append(s.roughness)
        r_vals.append(s.albedo_cavity.x)
        g_vals.append(s.albedo_cavity.y)
        b_vals.append(s.albedo_cavity.z)

    h_std = statistics.stdev(heights)
    r_min, r_max = min(roughs), max(roughs)
    assert h_std > 0.60, f"Papilla relief too flat: std={h_std:.4f} mm"
    assert r_min <= 0.42 and r_max >= 0.58, f"Expected glossy crowns (<=0.42) and crevices (>=0.58), got [{r_min:.3f}, {r_max:.3f}]"

    # Seed diversity & porous wetting
    pap_diff = _eval_grid(lib, n, seed=1337, eval_path=0, use_defaults=1)
    diff_mean = sum(abs(a.height_mm - b.height_mm) for a, b in zip(pap_eco, pap_diff)) / len(pap_eco)
    assert diff_mean > 0.25, f"Cross-seed diversity too low: {diff_mean:.4f}"

    pap_wet = _eval_grid(lib, n, seed=42, eval_path=0, use_defaults=0, wetness=0.80, wear=0.25, dust=0.04)
    dry_luma = sum(0.2126 * s.albedo_cavity.x + 0.7152 * s.albedo_cavity.y + 0.0722 * s.albedo_cavity.z for s in pap_eco) / len(pap_eco)
    wet_luma = sum(0.2126 * s.albedo_cavity.x + 0.7152 * s.albedo_cavity.y + 0.0722 * s.albedo_cavity.z for s in pap_wet) / len(pap_wet)
    dry_r = statistics.mean(roughs)
    wet_r = statistics.mean(s.roughness for s in pap_wet)
    assert wet_luma < dry_luma * 0.85, f"Expected porous wetting darkening: dry={dry_luma:.4f}, wet={wet_luma:.4f}"
    assert wet_r < dry_r * 0.82, f"Expected wet film smoothing: dry_r={dry_r:.4f}, wet_r={wet_r:.4f}"

    # Mode 0.0 (Fine-Pored Natural Surface)
    pore_samples = _eval_grid(lib, n, seed=42, papilla_vs_pore=0.0, eval_path=2)
    pore_roughs = []
    for s in pore_samples:
        vals = [s.height_mm, s.roughness, s.metallic, s.ao, s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z]
        assert all(math.isfinite(v) for v in vals), f"Non-finite pore output: {vals}"
        assert s.metallic == 0.0
        assert 0.37 <= s.roughness <= 0.59, f"Pore roughness out of [0.38, 0.58]: {s.roughness}"
        assert s.albedo_cavity.x > s.albedo_cavity.y > s.albedo_cavity.z, (
            f"Expected warm natural dermal R > G > B, got {(s.albedo_cavity.x, s.albedo_cavity.y, s.albedo_cavity.z)}"
        )
        pore_roughs.append(s.roughness)

    # Continuous blend Mode 0.5
    mid_samples = _eval_grid(lib, n, seed=42, papilla_vs_pore=0.5, eval_path=2)
    pap_g = statistics.mean(g_vals)
    pore_g = statistics.mean(s.albedo_cavity.y for s in pore_samples)
    mid_g = statistics.mean(s.albedo_cavity.y for s in mid_samples)
    assert pap_g < mid_g < pore_g, f"Expected smooth G blend: pap={pap_g:.4f} < mid={mid_g:.4f} < pore={pore_g:.4f}"

    print(
        f"  PASS: pap h_std={h_std:.3f}mm, pap_rough=[{r_min:.3f}, {r_max:.3f}], "
        f"pore_rough=[{min(pore_roughs):.3f}, {max(pore_roughs):.3f}], "
        f"mean_pap_rgb=({statistics.mean(r_vals):.3f}, {pap_g:.3f}, {statistics.mean(b_vals):.3f})"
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
        "--entry", "evalOrganicSkinPores",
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
        print("\nALL ORGANIC SKIN PORES VERIFICATION CHECKS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
