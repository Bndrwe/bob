#!/usr/bin/env python3
"""
Bob Express Material Verification: Matte Satin Porcelain / Natural Ceramic Floor Tiles.
Validates research/surface-poc/materials/tile_ceramic.slang:
  1. LOC budget (~90-140 LOC) and #include "../material_kit.slang".
  2. Cross-target compilation via slangc: Metal MSL (+ AIR on macOS), Vulkan SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Physical PBR invariants over a 64x64 UV grid:
       - metallic == 0.0 everywhere, zero NaN/Inf
       - satin porcelain tile roughness in [0.22, 0.38] vs matte cement grout in [0.86, 0.95]
       - recessed cement grout depth ~ -2.5 mm (>= 2.0 mm below tile face)
       - natural mineral stone albedo variation & lower AO in recessed grout
       - exact [0, 1)^2 seamless periodicity
       - bit-exact seed determinism, distinct cross-seed variation & wetness porosity response
License: MIT.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "tile_ceramic.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/tile_ceramic_verify_{os.getpid()}")


WRAPPER_SLANG = """\
#include "{slang_path}"

struct BatchParams {
    uint  seed;
    float wetness;
    float wear;
    float dust;
    float scale_m;
    uint  count;
    uint  _pad0;
    uint  _pad1;
};

struct SampleOut {
    float4 albedo_rough;
    float4 height_met_ao_cav;
    float4 porosity_pad;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void evalTileCeramicBatch(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<BatchParams> params,
    StructuredBuffer<float2> inUVs,
    RWStructuredBuffer<SampleOut> outSamples
) {
    uint idx = tid.x;
    if (idx >= params.count) return;
    MaterialEcoTraits eco = defaultTileCeramicEcoTraits(params.seed);
    eco.wetness = params.wetness;
    eco.wear    = params.wear;
    eco.dust    = params.dust;
    eco.scale_m = params.scale_m;

    MaterialEvalOut m = evalTileCeramic(inUVs[idx], eco);
    SampleOut s;
    s.albedo_rough      = float4(m.albedo, m.roughness);
    s.height_met_ao_cav = float4(m.height_mm, m.metallic, m.ao, m.cavity);
    s.porosity_pad      = float4(m.porosity, 0.0f, 0.0f, 0.0f);
    outSamples[idx] = s;
}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float2(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class BatchParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dust", ctypes.c_float),
        ("scale_m", ctypes.c_float),
        ("count", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
    ]


class SampleOut(ctypes.Structure):
    _fields_ = [
        ("albedo_rough", Float4),
        ("height_met_ao_cav", Float4),
        ("porosity_pad", Float4),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", ctypes.POINTER(BatchParams)),
        ("inUVs", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def resolve_slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / "tile_ceramic_harness.slang"
    wrapper.write_text(WRAPPER_SLANG.replace("{slang_path}", str(SLANG_SRC.resolve())), encoding="utf-8")
    slangc = resolve_slangc()

    targets: List[Tuple[str, str, List[str]]] = [
        ("Metal MSL", "tc.metal", [slangc, str(wrapper), "-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent), "-target", "metal", "-entry", "evalTileCeramicBatch", "-stage", "compute", "-o", str(build_dir / "tc.metal")]),
        ("Vulkan SPIR-V 1.5", "tc.spv", [slangc, str(wrapper), "-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent), "-target", "spirv", "-profile", "spirv_1_5", "-entry", "evalTileCeramicBatch", "-stage", "compute", "-o", str(build_dir / "tc.spv")]),
        ("D3D12 HLSL SM 6.0", "tc.hlsl", [slangc, str(wrapper), "-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent), "-target", "hlsl", "-profile", "sm_6_0", "-entry", "evalTileCeramicBatch", "-stage", "compute", "-o", str(build_dir / "tc.hlsl")]),
    ]
    if platform.system() == "Darwin":
        targets.append(("Metal AIR", "tc.air", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "tc.metal"), "-o", str(build_dir / "tc.air")]))

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_name = f"tc{shared_ext}"
    targets.append((
        "CPU shader-sharedlib",
        shared_name,
        [slangc, str(wrapper), "-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent), "-target", "shader-sharedlib", "-entry", "evalTileCeramicBatch", "-stage", "compute", "-o", str(build_dir / shared_name)],
    ))

    for label, fname, cmd in targets:
        r = subprocess.run(cmd, capture_output=True, text=True)
        out_p = build_dir / fname
        assert r.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 128, (
            f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        )
        print(f"  [OK] {label:20s} -> {fname} ({out_p.stat().st_size} B)")
    return build_dir / shared_name


def eval_batch(
    lib_path: Path,
    uvs: List[Tuple[float, float]],
    seed: int = 42,
    wetness: float = 0.0,
    wear: float = 0.20,
    dust: float = 0.14,
    scale_m: float = 0.90,
) -> List[SampleOut]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalTileCeramicBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(uvs)
    in_arr = (Float2 * n)(*[Float2(u, v) for (u, v) in uvs])
    out_arr = (SampleOut * n)()
    bp = BatchParams(seed, wetness, wear, dust, scale_m, n, 0, 0)
    ep = EntryPointParams(
        ctypes.pointer(bp),
        StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def check_loc_and_include() -> None:
    text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(text.splitlines())
    assert '#include "../material_kit.slang"' in text, "Missing #include \"../material_kit.slang\""
    assert "evalTileCeramic(" in text and "defaultTileCeramicEcoTraits(" in text, "Missing required entry points"
    assert 80 <= loc <= 145, f"tile_ceramic.slang LOC={loc} outside ~90-140 target"
    print(f"[1/4] LOC & include check PASS (LOC={loc}).")


def check_pbr_invariants(lib_path: Path) -> None:
    grid_n = 127
    uvs = [(x / grid_n, y / grid_n) for y in range(grid_n) for x in range(grid_n)]
    samples = eval_batch(lib_path, uvs, seed=42)

    tile_r, grout_r = [], []
    tile_h, grout_h = [], []
    tile_ao, grout_ao = [], []
    tile_por, grout_por = [], []
    tile_luma = []

    for s in samples:
        vals = (
            s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z, s.albedo_rough.w,
            s.height_met_ao_cav.x, s.height_met_ao_cav.y, s.height_met_ao_cav.z, s.height_met_ao_cav.w,
            s.porosity_pad.x,
        )
        assert all(math.isfinite(v) for v in vals), f"Non-finite value detected: {vals}"
        r, g, b, rough = s.albedo_rough.x, s.albedo_rough.y, s.albedo_rough.z, s.albedo_rough.w
        h_mm, met, ao, cav = s.height_met_ao_cav.x, s.height_met_ao_cav.y, s.height_met_ao_cav.z, s.height_met_ao_cav.w
        por = s.porosity_pad.x

        assert met == 0.0, f"Dielectric ceramic must have metallic==0.0, got {met}"
        assert 0.02 <= min(r, g, b) and max(r, g, b) <= 0.85, f"Albedo out of physical dielectric range: {(r, g, b)}"

        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if cav < 0.20:
            tile_r.append(rough)
            tile_h.append(h_mm)
            tile_ao.append(ao)
            tile_por.append(por)
            tile_luma.append(luma)
        elif cav > 0.90:
            grout_r.append(rough)
            grout_h.append(h_mm)
            grout_ao.append(ao)
            grout_por.append(por)

    assert len(tile_r) > 2500, f"Expected majority tile face samples, got {len(tile_r)}"
    assert len(grout_r) > 60, f"Expected active recessed grout samples, got {len(grout_r)}"

    assert 0.22 - 1e-4 <= min(tile_r) and max(tile_r) <= 0.38 + 1e-4, (
        f"Satin porcelain roughness out of [0.22, 0.38]: [{min(tile_r):.4f}, {max(tile_r):.4f}]"
    )
    assert 0.86 - 1e-4 <= min(grout_r) and max(grout_r) <= 0.95 + 1e-4, (
        f"Matte cement grout roughness out of [0.86, 0.95]: [{min(grout_r):.4f}, {max(grout_r):.4f}]"
    )

    mean_tile_h = statistics.mean(tile_h)
    mean_grout_h = statistics.mean(grout_h)
    recess_mm = mean_tile_h - mean_grout_h
    assert 2.0 <= recess_mm <= 3.3, f"Expected ~2.5mm grout recess, got {recess_mm:.3f}mm"
    assert statistics.mean(grout_ao) < statistics.mean(tile_ao) - 0.35, "Grout must have stronger contact AO than tile face"
    assert statistics.mean(tile_por) < 0.15 and statistics.mean(grout_por) > 0.75, "Porosity contrast invalid"
    assert statistics.stdev(tile_luma) > 0.025, f"Insufficient mineral tonal variation: stdev={statistics.stdev(tile_luma):.4f}"

    print(
        f"[3/4] PBR invariants PASS: tile_r=[{min(tile_r):.3f},{max(tile_r):.3f}] "
        f"grout_r=[{min(grout_r):.3f},{max(grout_r):.3f}] recess={recess_mm:.2f}mm "
        f"tile_luma_std={statistics.stdev(tile_luma):.3f} metallic=0.0"
    )


def check_periodicity_determinism_wetness(lib_path: Path) -> None:
    probe_uvs = [(0.13, 0.27), (0.51, 0.74), (0.88, 0.19), (0.02, 0.98), (0.33, 0.50)]
    base = eval_batch(lib_path, probe_uvs, seed=42)
    rep = eval_batch(lib_path, probe_uvs, seed=42)
    shift_x = eval_batch(lib_path, [(u + 1.0, v) for (u, v) in probe_uvs], seed=42)
    shift_y = eval_batch(lib_path, [(u, v + 1.0) for (u, v) in probe_uvs], seed=42)
    diff_seed = eval_batch(lib_path, probe_uvs, seed=1337)
    wet = eval_batch(lib_path, probe_uvs, seed=42, wetness=0.80)

    seed_delta = 0.0
    for a, b, sx, sy, ds, w in zip(base, rep, shift_x, shift_y, diff_seed, wet):
        assert a.albedo_rough.x == b.albedo_rough.x and a.height_met_ao_cav.x == b.height_met_ao_cav.x, "Non-deterministic!"
        assert abs(a.albedo_rough.x - sx.albedo_rough.x) < 1e-5 and abs(a.height_met_ao_cav.x - sx.height_met_ao_cav.x) < 1e-4, "Not periodic in U!"
        assert abs(a.albedo_rough.x - sy.albedo_rough.x) < 1e-5 and abs(a.height_met_ao_cav.x - sy.height_met_ao_cav.x) < 1e-4, "Not periodic in V!"
        assert w.albedo_rough.w < a.albedo_rough.w, "Wetness must lower surface roughness"
        seed_delta += abs(a.albedo_rough.x - ds.albedo_rough.x)
    assert seed_delta > 0.02, "Different seeds produced identical output"
    print("[4/4] Periodicity, seed determinism, cross-seed variation & wetness PASS.")


def main() -> int:
    try:
        check_loc_and_include()
        print("[2/4] Cross-target compilation via slangc...")
        lib_path = compile_targets(TEMP_ROOT)
        check_pbr_invariants(lib_path)
        check_periodicity_determinism_wetness(lib_path)
        print("ALL TILE CERAMIC CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
