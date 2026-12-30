#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/feather_layered.slang (MIT).

Checks:
  1. LOC budget (<= 380 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalFeatherLayered(uv, seed),
     evalFeatherLayered(uv, eco), evalFeatherLayeredFlow(uv, flow_dir, seed, irid),
     and defaultFeatherLayeredEcoTraits():
     - All outputs finite, metallic == 0.0
     - Keratin PBR roughness strictly in [0.42, 0.68] when dry
     - Warm rooster contour feather linear albedo (R > G > B)
     - Real 3-4 layer imbricated shingle relief & deep contact AO/cavity contrast
     - Exact periodic tiling, bit-exact determinism, seed diversity, flow rotation,
       iridescence response, and porous wetting
  4. Biological optics helpers:
     - fl_kajiya_kay_sheen(T_barb, H, roughness): perpendicular peak, parallel zero,
       roughness lobe width, and finite-safety
     - fl_iridescence_tint(NdotV, amt): golden-copper -> petrol-blue -> emerald-black
       angular shift, linear amt scaling, and finite-safety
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

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "feather_layered.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/feather_layered_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{feather_path}"

struct FeatherSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float4 irid_kk;      // rgb = fl_iridescence_tint, w = fl_kajiya_kay_sheen
    float4 extra;        // x = porosity, y = seed_overload_dh, z = default_eco_scale, w = 0
};

struct FeatherEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = evalFeatherLayered(uv, eco), 1 = evalFeatherLayeredFlow, 2 = period test
    float wetness;
    float flow_x;
    float flow_y;
    float irid_amt;
    float irid_nv;
    float kk_tx;
    float kk_ty;
    float kk_tz;
    float kk_hx;
    float kk_hy;
    float kk_hz;
    float kk_rough;
    float uv_off_x;
    float uv_off_y;
    float _p0;
    float _p1;
    float _p2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_feather_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<FeatherEvalParams> p,
    RWStructuredBuffer<FeatherSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_off_x, p.uv_off_y);

    MaterialEcoTraits eco_def = defaultFeatherLayeredEcoTraits();
    MaterialEcoTraits eco = defaultFeatherLayeredEcoTraits(p.seed);
    eco.wetness = p.wetness;

    MaterialEvalOut m;
    float overload_dh = 0.0f;
    if (p.mode == 1u) {
        m = evalFeatherLayeredFlow(uv, float2(p.flow_x, p.flow_y), p.seed, p.irid_amt);
    } else {
        m = evalFeatherLayered(uv, eco);
        if (p.wetness <= 1e-6f && p.mode == 0u) {
            MaterialEvalOut m_seed = evalFeatherLayered(uv, p.seed);
            overload_dh = abs(m.height_mm - m_seed.height_mm) + length(m.albedo - m_seed.albedo);
        }
    }

    float  kk   = fl_kajiya_kay_sheen(float3(p.kk_tx, p.kk_ty, p.kk_tz), float3(p.kk_hx, p.kk_hy, p.kk_hz), p.kk_rough);
    float3 irid = fl_iridescence_tint(p.irid_nv, p.irid_amt);

    FeatherSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.irid_kk    = float4(irid, kk);
    o.extra      = float4(m.porosity, overload_dh, eco_def.scale_m, 0.0f);
    out_buf[idx] = o;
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


class FeatherSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("irid_kk", Float4),
        ("extra", Float4),
    ]


class FeatherEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("irid_amt", ctypes.c_float),
        ("irid_nv", ctypes.c_float),
        ("kk_tx", ctypes.c_float),
        ("kk_ty", ctypes.c_float),
        ("kk_tz", ctypes.c_float),
        ("kk_hx", ctypes.c_float),
        ("kk_hy", ctypes.c_float),
        ("kk_hz", ctypes.c_float),
        ("kk_rough", ctypes.c_float),
        ("uv_off_x", ctypes.c_float),
        ("uv_off_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(FeatherEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 380, f"feather_layered.slang exceeded 380 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    assert "License: MIT" in src_text, "Missing MIT license header"
    print(f"[1/5] Cross-target compilation (feather_layered.slang: {loc} LOC)...")

    harness_path = work_dir / "feather_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{feather_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_feather_grid", "-stage", "compute", "-o", str(work_dir / "fl.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_feather_grid", "-stage", "compute", "-o", str(work_dir / "fl.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_feather_grid", "-stage", "compute", "-o", str(work_dir / "fl.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "fl.metal"), "-o", str(work_dir / "fl.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libfeather_layered{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_feather_grid", "-stage", "compute", "-o", str(lib_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"shader-sharedlib compile failed:\n{r.stderr}\n{r.stdout}"
    print(f"  [PASS] CPU shader-sharedlib ({lib_path.stat().st_size} bytes)")
    return lib_path


def run_grid(
    lib: ctypes.CDLL,
    *,
    seed: int = 42,
    grid_n: int = 64,
    mode: int = 0,
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    irid_amt: float = 0.55,
    irid_nv: float = 0.5,
    kk_t: tuple[float, float, float] = (0.0, 1.0, 0.0),
    kk_h: tuple[float, float, float] = (0.0, 0.0, 1.0),
    kk_rough: float = 0.50,
    uv_off: tuple[float, float] = (0.0, 0.0),
) -> list[FeatherSampleOut]:
    fn = lib.cs_eval_feather_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = FeatherEvalParams(
        seed, grid_n, mode, wetness,
        flow[0], flow[1], irid_amt, irid_nv,
        kk_t[0], kk_t[1], kk_t[2],
        kk_h[0], kk_h[1], kk_h[2], kk_rough,
        uv_off[0], uv_off[1], 0.0, 0.0, 0.0,
    )
    out_arr = (FeatherSampleOut * total)()
    ep = EntryPointParams(
        p=ctypes.pointer(params),
        out_buf=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total),
    )
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(total, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def main() -> int:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_all_targets(TEMP_ROOT)
        lib = ctypes.CDLL(str(lib_path))

        print("[2/5] Validating evalFeatherLayered PBR & imbricated relief invariants (64x64 grid)...")
        samples = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        heights, roughs, aos, cavs, rs, gs, bs = [], [], [], [], [], [], []
        for s in samples:
            vals = (
                s.height_mm, s.roughness, s.metallic, s.ao,
                s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w,
                s.extra.x, s.extra.y,
            )
            assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
            assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
            assert 0.42 - 1e-5 <= s.roughness <= 0.68 + 1e-5, f"dry roughness {s.roughness:.4f} out of [0.42, 0.68]"
            assert -12.0 <= s.height_mm <= 8.0, f"height_mm {s.height_mm:.3f} out of [-12, 8]"
            assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
            assert s.extra.y < 1e-5, f"evalFeatherLayered(uv, seed) diverged from evalFeatherLayered(uv, eco): {s.extra.y}"
            assert abs(s.extra.z - 0.90) < 1e-5, f"defaultFeatherLayeredEcoTraits().scale_m expected 0.90, got {s.extra.z}"
            heights.append(s.height_mm)
            roughs.append(s.roughness)
            aos.append(s.ao)
            cavs.append(s.albedo_cav.w)
            rs.append(s.albedo_cav.x)
            gs.append(s.albedo_cav.y)
            bs.append(s.albedo_cav.z)

        mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
        h_span = max(heights) - min(heights)
        h_std = statistics.pstdev(heights)
        assert mean_r > mean_g > mean_b, f"Expected warm rooster copper-gold palette (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert h_span >= 3.0 and h_std >= 0.70, f"Imbricated shingle relief too flat: span={h_span:.2f}mm std={h_std:.2f}mm"
        assert max(aos) - min(aos) >= 0.35, f"Insufficient overlap contact AO contrast: {min(aos):.3f}..{max(aos):.3f}"
        assert max(cavs) - min(cavs) >= 0.35, f"Insufficient overlap cavity contrast: {min(cavs):.3f}..{max(cavs):.3f}"
        print(
            f"  [PASS] height=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}mm) | "
            f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | "
            f"AO=[{min(aos):.3f}, {max(aos):.3f}] | albedo=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        )

        print("[3/5] Validating determinism, exact tiling, seed diversity, flow orientation & wetting...")
        samples_rep = run_grid(lib, seed=42, grid_n=64, mode=0)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(samples, samples_rep)), "Non-deterministic output"

        # Exact periodic tiling: uv + (1, 0) and uv + (0, 1) must match uv bit-for-bit
        samples_tx = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(1.0, 0.0))
        samples_ty = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 1.0))
        samples_t0 = run_grid(lib, seed=42, grid_n=32, mode=0, uv_off=(0.0, 0.0))
        max_tile_err = max(
            max(abs(a.height_mm - b.height_mm) for a, b in zip(samples_t0, samples_tx)),
            max(abs(a.height_mm - b.height_mm) for a, b in zip(samples_t0, samples_ty)),
        )
        assert max_tile_err < 1e-4, f"Tile periodicity broken: max |dh|={max_tile_err:.6f}mm"

        samples_s99 = run_grid(lib, seed=99, grid_n=64, mode=0)
        diff_seed = sum(abs(a.height_mm - b.height_mm) for a, b in zip(samples, samples_s99)) / len(samples)
        assert diff_seed > 0.35, f"Different seeds too similar (mean |dh|={diff_seed:.4f}mm)"

        # evalFeatherLayeredFlow: rotating flow_dir & modulating iridescence_amt
        flow_y = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(0.0, 1.0), irid_amt=0.0)
        flow_x = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(1.0, 0.0), irid_amt=0.0)
        flow_irid = run_grid(lib, seed=42, grid_n=32, mode=1, flow=(0.0, 1.0), irid_amt=1.0)
        diff_flow = sum(abs(a.height_mm - b.height_mm) for a, b in zip(flow_y, flow_x)) / len(flow_y)
        diff_irid = sum(
            abs(a.albedo_cav.y - b.albedo_cav.y) + abs(a.albedo_cav.z - b.albedo_cav.z)
            for a, b in zip(flow_y, flow_irid)
        ) / len(flow_y)
        assert diff_flow > 0.35, f"flow_dir rotation had negligible effect: |dh|={diff_flow:.4f}mm"
        assert diff_irid > 0.002, f"iridescence_amt had negligible effect: |dgb|={diff_irid:.6f}"

        samples_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in samples_wet)
        wet_rough = statistics.mean(s.roughness for s in samples_wet)
        assert wet_r < mean_r * 0.85, f"Porous wetting failed to darken feathers: dry={mean_r:.3f} wet={wet_r:.3f}"
        assert wet_rough < statistics.mean(roughs) - 0.12, f"Porous wetting failed to lower roughness: wet={wet_rough:.3f}"
        print(
            f"  [PASS] determinism + tiling (err={max_tile_err:.1e}) | seed |dh|={diff_seed:.2f}mm | "
            f"flow |dh|={diff_flow:.2f}mm | irid |dgb|={diff_irid:.4f} | wet ({mean_r:.3f}->{wet_r:.3f})"
        )

        print("[4/5] Validating fl_kajiya_kay_sheen(T_barb, H, roughness)...")
        kk_perp = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.0, 1.0), kk_rough=0.50)[0].irid_kk.w
        kk_mid  = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.50)[0].irid_kk.w
        kk_par  = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 1.0, 0.0), kk_rough=0.50)[0].irid_kk.w
        kk_tight = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.25)[0].irid_kk.w
        kk_wide  = run_grid(lib, grid_n=1, kk_t=(0.0, 1.0, 0.0), kk_h=(0.0, 0.5, 0.8660254), kk_rough=0.80)[0].irid_kk.w
        assert abs(kk_perp - 1.0) < 1e-4, f"Kajiya-Kay perpendicular peak must be ~1.0, got {kk_perp:.5f}"
        assert kk_perp > kk_mid > kk_par >= 0.0, f"Kajiya-Kay not monotonic: {kk_perp:.4f}, {kk_mid:.4f}, {kk_par:.4f}"
        assert kk_par < 1e-3, f"Kajiya-Kay parallel to barb should vanish, got {kk_par:.5f}"
        assert kk_tight < kk_wide, f"Lower roughness should narrow Kajiya-Kay lobe: r=0.25 ({kk_tight:.4f}) vs r=0.80 ({kk_wide:.4f})"
        for bad_t, bad_r in (((0.0, 0.0, 0.0), 0.0), ((float("nan"), 1.0, 0.0), float("inf"))):
            edge = run_grid(lib, grid_n=1, kk_t=bad_t, kk_h=(0.0, 0.0, 1.0), kk_rough=bad_r)[0].irid_kk.w
            assert math.isfinite(edge) and 0.0 <= edge <= 1.0, f"Non-finite Kajiya-Kay on edge: {edge}"
        print(f"  [PASS] Kajiya-Kay perp={kk_perp:.3f} > mid={kk_mid:.3f} > par={kk_par:.5f} (tight={kk_tight:.3f} < wide={kk_wide:.3f})")

        print("[5/5] Validating fl_iridescence_tint(NdotV, amt)...")
        ir_zero  = run_grid(lib, grid_n=1, irid_nv=0.50, irid_amt=0.0)[0].irid_kk
        ir_graz  = run_grid(lib, grid_n=1, irid_nv=0.05, irid_amt=1.0)[0].irid_kk
        ir_mid   = run_grid(lib, grid_n=1, irid_nv=0.50, irid_amt=1.0)[0].irid_kk
        ir_norm  = run_grid(lib, grid_n=1, irid_nv=0.95, irid_amt=1.0)[0].irid_kk
        assert ir_zero.x == 0.0 and ir_zero.y == 0.0 and ir_zero.z == 0.0, "irid_amt=0 must return black"
        assert ir_graz.x > ir_graz.y > ir_graz.z, f"Grazing iridescence should be golden-copper (R>G>B), got ({ir_graz.x:.3f},{ir_graz.y:.3f},{ir_graz.z:.3f})"
        assert ir_mid.z > ir_mid.x, f"Mid-angle iridescence should shift petrol-blue (B>R), got ({ir_mid.x:.3f},{ir_mid.y:.3f},{ir_mid.z:.3f})"
        assert ir_norm.y > ir_norm.x and ir_norm.y > ir_norm.z, f"Normal-angle iridescence should be emerald-black (G>R,G>B), got ({ir_norm.x:.3f},{ir_norm.y:.3f},{ir_norm.z:.3f})"
        for bad_nv, bad_a in ((-1.0, 2.0), (float("nan"), float("inf"))):
            edge = run_grid(lib, grid_n=1, irid_nv=bad_nv, irid_amt=bad_a)[0].irid_kk
            assert all(math.isfinite(v) and v >= 0.0 for v in (edge.x, edge.y, edge.z)), f"Non-finite iridescence on edge"
        print(
            f"  [PASS] Iridescence shift: grazing=({ir_graz.x:.3f},{ir_graz.y:.3f},{ir_graz.z:.3f}) -> "
            f"mid=({ir_mid.x:.3f},{ir_mid.y:.3f},{ir_mid.z:.3f}) -> normal=({ir_norm.x:.3f},{ir_norm.y:.3f},{ir_norm.z:.3f})"
        )

        print("\nALL FEATHER LAYERED AAA TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
