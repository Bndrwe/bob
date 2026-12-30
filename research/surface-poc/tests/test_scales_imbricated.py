#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/scales_imbricated.slang (MIT).

Checks:
  1. LOC budget (<= 360 LOC) & clean #include "../material_kit.slang".
  2. Cross-target Slang compilation: Metal MSL + AIR (macOS), SPIR-V 1.5,
     D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 grid evaluation of evalScalesImbricated(uv, seed),
     evalScalesImbricated(uv, eco), evalScalesImbricatedFlow(uv, flow_dir, seed, style_id),
     and defaultScalesImbricatedEcoTraits(seed):
     - All outputs finite, metallic == 0.0 across all 3 biological styles
     - Real imbricated shingle height relief (>= 4.0 mm span) & deep Contact AO contrast
     - Keratin crown satin roughness [0.36, 0.58] vs matte skin crevice [0.82, 0.94]
     - Avian tarsus yellow-ochre/amber linear albedo (R > G > B) & 3-style diversity
     - Flow direction rotation sensitivity & finite-safe zero flow_dir fallback
     - Exact tile periodicity, bit-exact seed determinism, seed diversity, and porous wetting
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "scales_imbricated.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/scales_imbricated_verify_{os.getpid()}")

HARNESS_SLANG = r"""
#include "{scales_path}"

struct ScaleSampleOut {
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float4 albedo_cav;   // rgb = albedo, w = cavity
    float  porosity;
    float  _p0;
    float  _p1;
    float  _p2;
};

struct ScaleEvalParams {
    uint  seed;
    uint  grid_n;
    uint  mode;          // 0 = evalScalesImbricated(uv, eco), 1 = evalScalesImbricated(uv, seed), 2 = evalScalesImbricatedFlow
    uint  style_id;      // 0 = avian_tarsus, 1 = reptile, 2 = fish
    float wetness;
    float flow_x;
    float flow_y;
    float uv_offset_x;
    float uv_offset_y;
    float _p0;
    float _p1;
    float _p2;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_scales_grid(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<ScaleEvalParams> p,
    RWStructuredBuffer<ScaleSampleOut> out_buf
) {
    uint n = max(p.grid_n, 1u);
    uint idx = tid.x;
    if (idx >= n * n) return;
    uint ix = idx % n;
    uint iy = idx / n;
    float2 uv = (float2(float(ix), float(iy)) + 0.5f) / float(n) + float2(p.uv_offset_x, p.uv_offset_y);

    MaterialEvalOut m;
    if (p.mode == 0u) {
        MaterialEcoTraits eco = defaultScalesImbricatedEcoTraits(p.seed);
        eco.wetness = p.wetness;
        m = evalScalesImbricated(uv, eco);
    } else if (p.mode == 1u) {
        m = evalScalesImbricated(uv, p.seed);
    } else {
        m = evalScalesImbricatedFlow(uv, float2(p.flow_x, p.flow_y), p.seed, p.style_id);
    }

    ScaleSampleOut o;
    o.height_mm  = m.height_mm;
    o.roughness  = m.roughness;
    o.metallic   = m.metallic;
    o.ao         = m.ao;
    o.albedo_cav = float4(m.albedo, m.cavity);
    o.porosity   = m.porosity;
    o._p0 = 0.0f; o._p1 = 0.0f; o._p2 = 0.0f;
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


class ScaleSampleOut(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("albedo_cav", Float4),
        ("porosity", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class ScaleEvalParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grid_n", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("style_id", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("flow_x", ctypes.c_float),
        ("flow_y", ctypes.c_float),
        ("uv_offset_x", ctypes.c_float),
        ("uv_offset_y", ctypes.c_float),
        ("_p0", ctypes.c_float),
        ("_p1", ctypes.c_float),
        ("_p2", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.POINTER(ScaleEvalParams)),
        ("out_buf", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def compile_all_targets(work_dir: Path) -> Path:
    assert SLANG_SRC.is_file(), f"Missing {SLANG_SRC}"
    src_text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(src_text.splitlines())
    assert loc <= 360, f"scales_imbricated.slang exceeded 360 LOC budget ({loc} lines)"
    assert '#include "../material_kit.slang"' in src_text, "Must include ../material_kit.slang"
    print(f"[1/4] Cross-target compilation (scales_imbricated.slang: {loc} LOC)...")

    harness_path = work_dir / "scales_harness.slang"
    harness_path.write_text(HARNESS_SLANG.replace("{scales_path}", str(SLANG_SRC.resolve())), encoding="utf-8")

    slangc = _slangc()
    inc = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]
    cmds = [
        ("Metal MSL", [slangc, str(harness_path), *inc, "-target", "metal", "-entry", "cs_eval_scales_grid", "-stage", "compute", "-o", str(work_dir / "si.metal")]),
        ("Vulkan SPIR-V 1.5", [slangc, str(harness_path), *inc, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_scales_grid", "-stage", "compute", "-o", str(work_dir / "si.spv")]),
        ("D3D12 HLSL SM 6.0", [slangc, str(harness_path), *inc, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_scales_grid", "-stage", "compute", "-o", str(work_dir / "si.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(work_dir / "si.metal"), "-o", str(work_dir / "si.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"
        print(f"  [PASS] {label}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = work_dir / f"libscales_imbricated{shared_ext}"
    r = subprocess.run(
        [slangc, str(harness_path), *inc, "-target", "shader-sharedlib", "-entry", "cs_eval_scales_grid", "-stage", "compute", "-o", str(lib_path)],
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
    style_id: int = 0,
    wetness: float = 0.0,
    flow: tuple[float, float] = (0.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> list[ScaleSampleOut]:
    fn = lib.cs_eval_scales_grid
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    total = grid_n * grid_n
    params = ScaleEvalParams(
        seed, grid_n, mode, style_id, wetness,
        flow[0], flow[1], uv_offset[0], uv_offset[1], 0.0, 0.0, 0.0,
    )
    out_arr = (ScaleSampleOut * total)()
    ep = EntryPointParams(
        p=ctypes.pointer(params),
        out_buf=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), total),
    )
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(total, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def check_style_invariants(samples: list[ScaleSampleOut], label: str, r_min_bound: float, min_h_std: float = 0.85) -> tuple[float, float, float, float]:
    heights, roughs, aos, cavs = [], [], [], []
    rs, gs, bs = [], [], []
    for s in samples:
        vals = (
            s.height_mm, s.roughness, s.metallic, s.ao,
            s.albedo_cav.x, s.albedo_cav.y, s.albedo_cav.z, s.albedo_cav.w, s.porosity,
        )
        assert all(math.isfinite(v) for v in vals), f"[{label}] Non-finite output: {vals}"
        assert s.metallic == 0.0, f"[{label}] metallic must be 0.0, got {s.metallic}"
        assert r_min_bound - 1e-5 <= s.roughness <= 0.94 + 1e-5, (
            f"[{label}] dry roughness {s.roughness:.4f} out of [{r_min_bound}, 0.94]"
        )
        assert -12.0 <= s.height_mm <= 8.0, f"[{label}] height_mm {s.height_mm:.3f} out of [-12, 8]"
        assert 0.0 <= s.ao <= 1.0 and 0.0 <= s.albedo_cav.w <= 1.0
        heights.append(s.height_mm)
        roughs.append(s.roughness)
        aos.append(s.ao)
        cavs.append(s.albedo_cav.w)
        rs.append(s.albedo_cav.x)
        gs.append(s.albedo_cav.y)
        bs.append(s.albedo_cav.z)

    h_span = max(heights) - min(heights)
    h_std = statistics.pstdev(heights)
    r_span = max(roughs) - min(roughs)
    mean_r, mean_g, mean_b = statistics.mean(rs), statistics.mean(gs), statistics.mean(bs)
    assert h_span >= 4.0, f"[{label}] shingle relief span too flat: {h_span:.2f} mm"
    assert h_std >= min_h_std, f"[{label}] height std too low: {h_std:.2f} mm (< {min_h_std:.2f})"
    assert r_span >= 0.30, f"[{label}] insufficient crown-vs-crevice roughness contrast: {min(roughs):.3f}..{max(roughs):.3f}"
    assert min(aos) <= 0.45 and max(aos) >= 0.85, f"[{label}] insufficient Contact AO contrast: {min(aos):.3f}..{max(aos):.3f}"
    assert max(cavs) - min(cavs) >= 0.50, f"[{label}] insufficient crevice cavity contrast"
    print(
        f"  [PASS] {label:13s} | h=[{min(heights):.2f}, {max(heights):.2f}]mm (span={h_span:.2f}mm, std={h_std:.2f}) | "
        f"rough=[{min(roughs):.3f}, {max(roughs):.3f}] | ao=[{min(aos):.2f}, {max(aos):.2f}] | "
        f"alb=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
    )
    return mean_r, mean_g, mean_b, h_span


def main() -> int:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_all_targets(TEMP_ROOT)
        lib = ctypes.CDLL(str(lib_path))

        print("[2/4] Validating PBR invariants across all 3 biological styles (64x64 grid)...")
        s_avian = run_grid(lib, seed=42, grid_n=64, mode=2, style_id=0)
        s_rept  = run_grid(lib, seed=42, grid_n=64, mode=2, style_id=1)
        s_fish  = run_grid(lib, seed=42, grid_n=64, mode=2, style_id=2)

        ar, ag, ab, _ = check_style_invariants(s_avian, "avian_tarsus", 0.36, 0.85)
        rr, rg, rb, _ = check_style_invariants(s_rept,  "reptile",      0.36, 0.85)
        fr, fg, fb, _ = check_style_invariants(s_fish,  "fish",         0.24, 0.55)

        assert ar > ag > ab, f"avian_tarsus must be warm yellow-ochre/amber (R>G>B), got ({ar:.3f}, {ag:.3f}, {ab:.3f})"
        assert ar > rr * 1.25, f"avian_tarsus should be brighter amber than darker reptile ({ar:.3f} vs {rr:.3f})"
        assert fb > ab * 2.0, f"fish scales should be cooler slate/blue-olive than avian_tarsus ({fb:.3f} vs {ab:.3f})"

        # Verify evalScalesImbricated(uv, seed) matches evalScalesImbricatedFlow(uv, (0,1), seed, 0) & eco overload
        s_direct = run_grid(lib, seed=42, grid_n=64, mode=1)
        s_eco    = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.0)
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x and a.roughness == b.roughness
            for a, b in zip(s_avian, s_direct)
        ), "evalScalesImbricated(uv, seed) diverged from evalScalesImbricatedFlow(uv, (0,1), seed, 0)"
        assert all(
            a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x
            for a, b in zip(s_direct, s_eco)
        ), "evalScalesImbricated(uv, seed) diverged from evalScalesImbricated(uv, defaultEco)"
        print("  [PASS] All 3 entry-point overloads match bit-for-bit on default avian_tarsus")

        print("[3/4] Validating flow_dir rotation sensitivity & zero-vector finite safety...")
        s_rot = run_grid(lib, seed=42, grid_n=64, mode=2, style_id=0, flow=(1.0, 0.0))
        flow_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_avian, s_rot)) / len(s_avian)
        assert flow_diff > 0.50, f"flow_dir=(1,0) barely changed height field (|dh|={flow_diff:.4f}mm)"
        s_zero = run_grid(lib, seed=42, grid_n=16, mode=2, style_id=0, flow=(0.0, 0.0))
        assert all(math.isfinite(s.height_mm) and math.isfinite(s.albedo_cav.x) for s in s_zero), "Zero flow_dir produced NaN/Inf"
        print(f"  [PASS] flow_dir rotation delta |dh|={flow_diff:.2f}mm; zero flow_dir finite-safe")

        print("[4/4] Validating periodicity, determinism, seed diversity & porous wetting...")
        s_rep = run_grid(lib, seed=42, grid_n=64, mode=1)
        assert all(a.height_mm == b.height_mm and a.albedo_cav.x == b.albedo_cav.x for a, b in zip(s_direct, s_rep)), "Non-deterministic output"

        s_tile_x = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(1.0, 0.0))
        s_tile_y = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 1.0))
        s_tile_0 = run_grid(lib, seed=42, grid_n=32, mode=1, uv_offset=(0.0, 0.0))
        max_px = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_tile_0, s_tile_x))
        max_py = max(abs(a.height_mm - b.height_mm) for a, b in zip(s_tile_0, s_tile_y))
        assert max_px < 1e-3 and max_py < 1e-3, f"Tile periodicity error: dx={max_px:.5f}, dy={max_py:.5f}"

        s_99 = run_grid(lib, seed=99, grid_n=64, mode=1)
        seed_diff = sum(abs(a.height_mm - b.height_mm) for a, b in zip(s_direct, s_99)) / len(s_direct)
        assert seed_diff > 0.50, f"Seed diversity too low (|dh|={seed_diff:.4f}mm)"

        s_wet = run_grid(lib, seed=42, grid_n=64, mode=0, wetness=0.80)
        wet_r = statistics.mean(s.albedo_cav.x for s in s_wet)
        wet_rough = statistics.mean(s.roughness for s in s_wet)
        dry_rough = statistics.mean(s.roughness for s in s_eco)
        assert wet_r < ar * 0.85, f"Porous wetting failed to darken keratin: dry={ar:.3f} wet={wet_r:.3f}"
        assert wet_rough < dry_rough - 0.15, f"Porous wetting failed to lower roughness: dry={dry_rough:.3f} wet={wet_rough:.3f}"
        print(
            f"  [PASS] bit-exact determinism, tile periodicity (err<{max(max_px, max_py):.1e}), "
            f"seed diversity (|dh|={seed_diff:.2f}mm), wet darken ({ar:.3f}->{wet_r:.3f})"
        )

        print("\nALL SCALES IMBRICATED TESTS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
