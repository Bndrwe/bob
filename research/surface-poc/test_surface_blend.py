#!/usr/bin/env python3
"""Verification suite for research/surface-poc/surface_blend.slang.

Compiles via slangc to Metal MSL (+ xcrun metal AIR on macOS), SPIR-V, HLSL SM 6.0,
and CPU shader-sharedlib; verifies zero NaN/Inf, PBR energy preservation, monotonic
height-driven blending, slope/cavity/moisture gating, contact rim & porosity darkening,
Mikkelsen normal unit-length/anti-inversion, and bit-exact determinism.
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
SLANG_SRC = POC_DIR / "surface_blend.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/surface_blend_verify_{os.getpid()}")

c_f = ctypes.c_float
c_u = ctypes.c_uint32


class UInt3(ctypes.Structure):
    _fields_ = [("x", c_u), ("y", c_u), ("z", c_u)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float3(ctypes.Structure):
    _fields_ = [("x", c_f), ("y", c_f), ("z", c_f)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class BlendMatSample(ctypes.Structure):
    _fields_ = [
        ("albedo", Float3), ("roughness", c_f), ("metallic", c_f),
        ("height01", c_f), ("cavity", c_f), ("ao", c_f),
        ("sg_world", Float3), ("_pad0", c_f),
    ]


class BlendContext(ctypes.Structure):
    _fields_ = [
        ("pos_world", Float3), ("normal_geo", Float3), ("base_height01", c_f),
        ("base_cavity", c_f), ("base_curvature", c_f), ("paint_mask", c_f),
        ("seed", c_u), ("_pad0", c_f),
    ]


class BlendMaskParams(ctypes.Structure):
    _fields_ = [
        ("slope_min", c_f), ("slope_max", c_f), ("slope_weight", c_f),
        ("cavity_weight", c_f), ("cavity_power", c_f), ("height_min_m", c_f),
        ("height_max_m", c_f), ("height_weight", c_f), ("noise_scale_m", c_f),
        ("noise_warp_amp", c_f), ("noise_weight", c_f), ("paint_weight", c_f),
        ("bias", c_f), ("contrast", c_f), ("_pad0", c_f), ("_pad1", c_f),
    ]


class ContactRimParams(ctypes.Structure):
    _fields_ = [
        ("step_height_m", c_f), ("step_normal_strength", c_f),
        ("contact_ao_strength", c_f), ("rim_width", c_f),
        ("porosity_darkening", c_f), ("porosity_rough_drop", c_f),
        ("porosity_band_width", c_f), ("lip_chalk_strength", c_f),
    ]


class SurfaceBlendTestInput(ctypes.Structure):
    _fields_ = [
        ("matA", BlendMatSample), ("matB", BlendMatSample), ("ctx", BlendContext),
        ("grad_wB_world", Float3), ("_pad0", c_f), ("view_dir_world", Float3), ("_pad1", c_f),
    ]


class BlendResult(ctypes.Structure):
    _fields_ = [
        ("albedo", Float3), ("roughness", c_f), ("metallic", c_f), ("height01", c_f),
        ("ao", c_f), ("weight_b", c_f), ("contact_ao", c_f), ("porosity_wet", c_f),
        ("sg_world", Float3), ("edge_lip", c_f), ("normal_world", Float3), ("_pad0", c_f),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("mp", BlendMaskParams), ("rp", ContactRimParams),
        ("inItems", StructuredBuffer), ("outResults", StructuredBuffer),
    ]


def make_mat(albedo=(0.35, 0.14, 0.08), roughness=0.86, metallic=0.0,
             height01=0.5, cavity=0.1, ao=0.95, sg=(0.15, -0.08, 0.0)) -> BlendMatSample:
    return BlendMatSample(Float3(*albedo), roughness, metallic, height01, cavity, ao, Float3(*sg), 0.0)


def make_ctx(pos=(0.2, 0.4, 0.1), normal=(0.0, 1.0, 0.0), base_height01=0.5,
             base_cavity=0.1, base_curvature=0.0, paint_mask=0.5, seed=42) -> BlendContext:
    return BlendContext(Float3(*pos), Float3(*normal), base_height01, base_cavity, base_curvature, paint_mask, seed, 0.0)


def default_mask_params(**overrides) -> BlendMaskParams:
    vals = dict(
        slope_min=0.45, slope_max=0.85, slope_weight=0.0, cavity_weight=0.0, cavity_power=1.35,
        height_min_m=0.0, height_max_m=1.0, height_weight=0.0, noise_scale_m=0.32,
        noise_warp_amp=0.075, noise_weight=0.0, paint_weight=1.0, bias=0.0, contrast=0.04,
        _pad0=0.0, _pad1=0.0,
    )
    vals.update(overrides)
    return BlendMaskParams(**vals)


def default_rim_params(**overrides) -> ContactRimParams:
    vals = dict(
        step_height_m=0.006, step_normal_strength=0.85, contact_ao_strength=0.48, rim_width=0.22,
        porosity_darkening=1.0, porosity_rough_drop=0.0, porosity_band_width=0.0, lip_chalk_strength=0.18,
    )
    vals.update(overrides)
    return ContactRimParams(**vals)


def make_item(matA, matB, ctx, grad=(0.0, 0.0, 0.0), view=(0.0, 1.0, 0.0)) -> SurfaceBlendTestInput:
    return SurfaceBlendTestInput(matA, matB, ctx, Float3(*grad), 0.0, Float3(*view), 0.0)


def run_slangc(src: Path, target: str, entry: str, out_path: Path, extra: List[str] | None = None) -> Tuple[bool, str]:
    cmd = ["slangc", str(src), "-I", str(POC_DIR), "-target", target, "-entry", entry, "-stage", "compute"]
    if extra:
        cmd.extend(extra)
    cmd.extend(["-o", str(out_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Path:
    assert SLANG_SRC.exists(), f"Missing module: {SLANG_SRC}"
    loc = len(SLANG_SRC.read_text(encoding="utf-8").splitlines())
    print(f"=== 1. Slang Cross-Target Compilation (surface_blend.slang: {loc} LOC) ===")

    entry = "evalSurfaceBlendBatch"
    for target, ext, extra in [("metal", ".metal", []), ("spirv", ".spv", []), ("hlsl", ".hlsl", ["-profile", "sm_6_0"])]:
        out_path = build_dir / f"surface_blend{ext}"
        ok, msg = run_slangc(SLANG_SRC, target, entry, out_path, extra)
        assert ok, f"slangc failed for {target}:\n{msg}"
        assert out_path.stat().st_size > 0, f"Empty output for {target}"
        print(f"  [PASS] surface_blend.slang -> {target:8s} ({out_path.stat().st_size:7d} bytes)")

    if platform.system() == "Darwin":
        air_out = build_dir / "surface_blend.air"
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "surface_blend.metal"), "-o", str(air_out)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0 and air_out.stat().st_size > 0, f"xcrun metal AIR failed:\n{proc.stderr}"
        print(f"  [PASS] surface_blend.metal -> air      ({air_out.stat().st_size:7d} bytes)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = build_dir / f"libsurface_blend{shared_ext}"
    ok, msg = run_slangc(SLANG_SRC, "shader-sharedlib", entry, lib_path)
    assert ok, f"slangc shader-sharedlib failed:\n{msg}"
    print(f"  [PASS] surface_blend.slang -> cpu-lib  ({lib_path.stat().st_size:7d} bytes)")
    return lib_path


def eval_batch(lib: ctypes.CDLL, mp: BlendMaskParams, rp: ContactRimParams,
               items: List[SurfaceBlendTestInput]) -> List[BlendResult]:
    fn = lib.evalSurfaceBlendBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    n = len(items)
    in_arr = (SurfaceBlendTestInput * n)(*items)
    out_arr = (BlendResult * n)()
    ep = EntryPointParams(mp, rp, StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
                          StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n))
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def assert_finite_and_pbr(r: BlendResult, n_geo=(0.0, 1.0, 0.0), view=(0.0, 1.0, 0.0)) -> None:
    vals = [
        r.albedo.x, r.albedo.y, r.albedo.z, r.roughness, r.metallic, r.height01, r.ao,
        r.weight_b, r.contact_ao, r.porosity_wet, r.edge_lip,
        r.sg_world.x, r.sg_world.y, r.sg_world.z, r.normal_world.x, r.normal_world.y, r.normal_world.z,
    ]
    assert all(math.isfinite(v) for v in vals), f"Non-finite output detected: {vals}"
    for ch in (r.albedo.x, r.albedo.y, r.albedo.z):
        assert 0.02 - 1e-5 <= ch <= 0.95 + 1e-5, f"albedo out of PBR range: {ch}"
    assert 0.04 - 1e-5 <= r.roughness <= 0.98 + 1e-5, f"roughness out of range: {r.roughness}"
    assert -1e-5 <= r.metallic <= 1.0 + 1e-5 and -1e-5 <= r.ao <= 1.0 + 1e-5
    assert -1e-5 <= r.weight_b <= 1.0 + 1e-5 and 0.25 - 1e-5 <= r.contact_ao <= 1.0 + 1e-5

    nlen = math.sqrt(r.normal_world.x**2 + r.normal_world.y**2 + r.normal_world.z**2)
    assert abs(nlen - 1.0) < 1e-4, f"normal_world not unit length: {nlen}"
    ng_len = math.sqrt(sum(c * c for c in n_geo))
    if ng_len > 1e-5:
        ng = tuple(c / ng_len for c in n_geo)
        assert r.normal_world.x * ng[0] + r.normal_world.y * ng[1] + r.normal_world.z * ng[2] >= 0.25 - 1e-3
        assert abs(r.sg_world.x * ng[0] + r.sg_world.y * ng[1] + r.sg_world.z * ng[2]) < 1e-4
        v_len = math.sqrt(sum(c * c for c in view))
        if v_len > 1e-5:
            vn = tuple(c / v_len for c in view)
            if sum(vn[i] * ng[i] for i in range(3)) >= 0.0:
                assert r.normal_world.x * vn[0] + r.normal_world.y * vn[1] + r.normal_world.z * vn[2] >= 0.05 - 1e-3


def test_height_blend_monotonic_and_crisp(lib: ctypes.CDLL) -> None:
    print("=== 2. Height-Driven Blend Monotonicity & Crevice-First Filling ===")
    mp, rp = default_mask_params(paint_weight=1.0, contrast=0.04), default_rim_params()
    matA = make_mat(albedo=(0.38, 0.14, 0.08), roughness=0.88, height01=0.65)
    matB = make_mat(albedo=(0.64, 0.59, 0.49), roughness=0.90, height01=0.55)

    res = eval_batch(lib, mp, rp, [make_item(matA, matB, make_ctx(paint_mask=i / 40.0)) for i in range(41)])
    for r in res:
        assert_finite_and_pbr(r)
    assert res[0].weight_b == 0.0 and res[-1].weight_b == 1.0
    for i in range(len(res) - 1):
        assert res[i + 1].weight_b >= res[i].weight_b - 1e-6
    mid_count = sum(1 for r in res if 0.05 < r.weight_b < 0.95)
    assert mid_count <= 6, f"Transition too soft/ghostly: {mid_count}/41"

    r_mortar, r_brick = eval_batch(lib, mp, rp, [
        make_item(make_mat(height01=0.05), make_mat(height01=0.55), make_ctx(paint_mask=0.40)),
        make_item(make_mat(height01=0.90), make_mat(height01=0.55), make_ctx(paint_mask=0.40)),
    ])
    assert r_mortar.weight_b > 0.90 and r_brick.weight_b < 0.10

    hb_res = eval_batch(lib, mp, rp, [
        make_item(make_mat(height01=0.5), make_mat(height01=hb), make_ctx(paint_mask=0.5))
        for hb in [0.1, 0.3, 0.5, 0.7, 0.9]
    ])
    for i in range(len(hb_res) - 1):
        assert hb_res[i + 1].weight_b >= hb_res[i].weight_b - 1e-6
    print(f"  [PASS] Monotonicity, endpoints, crispness ({mid_count}/41), crevice-first (mortar={r_mortar.weight_b:.2f} vs brick={r_brick.weight_b:.2f})")


def test_slope_cavity_and_moisture_gating(lib: ctypes.CDLL) -> None:
    print("=== 3. Slope, Cavity/Curvature & Rising-Moisture Gating ===")
    rp, matA, matB = default_rim_params(), make_mat(height01=0.5), make_mat(height01=0.5)

    mp_slope = default_mask_params(slope_min=0.45, slope_max=0.85, slope_weight=1.0, paint_weight=1.0)
    r_wall, r_top = eval_batch(lib, mp_slope, rp, [
        make_item(matA, matB, make_ctx(normal=(1, 0, 0), paint_mask=0.85), view=(1, 0, 0)),
        make_item(matA, matB, make_ctx(normal=(0, 1, 0), paint_mask=0.85), view=(0, 1, 0)),
    ])
    assert_finite_and_pbr(r_wall, (1, 0, 0), (1, 0, 0))
    assert_finite_and_pbr(r_top, (0, 1, 0), (0, 1, 0))
    assert r_wall.weight_b < 0.01 and r_top.weight_b > 0.95

    mp_cav = default_mask_params(cavity_weight=0.95, cavity_power=1.1, paint_weight=1.0, contrast=0.04)
    r_crev, r_ridge = eval_batch(lib, mp_cav, rp, [
        make_item(make_mat(height01=0.35), make_mat(height01=0.55), make_ctx(base_height01=0.35, base_cavity=0.95, base_curvature=-0.6, paint_mask=0.42)),
        make_item(make_mat(height01=0.65), make_mat(height01=0.55), make_ctx(base_height01=0.65, base_cavity=0.0, base_curvature=0.5, paint_mask=0.42)),
    ])
    assert r_crev.weight_b > 0.90 and r_ridge.weight_b < 0.10

    mp_damp = default_mask_params(height_min_m=0.80, height_max_m=0.10, height_weight=1.0, paint_weight=0.0)
    r_bot, r_hi = eval_batch(lib, mp_damp, rp, [
        make_item(matA, matB, make_ctx(pos=(0.0, 0.05, 0.0))),
        make_item(matA, matB, make_ctx(pos=(0.0, 0.85, 0.0))),
    ])
    assert r_bot.weight_b > 0.95 and r_hi.weight_b < 0.05
    print(f"  [PASS] Slope (wall={r_wall.weight_b:.2f}, top={r_top.weight_b:.2f}), Cavity (crev={r_crev.weight_b:.2f}, ridge={r_ridge.weight_b:.2f}), Height (bot={r_bot.weight_b:.2f}, top={r_hi.weight_b:.2f})")


def test_contact_rim_porosity_and_mikkelsen_edge(lib: ctypes.CDLL) -> None:
    print("=== 4. Contact Rim AO, Porosity Darkening & Mikkelsen Edge Normal ===")
    mp = default_mask_params(paint_weight=1.0, contrast=0.05)
    rp = default_rim_params(
        step_height_m=0.008, step_normal_strength=1.0, contact_ao_strength=0.55, rim_width=0.25,
        porosity_darkening=0.64, porosity_rough_drop=0.28, porosity_band_width=0.25, lip_chalk_strength=0.25,
    )
    matA = make_mat(albedo=(0.40, 0.20, 0.12), roughness=0.88, height01=0.5, sg=(0, 0, 0))
    matB = make_mat(albedo=(0.62, 0.58, 0.50), roughness=0.90, height01=0.5, sg=(0, 0, 0))

    r_dry, r_outer, r_inner, r_deep = eval_batch(lib, mp, rp, [
        make_item(matA, matB, make_ctx(paint_mask=0.05), grad=(0.0, 0.0, 0.0)),
        make_item(matA, matB, make_ctx(paint_mask=0.47), grad=(3.5, 0.0, 0.0)),
        make_item(matA, matB, make_ctx(paint_mask=0.53), grad=(3.5, 0.0, 0.0)),
        make_item(matA, matB, make_ctx(paint_mask=0.95), grad=(0.0, 0.0, 0.0)),
    ])
    for r in (r_dry, r_outer, r_inner, r_deep):
        assert_finite_and_pbr(r)
    assert r_outer.contact_ao < 0.80 and r_outer.porosity_wet > 0.30
    assert r_outer.albedo.x < r_dry.albedo.x * 0.90 and r_outer.roughness < r_dry.roughness - 0.05
    assert r_inner.edge_lip > 0.30
    assert r_outer.normal_world.x < -0.15 and abs(r_dry.normal_world.x) < 1e-4

    r_stress = eval_batch(lib, mp, rp, [
        make_item(make_mat(sg=(50, -40, 25)), make_mat(sg=(-60, 30, -10)),
                  make_ctx(paint_mask=0.5), grad=(100, 50, -80), view=(0.995, 0.0998, 0.0))
    ])[0]
    assert_finite_and_pbr(r_stress, (0, 1, 0), (0.995, 0.0998, 0.0))
    print(f"  [PASS] Contact AO={r_outer.contact_ao:.2f}, Porosity wet={r_outer.porosity_wet:.2f}, Edge lip={r_inner.edge_lip:.2f}, Edge normal.x={r_outer.normal_world.x:.3f}, Grazing stress OK")


def test_determinism_and_seed_variation(lib: ctypes.CDLL) -> None:
    print("=== 5. Bit-Exact Determinism & Seed Variation ===")
    mp = default_mask_params(noise_weight=0.85, paint_weight=0.15, noise_scale_m=0.25, noise_warp_amp=0.06, contrast=0.04)
    rp, matA, matB = default_rim_params(), make_mat(height01=0.45), make_mat(height01=0.55)
    pts = [(i * 0.073, j * 0.061, 0.02) for i in range(8) for j in range(8)]
    items_42 = [make_item(matA, matB, make_ctx(pos=p, seed=42), grad=(0.5, 0, 0)) for p in pts]
    items_99 = [make_item(matA, matB, make_ctx(pos=p, seed=99), grad=(0.5, 0, 0)) for p in pts]

    run1, run2, run99 = eval_batch(lib, mp, rp, items_42), eval_batch(lib, mp, rp, items_42), eval_batch(lib, mp, rp, items_99)
    for a, b in zip(run1, run2):
        assert a.weight_b == b.weight_b and a.albedo.x == b.albedo.x and a.normal_world.x == b.normal_world.x
    diff_count = sum(1 for a, b in zip(run1, run99) if abs(a.weight_b - b.weight_b) > 1e-3)
    assert diff_count >= 10
    print(f"  [PASS] Bit-exact determinism across 64 samples; {diff_count}/64 varied across seeds 42 vs 99")


def main() -> int:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib = ctypes.CDLL(str(compile_targets(TEMP_ROOT)))
        test_height_blend_monotonic_and_crisp(lib)
        test_slope_cavity_and_moisture_gating(lib)
        test_contact_rim_porosity_and_mikkelsen_edge(lib)
        test_determinism_and_seed_variation(lib)
        print("\n[SUCCESS] All surface_blend.slang compilation and physical invariant tests passed.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
