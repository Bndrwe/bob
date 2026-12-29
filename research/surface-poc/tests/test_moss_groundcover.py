#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Natural Forest Moss Groundcover Verification
Validates research/surface-poc/materials/moss_groundcover.slang:
  1. Compiles to Metal MSL (+ metallib on macOS), SPIR-V, D3D12 HLSL SM 6.0, and CPU
     shader-sharedlib via `slangc`.
  2. Executes the compiled Slang compute shader via ctypes over a 3D metric grid.
  3. Verifies physical PBR invariants:
       - metallic == 0.0 everywhere
       - velvety matte roughness strictly in [0.82, 0.96]
       - physical linear albedo bounds & natural desaturated olive-moss chroma (ZERO neon green)
       - metric height bounds [-0.0060, +0.0100] m & rich cushion relief span >= 7 mm
       - multi-scale cushion / rosette-tip / pine-needle litter / root-AO cavity masks active
       - 3D gradient accuracy & magnitude consistency
       - bit-exact seed determinism & distinct cross-seed variation
       - module LOC <= 400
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

MATERIALS_DIR = Path(__file__).resolve().parent.parent / "materials"
SLANG_SRC = MATERIALS_DIR / "moss_groundcover.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/moss_groundcover_verify_{os.getpid()}")


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float4(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("w", ctypes.c_float),
    ]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class MossSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class MossParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("cushion_scale_m", ctypes.c_float),
        ("rosette_scale_m", ctypes.c_float),
        ("moss_coverage", ctypes.c_float),
        ("moisture", ctypes.c_float),
        ("tip_dryness", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class MaterialEcoTraits(ctypes.Structure):
    _fields_ = [
        ("soil_fertility", ctypes.c_float),
        ("crevice_growth", ctypes.c_float),
        ("root_tint_weight", ctypes.c_float),
        ("moisture_bias", ctypes.c_float),
    ]


class EcoTraitsEntryPointParams(ctypes.Structure):
    _fields_ = [("outTraits", StructuredBuffer)]


class SheenEntryPointParams(ctypes.Structure):
    _fields_ = [
        ("inArgs", StructuredBuffer),
        ("outSheen", StructuredBuffer),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", MossParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def default_params(seed: int = 42) -> MossParams:
    return MossParams(seed, 0.098, 0.038, 0.85, 0.58, 0.48, 0.00028, 0.0)


def run_slangc(
    target: str,
    out_path: Path,
    extra_args: List[str] | None = None,
    entry: str = "evalMossBatch",
) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(SLANG_SRC),
        "-DMOSS_STANDALONE_ENTRY",
        "-target", target,
        "-entry", entry,
        "-stage", "compute",
        "-o", str(out_path),
    ]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("metal", ".metal", []),
        ("spirv", ".spv", []),
        ("hlsl", ".hlsl", ["-profile", "sm_6_0"]),
    ]
    if platform.system() == "Darwin":
        targets.append(("metallib", ".metallib", []))

    for target, ext, extra in targets:
        out_path = build_dir / f"moss_groundcover{ext}"
        ok, msg = run_slangc(target, out_path, extra)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"moss_groundcover{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", shared_out)
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")

    eco_out = build_dir / f"moss_eco_traits{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", eco_out, entry="evalMossEcoTraits")
    assert ok and eco_out.exists(), f"slangc eco traits sharedlib failed: {msg}"

    sheen_out = build_dir / f"moss_sheen{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", sheen_out, entry="evalMossSheenBatch")
    assert ok and sheen_out.exists(), f"slangc sheen sharedlib failed: {msg}"
    return shared_out, eco_out, sheen_out


def eval_sheen_batch(sheen_lib_path: Path, args_list: List[Tuple[float, float, float]]) -> List[Float4]:
    lib = ctypes.CDLL(str(sheen_lib_path))
    fn = lib.evalMossSheenBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(SheenEntryPointParams), ctypes.c_void_p]
    fn.restype = None
    n = len(args_list)
    in_arr = (Float4 * n)(*[Float4(nv, r, ts, 0.0) for (nv, r, ts) in args_list])
    out_arr = (Float4 * n)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = SheenEntryPointParams(
        inArgs=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        outSheen=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def eval_eco_traits(eco_lib_path: Path) -> MaterialEcoTraits:
    lib = ctypes.CDLL(str(eco_lib_path))
    fn = lib.evalMossEcoTraits
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EcoTraitsEntryPointParams), ctypes.c_void_p]
    fn.restype = None
    out_arr = (MaterialEcoTraits * 1)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(1, 1, 1))
    ep = EcoTraitsEntryPointParams(outTraits=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), 1))
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return out_arr[0]


def eval_batch(lib_path: Path, positions: List[Tuple[float, float, float]], params: MossParams) -> List[MossSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalMossBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    in_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in positions])
    out_arr = (MossSample * n)()

    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = EntryPointParams(
        params=params,
        inPositions=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        outSamples=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def main() -> int:
    try:
        src_text = SLANG_SRC.read_text(encoding="utf-8")
        loc = len(src_text.splitlines())
        assert loc <= 400, f"moss_groundcover.slang exceeds 400 LOC limit: {loc}"
        assert "mk_voronoi_tile" not in src_text, "Organic velvet moss must not use Voronoi cracks"
        assert "mk_cushion_mounds_tile" in src_text, "Expected mk_cushion_mounds_tile for continuous velvet cushions"
        assert "moss_charlie_sheen_fuzz" in src_text, "Expected exported moss_charlie_sheen_fuzz"
        print(f"[1/5] Module LOC & R3 velvet anatomy check: {loc} <= 400 OK")

        print("[2/5] Cross-target Slang compilation (Metal MSL + metallib + SPIR-V + HLSL SM 6.0 + CPU)...")
        shared_lib, eco_lib, sheen_lib = compile_targets(TEMP_ROOT)

        print("[3/5] MaterialEcoTraits & Charlie Sheen Fuzz verification...")
        eco = eval_eco_traits(eco_lib)
        assert abs(eco.soil_fertility - 0.82) < 1e-5, f"soil_fertility mismatch: {eco.soil_fertility}"
        assert abs(eco.crevice_growth - 0.92) < 1e-5, f"crevice_growth mismatch: {eco.crevice_growth}"
        assert abs(eco.root_tint_weight - 0.78) < 1e-5, f"root_tint_weight mismatch: {eco.root_tint_weight}"
        assert abs(eco.moisture_bias - 0.80) < 1e-5, f"moisture_bias mismatch: {eco.moisture_bias}"
        sheen_out = eval_sheen_batch(sheen_lib, [(0.15, 0.85, 1.0), (0.50, 0.85, 1.0), (0.95, 0.85, 1.0), (0.20, 0.85, 0.0)])
        for i, sh in enumerate(sheen_out):
            assert all(math.isfinite(v) and v >= 0.0 for v in (sh.x, sh.y, sh.z)), f"Invalid sheen at {i}"
        assert sheen_out[0].y > sheen_out[1].y > sheen_out[2].y, (
            f"Charlie sheen must increase toward grazing angles: {sheen_out[0].y:.4f}, {sheen_out[1].y:.4f}, {sheen_out[2].y:.4f}"
        )
        assert sheen_out[3].x == 0.0 and sheen_out[3].y == 0.0 and sheen_out[3].z == 0.0, "Zero tint must yield zero sheen"
        print(
            f"  [OK] MaterialEcoTraits: soil_fertility={eco.soil_fertility:.2f} "
            f"crevice_growth={eco.crevice_growth:.2f} root_tint_weight={eco.root_tint_weight:.2f} "
            f"moisture_bias={eco.moisture_bias:.2f} | "
            f"charlie_sheen_g(0.15/0.50/0.95)=({sheen_out[0].y:.4f}/{sheen_out[1].y:.4f}/{sheen_out[2].y:.4f})"
        )

        print("[4/5] Dense metric grid evaluation & physical PBR invariants...")
        grid_n = 64
        tile_m = 0.90
        positions = [
            ((ix + 0.5) / grid_n * tile_m, (iy + 0.5) / grid_n * tile_m, 0.0)
            for iy in range(grid_n)
            for ix in range(grid_n)
        ]
        params = default_params(seed=42)
        samples = eval_batch(shared_lib, positions, params)

        heights = [s.height_m for s in samples]
        roughs = [s.roughness for s in samples]
        metals = [s.metallic for s in samples]
        albs_r = [s.albedo_linear.x for s in samples]
        albs_g = [s.albedo_linear.y for s in samples]
        albs_b = [s.albedo_linear.z for s in samples]
        m_cush = [s.semantic_masks.x for s in samples]
        m_tip = [s.semantic_masks.y for s in samples]
        m_lit = [s.semantic_masks.z for s in samples]
        m_ao = [s.semantic_masks.w for s in samples]

        # Finite values
        for i, s in enumerate(samples):
            vals = [
                s.height_m, s.roughness, s.metallic,
                s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
                s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            ]
            assert all(math.isfinite(v) for v in vals), f"Non-finite output at sample {i}"

        # Metallic strictly 0.0
        assert max(abs(m) for m in metals) == 0.0, "Metallic must be strictly 0.0 for organic moss"

        # Velvety matte roughness strictly in [0.82, 0.96]
        r_min, r_max, r_mean = min(roughs), max(roughs), statistics.mean(roughs)
        assert 0.819 <= r_min and r_max <= 0.961, (
            f"Roughness out of velvety matte range [0.82, 0.96]: [{r_min:.4f}, {r_max:.4f}]"
        )

        # Natural desaturated forest olive-moss palette (ZERO neon green!)
        a_min = min(min(albs_r), min(albs_g), min(albs_b))
        a_max = max(max(albs_r), max(albs_g), max(albs_b))
        mean_r, mean_g, mean_b = statistics.mean(albs_r), statistics.mean(albs_g), statistics.mean(albs_b)
        std_g = statistics.stdev(albs_g)
        assert 0.007 <= a_min and a_max <= 0.30, f"Albedo out of natural moss linear bounds: [{a_min:.4f}, {a_max:.4f}]"
        assert mean_g > mean_r > mean_b, (
            f"Expected natural olive-moss chroma (G>R>B), got ({mean_r:.4f}, {mean_g:.4f}, {mean_b:.4f})"
        )
        # Anti-neon guard: G/R ratio must stay earthy olive (< 1.85) and mean_g desaturated (< 0.16)
        gr_ratio = mean_g / max(mean_r, 1e-5)
        assert 1.10 <= gr_ratio <= 1.85 and mean_g <= 0.16, (
            f"Moss palette too neon/saturated or too brown: G/R={gr_ratio:.2f}, mean_g={mean_g:.4f}"
        )
        assert std_g >= 0.012, f"Moss tonal contrast too flat (std_g={std_g:.4f})"

        # Metric height bounds [-6mm, +10mm] & rich cushion relief span >= 7mm
        h_min, h_max = min(heights), max(heights)
        h_span_mm = (h_max - h_min) * 1000.0
        assert -0.0061 <= h_min and h_max <= 0.0101, (
            f"Height out of metric bounds [-6.0, +10.0]mm: [{h_min*1000:.2f}, {h_max*1000:.2f}]mm"
        )
        assert h_span_mm >= 7.0, f"Moss cushion relief span too flat: {h_span_mm:.2f} mm < 7.0 mm"

        # Multi-scale semantic masks active
        cush_frac = sum(1 for v in m_cush if v > 0.5) / len(samples)
        tip_mean = statistics.mean(m_tip)
        lit_frac = sum(1 for v in m_lit if v > 0.15) / len(samples)
        ao_mean = statistics.mean(m_ao)
        assert 0.80 <= cush_frac <= 0.92, f"Moss cushion coverage out of organic forest mat range [80%, 92%]: {cush_frac:.3f}"
        assert 0.05 <= tip_mean <= 0.65, f"Rosette/filament tip mask out of range: {tip_mean:.3f}"
        assert 0.0002 <= lit_frac <= 0.15, f"Humus clearing litter coverage out of range: {lit_frac:.4f}"
        assert 0.15 <= ao_mean <= 0.75, f"Root AO cavity mean out of range: {ao_mean:.3f}"

        print(
            f"  [OK] height=[{h_min*1000:.2f}, {h_max*1000:.2f}]mm (span={h_span_mm:.2f}mm) | "
            f"rough=[{r_min:.3f}, {r_max:.3f}] mean={r_mean:.3f} | "
            f"albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}) G/R={gr_ratio:.2f} std_g={std_g:.3f}"
        )
        print(
            f"  [OK] coverage: moss={cush_frac*100:.1f}% tip_mean={tip_mean:.3f} "
            f"litter={lit_frac*100:.2f}% root_ao={ao_mean:.3f}"
        )

        print("[5/5] Gradient consistency & bit-exact seed determinism...")
        probes = positions[::256]
        eps = params.grad_eps_m
        probe_pts: List[Tuple[float, float, float]] = []
        for (px, py, pz) in probes:
            fx, fy, fz = ctypes.c_float(px).value, ctypes.c_float(py).value, ctypes.c_float(pz).value
            fe = ctypes.c_float(eps).value
            probe_pts.extend([
                (fx, fy, fz),
                (ctypes.c_float(fx + fe).value, fy, fz), (ctypes.c_float(fx - fe).value, fy, fz),
                (fx, ctypes.c_float(fy + fe).value, fz), (fx, ctypes.c_float(fy - fe).value, fz),
                (fx, fy, ctypes.c_float(fz + fe).value), (fx, fy, ctypes.c_float(fz - fe).value),
            ])
        p_out = eval_batch(shared_lib, probe_pts, params)
        max_grad_err = 0.0
        for i in range(len(probes)):
            c = p_out[i * 7]
            gx = (p_out[i * 7 + 1].height_m - p_out[i * 7 + 2].height_m) / (2.0 * eps)
            gy = (p_out[i * 7 + 3].height_m - p_out[i * 7 + 4].height_m) / (2.0 * eps)
            gz = (p_out[i * 7 + 5].height_m - p_out[i * 7 + 6].height_m) / (2.0 * eps)
            err = math.sqrt((c.gradient_xyz_mag.x - gx) ** 2 + (c.gradient_xyz_mag.y - gy) ** 2 + (c.gradient_xyz_mag.z - gz) ** 2)
            max_grad_err = max(max_grad_err, err)
            mag = math.sqrt(c.gradient_xyz_mag.x ** 2 + c.gradient_xyz_mag.y ** 2 + c.gradient_xyz_mag.z ** 2)
            assert abs(mag - c.gradient_xyz_mag.w) < 1e-4, f"Gradient mag mismatch: {mag} vs {c.gradient_xyz_mag.w}"
        assert max_grad_err < 5e-3, f"Gradient FD mismatch: {max_grad_err}"

        # Bit-exact determinism check
        samples_repeat = eval_batch(shared_lib, positions[:256], default_params(seed=42))
        for a, b in zip(samples[:256], samples_repeat):
            assert (
                a.height_m == b.height_m
                and a.roughness == b.roughness
                and a.albedo_linear.x == b.albedo_linear.x
                and a.albedo_linear.y == b.albedo_linear.y
                and a.albedo_linear.z == b.albedo_linear.z
            ), "Non-deterministic output for identical seed"
        samples_diff = eval_batch(shared_lib, positions[:256], default_params(seed=1337))
        diff_count = sum(1 for a, b in zip(samples[:256], samples_diff) if abs(a.height_m - b.height_m) > 1e-6)
        assert diff_count > 240, f"Seed variation too low: only {diff_count}/256 differed"

        print(f"  [OK] gradient_max_err={max_grad_err:.2e} | determinism=EXACT | seed_diff={diff_count}/256")
        print("ALL MOSS_GROUNDCOVER PHYSICAL & COMPILATION INVARIANTS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
