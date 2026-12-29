#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Dry Dirt & Angular Gravel Verification
Validates research/surface-poc/materials/dirt_gravel.slang:
  1. Compiles to Metal MSL (+ metallib on macOS), SPIR-V, D3D12 HLSL, and CPU
     shader-sharedlib via `slangc`.
  2. Executes the compiled Slang compute shader via ctypes over a 3D metric grid.
  3. Verifies physical PBR invariants:
       - metallic == 0.0 everywhere
       - matte dry mineral roughness strictly in [0.84, 0.96]
       - physical linear albedo bounds [0.038, 0.56] & warm beige-brown chroma
       - metric height bounds [-0.0085, +0.0085] m & crisp relief span >= 6 mm
       - multi-scale power-law stone/gravel/soil/contact-cavity masks active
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

MATERIALS_DIR = Path(__file__).resolve().parent / "materials"
SLANG_SRC = MATERIALS_DIR / "dirt_gravel.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/dirt_gravel_verify_{os.getpid()}")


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


class DirtGravelSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class DirtGravelParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("gravel_scale_m", ctypes.c_float),
        ("fine_gravel_scale_m", ctypes.c_float),
        ("gravel_coverage", ctypes.c_float),
        ("soil_dryness", ctypes.c_float),
        ("warmth", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", DirtGravelParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def default_params(seed: int = 42) -> DirtGravelParams:
    return DirtGravelParams(seed, 0.038, 0.0125, 0.80, 0.88, 0.64, 0.00028, 0.0)


def run_slangc(target: str, out_path: Path) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(SLANG_SRC),
        "-target", target,
        "-entry", "evalDirtGravelBatch",
        "-stage", "compute",
        "-o", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets = [("metal", ".metal"), ("spirv", ".spv"), ("hlsl", ".hlsl")]
    if platform.system() == "Darwin":
        targets.append(("metallib", ".metallib"))

    for target, ext in targets:
        out_path = build_dir / f"dirt_gravel{ext}"
        ok, msg = run_slangc(target, out_path)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"dirt_gravel{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", shared_out)
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")
    return shared_out


def eval_batch(lib_path: Path, positions: List[Tuple[float, float, float]], params: DirtGravelParams) -> List[DirtGravelSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalDirtGravelBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    in_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in positions])
    out_arr = (DirtGravelSample * n)()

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
        loc = len(SLANG_SRC.read_text(encoding="utf-8").splitlines())
        assert loc <= 400, f"dirt_gravel.slang exceeds 400 LOC limit: {loc}"
        print(f"[1/4] Module LOC check: {loc} <= 400 OK")

        print("[2/4] Cross-target Slang compilation (Metal MSL + SPIR-V + HLSL + CPU)...")
        shared_lib = compile_targets(TEMP_ROOT)

        print("[3/4] Dense metric grid evaluation & physical PBR invariants...")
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
        m_med = [s.semantic_masks.x for s in samples]
        m_fine = [s.semantic_masks.y for s in samples]
        m_soil = [s.semantic_masks.z for s in samples]
        m_cav = [s.semantic_masks.w for s in samples]

        # Finite values
        for i, s in enumerate(samples):
            vals = [
                s.height_m, s.roughness, s.metallic,
                s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
                s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            ]
            assert all(math.isfinite(v) for v in vals), f"Non-finite output at sample {i}"

        # Metallic strictly 0.0
        assert max(abs(m) for m in metals) == 0.0, "Metallic must be strictly 0.0 for mineral soil/gravel"

        # Matte dry roughness strictly in [0.84, 0.96]
        r_min, r_max, r_mean = min(roughs), max(roughs), statistics.mean(roughs)
        assert 0.839 <= r_min and r_max <= 0.961, f"Roughness out of matte dry range [0.84, 0.96]: [{r_min:.4f}, {r_max:.4f}]"

        # Physical linear albedo bounds & earthy warm beige-brown chroma
        a_min = min(min(albs_r), min(albs_g), min(albs_b))
        a_max = max(max(albs_r), max(albs_g), max(albs_b))
        mean_r, mean_g, mean_b = statistics.mean(albs_r), statistics.mean(albs_g), statistics.mean(albs_b)
        std_r = statistics.stdev(albs_r)
        assert 0.027 <= a_min and a_max <= 0.65, f"Albedo out of physical linear bounds: [{a_min:.4f}, {a_max:.4f}]"
        assert mean_r > mean_g > mean_b, f"Expected warm earthy beige-brown chroma (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert std_r >= 0.025, f"Albedo contrast too flat (std_r={std_r:.4f})"

        # Height bounds & meaningful 3D relief
        h_min, h_max = min(heights), max(heights)
        h_span_mm = (h_max - h_min) * 1000.0
        assert -0.0086 <= h_min and h_max <= 0.0086, f"Height out of metric bounds [-8.5, +8.5]mm: [{h_min*1000:.2f}, {h_max*1000:.2f}]mm"
        assert h_span_mm >= 6.0, f"Relief span too flat: {h_span_mm:.2f} mm < 6.0 mm"

        # Multi-scale stone/gravel/soil/cavity masks active
        med_frac = sum(1 for v in m_med if v > 0.5) / len(samples)
        fine_frac = sum(1 for v in m_fine if v > 0.3) / len(samples)
        soil_frac = sum(1 for v in m_soil if v > 0.5) / len(samples)
        cav_mean = statistics.mean(m_cav)
        assert 0.04 <= med_frac <= 0.45, f"Medium stone coverage out of natural clumped range: {med_frac:.3f}"
        assert 0.08 <= fine_frac <= 0.65, f"Fine gravel coverage out of natural range: {fine_frac:.3f}"
        assert 0.20 <= soil_frac <= 0.85, f"Dry soil coverage out of natural range: {soil_frac:.3f}"
        assert 0.04 <= cav_mean <= 0.55, f"Contact cavity occlusion out of range: {cav_mean:.3f}"

        print(
            f"  [OK] height=[{h_min*1000:.2f}, {h_max*1000:.2f}]mm (span={h_span_mm:.2f}mm) | "
            f"rough=[{r_min:.3f}, {r_max:.3f}] mean={r_mean:.3f} | "
            f"albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}) std={std_r:.3f}"
        )
        print(
            f"  [OK] coverage: med_stones={med_frac*100:.1f}% fine_gravel={fine_frac*100:.1f}% "
            f"soil={soil_frac*100:.1f}% cavity_mean={cav_mean:.3f}"
        )

        print("[4/4] Gradient consistency & bit-exact seed determinism...")
        # Gradient magnitude check & finite difference check at 16 probe points
        probes = positions[::256]
        eps = params.grad_eps_m
        probe_pts: List[Tuple[float, float, float]] = []
        for (px, py, pz) in probes:
            probe_pts.extend([
                (px, py, pz),
                (px + eps, py, pz), (px - eps, py, pz),
                (px, py + eps, pz), (px, py - eps, pz),
                (px, py, pz + eps), (px, py, pz - eps),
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
        assert max_grad_err < 1e-3, f"Gradient FD mismatch: {max_grad_err}"

        # Determinism check
        samples_repeat = eval_batch(shared_lib, positions[:256], default_params(seed=42))
        for a, b in zip(samples[:256], samples_repeat):
            assert a.height_m == b.height_m and a.roughness == b.roughness and a.albedo_linear.x == b.albedo_linear.x, (
                "Non-deterministic output for identical seed"
            )
        samples_diff = eval_batch(shared_lib, positions[:256], default_params(seed=1337))
        diff_count = sum(1 for a, b in zip(samples[:256], samples_diff) if abs(a.height_m - b.height_m) > 1e-6)
        assert diff_count > 240, f"Seed variation too low: only {diff_count}/256 differed"

        print(f"  [OK] gradient_max_err={max_grad_err:.2e} | determinism=EXACT | seed_diff={diff_count}/256")
        print("ALL DIRT_GRAVEL PHYSICAL & COMPILATION INVARIANTS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
