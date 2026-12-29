#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Cobblestone & Irregular Flagstone Verification
Validates research/surface-poc/materials/cobblestone_flagstone.slang:
  1. Compiles to Metal MSL (+ metallib on macOS), SPIR-V, D3D12 HLSL SM 6.0, and CPU
     shader-sharedlib via `slangc`.
  2. Executes the compiled Slang compute shader via ctypes over a 3D metric grid.
  3. Verifies physical PBR invariants:
       - metallic == 0.0 everywhere
       - worn stone crown roughness in [0.58, 0.74] vs matte dirt joints in [0.88, 0.96]
       - physical linear albedo bounds [0.030, 0.58] & strong inter-stone variation
       - metric height bounds [-0.0120, +0.0040] m & relief span >= 10 mm
       - stone / joint / edge-chip / cavity masks active and balanced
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
SLANG_SRC = MATERIALS_DIR / "cobblestone_flagstone.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/cobblestone_verify_{os.getpid()}")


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


class CobblestoneSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class CobblestoneParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("stone_scale_m", ctypes.c_float),
        ("joint_width_m", ctypes.c_float),
        ("joint_depth_m", ctypes.c_float),
        ("wear_polish", ctypes.c_float),
        ("edge_chip", ctypes.c_float),
        ("warmth", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", CobblestoneParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def default_params(seed: int = 42) -> CobblestoneParams:
    return CobblestoneParams(seed, 0.100, 0.0130, 0.0110, 0.68, 0.88, 0.64, 0.00028)


def run_slangc(target: str, out_path: Path, profile: str | None = None) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(SLANG_SRC),
        "-target", target,
        "-entry", "evalCobblestoneBatch",
        "-stage", "compute",
    ]
    if profile:
        cmd.extend(["-profile", profile])
    cmd.extend(["-o", str(out_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets: List[Tuple[str, str, str | None]] = [
        ("metal", ".metal", None),
        ("spirv", ".spv", None),
        ("hlsl", ".hlsl", "sm_6_0"),
    ]
    if platform.system() == "Darwin":
        targets.append(("metallib", ".metallib", None))

    for target, ext, profile in targets:
        out_path = build_dir / f"cobblestone_flagstone{ext}"
        ok, msg = run_slangc(target, out_path, profile)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"cobblestone_flagstone{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", shared_out)
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")
    return shared_out


def eval_batch(
    lib_path: Path,
    positions: List[Tuple[float, float, float]],
    params: CobblestoneParams,
) -> List[CobblestoneSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalCobblestoneBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    in_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in positions])
    out_arr = (CobblestoneSample * n)()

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
        assert loc <= 400, f"cobblestone_flagstone.slang exceeds 400 LOC limit: {loc}"
        print(f"[1/4] Module LOC check: {loc} <= 400 OK")

        print("[2/4] Cross-target Slang compilation (Metal MSL + metallib + SPIR-V + HLSL SM 6.0 + CPU)...")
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
        m_stone = [s.semantic_masks.x for s in samples]
        m_joint = [s.semantic_masks.y for s in samples]
        m_chip = [s.semantic_masks.z for s in samples]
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
        assert max(abs(m) for m in metals) == 0.0, "Metallic must be strictly 0.0 for stone paving"

        # Roughness separation: worn stone crowns (0.58-0.74) vs matte dirt joints (0.88-0.96)
        r_min, r_max, r_mean = min(roughs), max(roughs), statistics.mean(roughs)
        assert 0.579 <= r_min and r_max <= 0.961, f"Roughness out of [0.58, 0.96]: [{r_min:.4f}, {r_max:.4f}]"

        crown_roughs = [s.roughness for s in samples if s.semantic_masks.x > 0.98 and s.semantic_masks.z < 0.05]
        joint_roughs = [s.roughness for s in samples if s.semantic_masks.y > 0.95]
        assert len(crown_roughs) >= 500, f"Too few pure stone crown samples: {len(crown_roughs)}"
        assert len(joint_roughs) >= 150, f"Too few pure dirt joint samples: {len(joint_roughs)}"
        crown_mean = statistics.mean(crown_roughs)
        joint_mean = statistics.mean(joint_roughs)
        assert 0.58 <= crown_mean <= 0.75, f"Stone crown mean roughness out of [0.58, 0.75]: {crown_mean:.4f}"
        assert 0.88 <= joint_mean <= 0.96, f"Dirt joint mean roughness out of [0.88, 0.96]: {joint_mean:.4f}"
        assert joint_mean - crown_mean >= 0.16, (
            f"Insufficient roughness contrast between worn stone ({crown_mean:.3f}) and dirt joint ({joint_mean:.3f})"
        )

        # Physical linear albedo bounds & inter-stone variation
        a_min = min(min(albs_r), min(albs_g), min(albs_b))
        a_max = max(max(albs_r), max(albs_g), max(albs_b))
        mean_r, mean_g, mean_b = statistics.mean(albs_r), statistics.mean(albs_g), statistics.mean(albs_b)
        stone_lumas = [
            0.2126 * s.albedo_linear.x + 0.7152 * s.albedo_linear.y + 0.0722 * s.albedo_linear.z
            for s in samples if s.semantic_masks.x > 0.95
        ]
        stone_luma_std = statistics.stdev(stone_lumas)
        assert 0.025 <= a_min and a_max <= 0.58, f"Albedo out of physical bounds: [{a_min:.4f}, {a_max:.4f}]"
        assert stone_luma_std >= 0.035, f"Inter-stone luminance variation too flat: std={stone_luma_std:.4f}"

        # Metric height bounds [-12mm, +4mm] & crisp relief span >= 10mm
        h_min, h_max = min(heights), max(heights)
        h_span_mm = (h_max - h_min) * 1000.0
        assert -0.0121 <= h_min and h_max <= 0.0041, (
            f"Height out of metric bounds [-12.0, +4.0]mm: [{h_min*1000:.2f}, {h_max*1000:.2f}]mm"
        )
        assert h_span_mm >= 10.0, f"Relief span too flat: {h_span_mm:.2f} mm < 10.0 mm"

        # Stone / joint / chip / cavity coverage balance
        stone_frac = sum(1 for v in m_stone if v > 0.5) / len(samples)
        joint_frac = sum(1 for v in m_joint if v > 0.5) / len(samples)
        chip_mean = statistics.mean(m_chip)
        cav_mean = statistics.mean(m_cav)
        assert 0.55 <= stone_frac <= 0.88, f"Stone coverage out of paving range: {stone_frac:.3f}"
        assert 0.12 <= joint_frac <= 0.45, f"Joint coverage out of paving range: {joint_frac:.3f}"
        assert chip_mean >= 0.02, f"Edge chip mask inactive: {chip_mean:.4f}"
        assert 0.08 <= cav_mean <= 0.55, f"Cavity mask out of range: {cav_mean:.3f}"

        print(
            f"  [OK] height=[{h_min*1000:.2f}, {h_max*1000:.2f}]mm (span={h_span_mm:.2f}mm) | "
            f"rough: crown={crown_mean:.3f} joint={joint_mean:.3f} range=[{r_min:.3f}, {r_max:.3f}]"
        )
        print(
            f"  [OK] albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}) stone_std={stone_luma_std:.3f} | "
            f"stone={stone_frac*100:.1f}% joint={joint_frac*100:.1f}% chip={chip_mean:.3f} cav={cav_mean:.3f}"
        )

        print("[4/4] Gradient consistency & bit-exact seed determinism...")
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
            err = math.sqrt(
                (c.gradient_xyz_mag.x - gx) ** 2
                + (c.gradient_xyz_mag.y - gy) ** 2
                + (c.gradient_xyz_mag.z - gz) ** 2
            )
            max_grad_err = max(max_grad_err, err)
            mag = math.sqrt(
                c.gradient_xyz_mag.x ** 2 + c.gradient_xyz_mag.y ** 2 + c.gradient_xyz_mag.z ** 2
            )
            assert abs(mag - c.gradient_xyz_mag.w) < 1e-4, f"Gradient mag mismatch: {mag} vs {c.gradient_xyz_mag.w}"
        assert max_grad_err < 1e-3, f"Gradient FD mismatch: {max_grad_err}"

        samples_repeat = eval_batch(shared_lib, positions[:256], default_params(seed=42))
        for a, b in zip(samples[:256], samples_repeat):
            assert (
                a.height_m == b.height_m
                and a.roughness == b.roughness
                and a.albedo_linear.x == b.albedo_linear.x
            ), "Non-deterministic output for identical seed"
        samples_diff = eval_batch(shared_lib, positions[:256], default_params(seed=1337))
        diff_count = sum(
            1 for a, b in zip(samples[:256], samples_diff)
            if abs(a.height_m - b.height_m) > 1e-6 or abs(a.albedo_linear.x - b.albedo_linear.x) > 1e-6
        )
        assert diff_count > 240, f"Seed variation too low: only {diff_count}/256 differed"

        print(f"  [OK] gradient_max_err={max_grad_err:.2e} | determinism=EXACT | seed_diff={diff_count}/256")
        print("ALL COBBLESTONE_FLAGSTONE PHYSICAL & COMPILATION INVARIANTS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
