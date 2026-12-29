#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Forest Floor Leaf Litter Verification
Validates research/surface-poc/materials/forest_floor_leaf_litter.slang:
  1. Compiles to Metal MSL (+ metallib on macOS), SPIR-V, D3D12 HLSL SM 6.0, and CPU
     shader-sharedlib via `slangc`.
  2. Executes the compiled Slang compute shaders via ctypes over a 3D metric grid.
  3. Verifies physical PBR invariants:
       - metallic == 0.0 everywhere
       - roughness strictly in [0.45, 0.92] spanning damp pressed leaves, damp humus, and dry leaves
       - physical linear albedo bounds & organic earthy/autumn chroma (R > G > B)
       - metric height bounds [-0.0085, +0.0085] m & rich relief span >= 5.0 mm
       - multi-layer masks active (dry leaves, damp leaves, twigs/needles/pebbles, contact AO)
       - MaterialEcoTraits contract exact values (0.88, 0.75, 0.65, 0.62)
       - 3D gradient accuracy & magnitude consistency
       - bit-exact seed determinism & distinct cross-seed variation
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

MATERIALS_DIR = Path(__file__).resolve().parent / "materials"
SLANG_SRC = MATERIALS_DIR / "forest_floor_leaf_litter.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/forest_floor_verify_{os.getpid()}")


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


class MaterialEcoTraits(ctypes.Structure):
    _fields_ = [
        ("soil_fertility", ctypes.c_float),
        ("crevice_growth", ctypes.c_float),
        ("root_tint_weight", ctypes.c_float),
        ("moisture_bias", ctypes.c_float),
    ]


class ForestFloorSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class ForestFloorParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("leaf_scale_m", ctypes.c_float),
        ("leaf_density", ctypes.c_float),
        ("moisture", ctypes.c_float),
        ("autumn_warmth", ctypes.c_float),
        ("twig_density", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", ForestFloorParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


class EcoTraitsEntryPointParams(ctypes.Structure):
    _fields_ = [
        ("outTraits", StructuredBuffer),
    ]


def default_params(seed: int = 42) -> ForestFloorParams:
    return ForestFloorParams(seed, 0.098, 0.94, 0.62, 0.85, 0.72, 0.00028, 0.0)


def run_slangc(target: str, out_path: Path, entry: str = "evalForestFloorBatch", extra: List[str] | None = None) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(SLANG_SRC),
        "-target", target,
        "-entry", entry,
        "-stage", "compute",
    ]
    if extra:
        cmd.extend(extra)
    cmd.extend(["-o", str(out_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_targets(build_dir: Path) -> Tuple[Path, Path]:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("metal", ".metal", []),
        ("spirv", ".spv", []),
        ("hlsl", ".hlsl", ["-profile", "cs_6_0"]),
    ]
    if platform.system() == "Darwin":
        targets.append(("metallib", ".metallib", []))

    for target, ext, extra in targets:
        out_path = build_dir / f"forest_floor_leaf_litter{ext}"
        ok, msg = run_slangc(target, out_path, extra=extra)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"forest_floor_leaf_litter{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", shared_out, entry="evalForestFloorBatch")
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")

    eco_out = build_dir / f"forest_floor_eco{shared_ext}"
    ok, msg = run_slangc("shader-sharedlib", eco_out, entry="evalForestFloorEcoTraits")
    assert ok and eco_out.exists(), f"slangc eco sharedlib failed: {msg}"
    print(f"  [OK] compiled eco lib    -> {eco_out.name} ({eco_out.stat().st_size} B)")
    return shared_out, eco_out


def eval_batch(lib_path: Path, positions: List[Tuple[float, float, float]], params: ForestFloorParams) -> List[ForestFloorSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalForestFloorBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    in_arr = (Float4 * n)(*[Float4(x, y, z, 0.0) for (x, y, z) in positions])
    out_arr = (ForestFloorSample * n)()

    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = EntryPointParams(
        params=params,
        inPositions=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        outSamples=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def eval_eco_traits(lib_path: Path) -> MaterialEcoTraits:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalForestFloorEcoTraits
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EcoTraitsEntryPointParams), ctypes.c_void_p]
    fn.restype = None

    out_arr = (MaterialEcoTraits * 1)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(1, 1, 1))
    ep = EcoTraitsEntryPointParams(
        outTraits=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), 1),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return out_arr[0]


def sample_bits(samples: List[ForestFloorSample]) -> bytes:
    buf = bytearray()
    for s in samples:
        buf.extend(
            struct.pack(
                "16f",
                s.height_m, s.roughness, s.metallic, s._pad0,
                s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
                s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z, s.albedo_linear.w,
                s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w,
            )
        )
    return bytes(buf)


def main() -> int:
    try:
        loc = len(SLANG_SRC.read_text(encoding="utf-8").splitlines())
        assert loc <= 450, f"forest_floor_leaf_litter.slang exceeds 450 LOC limit: {loc}"
        print(f"[1/5] Module LOC check: {loc} <= 450 OK")

        print("[2/5] Cross-target Slang compilation (Metal MSL + metallib + SPIR-V + HLSL SM 6.0 + CPU)...")
        shared_lib, eco_lib = compile_targets(TEMP_ROOT)

        print("[3/5] MaterialEcoTraits contract verification...")
        eco = eval_eco_traits(eco_lib)
        assert math.isclose(eco.soil_fertility, 0.88, abs_tol=1e-5), f"soil_fertility={eco.soil_fertility}"
        assert math.isclose(eco.crevice_growth, 0.75, abs_tol=1e-5), f"crevice_growth={eco.crevice_growth}"
        assert math.isclose(eco.root_tint_weight, 0.65, abs_tol=1e-5), f"root_tint_weight={eco.root_tint_weight}"
        assert math.isclose(eco.moisture_bias, 0.62, abs_tol=1e-5), f"moisture_bias={eco.moisture_bias}"
        print(
            f"  [OK] MaterialEcoTraits: soil_fertility={eco.soil_fertility:.2f} "
            f"crevice_growth={eco.crevice_growth:.2f} root_tint_weight={eco.root_tint_weight:.2f} "
            f"moisture_bias={eco.moisture_bias:.2f}"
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
        m_dry = [s.semantic_masks.x for s in samples]
        m_damp = [s.semantic_masks.y for s in samples]
        m_deb = [s.semantic_masks.z for s in samples]
        m_cav = [s.semantic_masks.w for s in samples]

        for i, s in enumerate(samples):
            vals = [
                s.height_m, s.roughness, s.metallic,
                s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
                s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            ]
            assert all(math.isfinite(v) for v in vals), f"Non-finite output at sample {i}"

        assert max(abs(m) for m in metals) == 0.0, "Metallic must be strictly 0.0 for organic forest floor"

        r_min, r_max, r_mean = min(roughs), max(roughs), statistics.mean(roughs)
        assert 0.449 <= r_min and r_max <= 0.921, f"Roughness out of physical range [0.45, 0.92]: [{r_min:.4f}, {r_max:.4f}]"
        assert (r_max - r_min) >= 0.22, f"Expected broad roughness contrast (damp pressed -> dry leaves), got span {r_max - r_min:.3f}"

        a_min = min(min(albs_r), min(albs_g), min(albs_b))
        a_max = max(max(albs_r), max(albs_g), max(albs_b))
        mean_r, mean_g, mean_b = statistics.mean(albs_r), statistics.mean(albs_g), statistics.mean(albs_b)
        std_r = statistics.stdev(albs_r)
        assert 0.002 <= a_min and a_max <= 0.88, f"Albedo out of physical linear bounds: [{a_min:.4f}, {a_max:.4f}]"
        assert mean_r > mean_g > mean_b, f"Expected warm organic earth/leaf chroma (R>G>B), got ({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f})"
        assert std_r >= 0.025, f"Albedo contrast too flat (std_r={std_r:.4f})"

        h_min, h_max = min(heights), max(heights)
        h_span_mm = (h_max - h_min) * 1000.0
        assert -0.0086 <= h_min and h_max <= 0.0086, f"Height out of bounds [-8.5, +8.5]mm: [{h_min*1000:.2f}, {h_max*1000:.2f}]mm"
        assert h_span_mm >= 5.0, f"Relief span too flat: {h_span_mm:.2f} mm < 5.0 mm"

        dry_frac = sum(1 for v in m_dry if v > 0.4) / len(samples)
        damp_frac = sum(1 for v in m_damp if v > 0.3) / len(samples)
        deb_frac = sum(1 for v in m_deb if v > 0.3) / len(samples)
        cav_mean = statistics.mean(m_cav)
        assert 0.15 <= dry_frac <= 0.85, f"Dry leaf coverage out of natural range: {dry_frac:.3f}"
        assert 0.08 <= damp_frac <= 0.80, f"Damp pressed leaf coverage out of natural range: {damp_frac:.3f}"
        assert 0.005 <= deb_frac <= 0.25, f"Twig/needle/pebble coverage out of natural range: {deb_frac:.3f}"
        assert 0.08 <= cav_mean <= 0.72, f"Contact AO / cavity mean out of range: {cav_mean:.3f}"

        print(
            f"  [OK] height=[{h_min*1000:.2f}, {h_max*1000:.2f}]mm (span={h_span_mm:.2f}mm) | "
            f"rough=[{r_min:.3f}, {r_max:.3f}] mean={r_mean:.3f} | "
            f"albedo=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}) std={std_r:.3f}"
        )
        print(
            f"  [OK] coverage: dry_leaves={dry_frac*100:.1f}% damp_leaves={damp_frac*100:.1f}% "
            f"twigs_needles_pebbles={deb_frac*100:.1f}% cavity_mean={cav_mean:.3f}"
        )

        print("[5/5] Gradient consistency & bit-exact seed determinism...")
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
            err = max(abs(c.gradient_xyz_mag.x - gx), abs(c.gradient_xyz_mag.y - gy), abs(c.gradient_xyz_mag.z - gz))
            max_grad_err = max(max_grad_err, err)
            mag = math.sqrt(c.gradient_xyz_mag.x ** 2 + c.gradient_xyz_mag.y ** 2 + c.gradient_xyz_mag.z ** 2)
            assert abs(c.gradient_xyz_mag.w - mag) < 1e-4, f"Gradient magnitude mismatch: {c.gradient_xyz_mag.w} vs {mag}"
        assert max_grad_err < 1e-2, f"Gradient finite-difference mismatch: {max_grad_err}"

        # Bit-exact determinism
        samples_repeat = eval_batch(shared_lib, positions[:256], params)
        assert sample_bits(samples[:256]) == sample_bits(samples_repeat), "Non-deterministic output detected!"

        # Distinct cross-seed variation
        samples_seed2 = eval_batch(shared_lib, positions[:256], default_params(seed=1337))
        diffs = sum(1 for a, b in zip(samples[:256], samples_seed2) if abs(a.height_m - b.height_m) > 1e-5)
        assert diffs >= 200, f"Cross-seed variation too weak: only {diffs}/256 samples changed"
        print(f"  [OK] max_grad_err={max_grad_err:.2e} | bit-exact determinism PASS | cross-seed diffs={diffs}/256")
        print("ALL FOREST FLOOR LEAF LITTER CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
