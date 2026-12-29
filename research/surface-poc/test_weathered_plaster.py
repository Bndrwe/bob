#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Weathered Plaster Verification Suite
Tests research/surface-poc/materials/weathered_plaster.slang:
  1. Compiles with `slangc` to Metal MSL (+ metallib on macOS), SPIR-V, D3D12 HLSL,
     and CPU shader-sharedlib.
  2. Executes the compiled Slang compute shader over dense 3D metric grids via ctypes.
  3. Validates physical invariants:
     - LOC <= 400
     - All outputs finite, metallic == 0.0
     - Linear albedo strictly within [0.04, 0.82] and warm stone-cream/beige palette (R > G > B)
     - Roughness strictly matte within [0.82, 0.96] (zero plastic sheen)
     - Metric height within [-0.0070, +0.0040] m with meaningful macro+micro relief std
     - 3D finite-difference gradient consistency (< 1e-4 error)
     - Bit-exact seed determinism and distinct realizations across seeds
     - Semantic masks in [0, 1] with non-degenerate trowel, crack, spall, and cavity signals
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
from typing import Dict, List, Tuple

MATERIALS_DIR = Path(__file__).resolve().parent / "materials"
SLANG_SRC = MATERIALS_DIR / "weathered_plaster.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/weathered_plaster_verify_{os.getpid()}")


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


class WeatheredPlasterSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class WeatheredPlasterParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("trowel_scale_m", ctypes.c_float),
        ("grit_scale_m", ctypes.c_float),
        ("crack_strength", ctypes.c_float),
        ("spall_strength", ctypes.c_float),
        ("weathering", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", WeatheredPlasterParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def default_plaster(
    seed: int = 42,
    crack_strength: float = 0.72,
    spall_strength: float = 0.56,
    weathering: float = 0.68,
) -> WeatheredPlasterParams:
    return WeatheredPlasterParams(
        seed, 0.2400, 0.0022, crack_strength, spall_strength, weathering, 0.00028, 0.0
    )


def run_slangc(src: Path, target: str, entry: str, out_path: Path) -> Tuple[bool, str]:
    cmd = [
        "slangc",
        str(src),
        "-target", target,
        "-entry", entry,
        "-stage", "compute",
        "-o", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    msg = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, msg


def compile_targets(build_dir: Path) -> Path:
    assert SLANG_SRC.exists(), f"Missing module: {SLANG_SRC}"
    loc = len(SLANG_SRC.read_text(encoding="utf-8").splitlines())
    assert loc <= 400, f"weathered_plaster.slang exceeds 400 LOC budget ({loc} lines)"
    print(f"=== 1. Slang Cross-Target Compilation (weathered_plaster.slang: {loc} LOC) ===")

    entry = "evalWeatheredPlasterBatch"
    required_targets = [("metal", ".metal"), ("spirv", ".spv"), ("hlsl", ".hlsl")]
    if platform.system() == "Darwin":
        required_targets.append(("metallib", ".metallib"))

    for target, ext in required_targets:
        out_path = build_dir / f"weathered_plaster{ext}"
        ok, msg = run_slangc(SLANG_SRC, target, entry, out_path)
        assert ok, f"slangc failed for weathered_plaster -> {target}:\n{msg}"
        size = out_path.stat().st_size
        assert size > 0, f"Empty output for weathered_plaster -> {target}"
        print(f"  [PASS] weathered_plaster.slang -> {target:8s} ({size:7d} bytes)")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = build_dir / f"libweathered_plaster{shared_ext}"
    ok, msg = run_slangc(SLANG_SRC, "shader-sharedlib", entry, lib_path)
    assert ok, f"slangc shader-sharedlib failed:\n{msg}"
    print(f"  [PASS] weathered_plaster.slang -> cpu-lib  ({lib_path.stat().st_size:7d} bytes)")
    return lib_path


def eval_shader(
    lib_path: Path, params: WeatheredPlasterParams, positions: List[Tuple[float, float, float]]
) -> List[WeatheredPlasterSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalWeatheredPlasterBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    pos_arr = (Float4 * n)(*[Float4(p[0], p[1], p[2], 0.0) for p in positions])
    out_arr = (WeatheredPlasterSample * n)()

    ep = EntryPointParams(
        params=params,
        inPositions=StructuredBuffer(ctypes.cast(pos_arr, ctypes.c_void_p), n),
        outSamples=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    vi = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    fn(ctypes.byref(vi), ctypes.byref(ep), None)
    return list(out_arr)


def make_metric_grid(nx: int, ny: int, span_x: float, span_y: float, z: float = 0.017) -> List[Tuple[float, float, float]]:
    pts: List[Tuple[float, float, float]] = []
    for iy in range(ny):
        y = (iy + 0.5) / ny * span_y
        for ix in range(nx):
            x = (ix + 0.5) / nx * span_x
            pts.append((x, y, z))
    return pts


def check_physical_invariants(samples: List[WeatheredPlasterSample]) -> Dict[str, float]:
    heights, roughs = [], []
    albedos_r, albedos_g, albedos_b = [], [], []
    trowels, cracks, spalls, cavities, gmags = [], [], [], [], []

    for s in samples:
        vals = [
            s.height_m, s.roughness, s.metallic,
            s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
            s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w,
        ]
        for v in vals:
            assert math.isfinite(v), f"Non-finite value detected: {v}"

        assert s.metallic == 0.0, f"metallic must be 0.0, got {s.metallic}"
        assert -0.0070 <= s.height_m <= 0.0040, f"height_m {s.height_m:.6f} out of [-0.0070, 0.0040]"
        assert 0.82 - 1e-5 <= s.roughness <= 0.96 + 1e-5, f"roughness {s.roughness:.4f} out of [0.82, 0.96]"

        for ch_name, ch in (("R", s.albedo_linear.x), ("G", s.albedo_linear.y), ("B", s.albedo_linear.z)):
            assert 0.04 <= ch <= 0.82, f"linear albedo {ch_name}={ch:.4f} out of [0.04, 0.82]"

        for idx, mv in enumerate((s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w)):
            assert -1e-5 <= mv <= 1.0 + 1e-5, f"semantic_mask[{idx}]={mv:.4f} out of [0, 1]"

        calc_mag = math.sqrt(
            s.gradient_xyz_mag.x ** 2 + s.gradient_xyz_mag.y ** 2 + s.gradient_xyz_mag.z ** 2
        )
        assert abs(calc_mag - s.gradient_xyz_mag.w) < 1e-4, f"gradient mag mismatch ({calc_mag} vs {s.gradient_xyz_mag.w})"

        heights.append(s.height_m)
        roughs.append(s.roughness)
        albedos_r.append(s.albedo_linear.x)
        albedos_g.append(s.albedo_linear.y)
        albedos_b.append(s.albedo_linear.z)
        trowels.append(s.semantic_masks.x)
        cracks.append(s.semantic_masks.y)
        spalls.append(s.semantic_masks.z)
        cavities.append(s.semantic_masks.w)
        gmags.append(s.gradient_xyz_mag.w)

    mean_r = statistics.mean(albedos_r)
    mean_g = statistics.mean(albedos_g)
    mean_b = statistics.mean(albedos_b)
    h_std_mm = statistics.pstdev(heights) * 1000.0

    # Warm stone-cream / mineral beige palette: R > G > B
    assert mean_r > mean_g > mean_b, f"Expected warm cream-beige palette (R>G>B), got RGB=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f})"
    assert 0.25 <= mean_r <= 0.62, f"Mean linear R={mean_r:.3f} outside aged lime plaster range [0.25, 0.62]"
    assert h_std_mm >= 0.35, f"Height relief std too flat ({h_std_mm:.3f} mm)"

    # Non-degenerate morphology masks
    assert max(trowels) > 0.20, f"Trowel ridge signal too weak (max={max(trowels):.3f})"
    assert max(cracks) > 0.20, f"Hairline crack signal too weak (max={max(cracks):.3f})"
    assert max(spalls) > 0.20, f"Spall/pitting signal too weak (max={max(spalls):.3f})"
    crack_frac = sum(1 for c in cracks if c > 0.15) / len(cracks)
    assert 0.002 <= crack_frac <= 0.35, f"Hairline crack coverage should be sparse, got {crack_frac:.3f}"

    return {
        "h_min_mm": min(heights) * 1000.0,
        "h_max_mm": max(heights) * 1000.0,
        "h_std_mm": h_std_mm,
        "r_min": min(roughs),
        "r_max": max(roughs),
        "r_mean": statistics.mean(roughs),
        "alb_r": mean_r,
        "alb_g": mean_g,
        "alb_b": mean_b,
        "crack_frac": crack_frac,
        "spall_frac": sum(1 for sp in spalls if sp > 0.20) / len(spalls),
        "gmag_mean": statistics.mean(gmags),
    }


def check_gradient_consistency(lib_path: Path, params: WeatheredPlasterParams) -> float:
    eps = params.grad_eps_m
    test_pts = [
        (0.113, 0.047, 0.017),
        (0.271, 0.132, 0.029),
        (0.389, 0.219, 0.011),
        (0.512, 0.411, 0.033),
    ]
    probe_pts: List[Tuple[float, float, float]] = []
    for x, y, z in test_pts:
        probe_pts.extend([
            (x, y, z),
            (x + eps, y, z), (x - eps, y, z),
            (x, y + eps, z), (x, y - eps, z),
            (x, y, z + eps), (x, y, z - eps),
        ])
    res = eval_shader(lib_path, params, probe_pts)
    max_err = 0.0
    for i in range(len(test_pts)):
        b = i * 7
        c = res[b]
        gx = (res[b + 1].height_m - res[b + 2].height_m) / (2.0 * eps)
        gy = (res[b + 3].height_m - res[b + 4].height_m) / (2.0 * eps)
        gz = (res[b + 5].height_m - res[b + 6].height_m) / (2.0 * eps)
        err = max(
            abs(c.gradient_xyz_mag.x - gx),
            abs(c.gradient_xyz_mag.y - gy),
            abs(c.gradient_xyz_mag.z - gz),
        )
        max_err = max(max_err, err)
    assert max_err < 1e-4, f"Gradient finite-difference error too high: {max_err}"
    return max_err


def check_seed_determinism(lib_path: Path) -> float:
    pts = make_metric_grid(16, 16, 0.45, 0.45)
    a1 = eval_shader(lib_path, default_plaster(42), pts)
    a2 = eval_shader(lib_path, default_plaster(42), pts)
    b1 = eval_shader(lib_path, default_plaster(1337), pts)

    for s1, s2 in zip(a1, a2):
        assert s1.height_m == s2.height_m
        assert s1.roughness == s2.roughness
        assert s1.albedo_linear.x == s2.albedo_linear.x
        assert s1.gradient_xyz_mag.x == s2.gradient_xyz_mag.x

    mean_diff = statistics.mean(
        abs(x.height_m - y.height_m) * 1000.0 + abs(x.albedo_linear.x - y.albedo_linear.x)
        for x, y in zip(a1, b1)
    )
    assert mean_diff > 0.01, f"Different seeds produced nearly identical outputs ({mean_diff})"
    return mean_diff


def main() -> int:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_targets(TEMP_ROOT)
        grid = make_metric_grid(96, 96, 0.90, 0.90)  # 9216 metric samples over 90x90 cm

        print("\n=== 2. Executing Compiled Slang Shader & Physical Invariants ===")
        samples = eval_shader(lib_path, default_plaster(42), grid)
        st = check_physical_invariants(samples)
        grad_err = check_gradient_consistency(lib_path, default_plaster(42))
        seed_diff = check_seed_determinism(lib_path)

        print(
            f"  [PASS] height=[{st['h_min_mm']:+.2f}, {st['h_max_mm']:+.2f}]mm (std={st['h_std_mm']:.2f}mm) | "
            f"rough=[{st['r_min']:.3f}, {st['r_max']:.3f}] (mean={st['r_mean']:.3f})"
        )
        print(
            f"  [PASS] linear_rgb=({st['alb_r']:.3f}, {st['alb_g']:.3f}, {st['alb_b']:.3f}) | "
            f"crack_frac={st['crack_frac']:.3f} | spall_frac={st['spall_frac']:.3f}"
        )
        print(
            f"  [PASS] grad_fd_err={grad_err:.2e} | seed_diff={seed_diff:.3f} | gmag_mean={st['gmag_mean']:.3f}"
        )
        print("\nALL WEATHERED PLASTER CHECKS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
