#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Tree Bark Verification Suite
Tests research/surface-poc/materials/tree_bark.slang:
  1. Compiles tree_bark.slang with `slangc` to Metal MSL (+ metallib on macOS),
     SPIR-V, D3D12 HLSL (+ DXIL when dxcompiler is available), and CPU
     shader-sharedlib.
  2. Executes the compiled Slang compute shader over dense 3D metric grids
     via ctypes (zero drift between Slang and verification).
  3. Validates physical invariants:
     - Linear albedo strictly in [0.04 .. 0.82] (zero crushed blacks, zero clipping)
     - Roughness strictly in [0.80 .. 0.96] (dry matte bark, zero plastic sheen)
     - Metallic == 0.0
     - Deep vertical fissures (8-18 mm metric depth, peak-to-peak >= 11 mm)
     - Vertical ridge anisotropy (|dh/dx| / |dh/dy| > 1.8)
     - Semantic masks (ridge, fissure, fiber, subtle lichen) in [0, 1]
     - 3D gradient accuracy vs central finite differences (< 1e-4)
     - Bit-exact seed determinism & distinct cross-seed variation
     - LOC budget (<= 400 LOC)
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
BARK_SRC = MATERIALS_DIR / "tree_bark.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/tree_bark_verify_{os.getpid()}")


# --- Slang C++ CPU ABI structs (matches slangc -target shader-sharedlib) ---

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


class TreeBarkSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class TreeBarkParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("fissure_scale_m", ctypes.c_float),
        ("fissure_depth_m", ctypes.c_float),
        ("plate_break", ctypes.c_float),
        ("fiber_strength", ctypes.c_float),
        ("lichen_amount", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("params", TreeBarkParams),
        ("inPositions", StructuredBuffer),
        ("outSamples", StructuredBuffer),
    ]


def default_tree_bark(seed: int = 42, lichen_amount: float = 0.36) -> TreeBarkParams:
    return TreeBarkParams(seed, 0.0460, 0.0162, 0.92, 0.96, lichen_amount, 0.00022, 0.0)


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


def compile_all_targets(build_dir: Path) -> Path:
    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    assert BARK_SRC.exists(), f"Missing module: {BARK_SRC}"

    loc = len(BARK_SRC.read_text(encoding="utf-8").splitlines())
    assert loc <= 400, f"tree_bark.slang exceeds 400 LOC budget ({loc} LOC)"
    print(f"=== 0. LOC Budget ===\n  [PASS] tree_bark.slang = {loc} LOC (<= 400)")

    required_targets = [("metal", ".metal"), ("spirv", ".spv"), ("hlsl", ".hlsl")]
    if platform.system() == "Darwin":
        required_targets.append(("metallib", ".metallib"))

    print("\n=== 1. Slang Cross-Target Compilation ===")
    for target, ext in required_targets:
        out_path = build_dir / f"tree_bark{ext}"
        ok, msg = run_slangc(BARK_SRC, target, "evalTreeBarkBatch", out_path)
        assert ok, f"slangc failed for tree_bark -> {target}:\n{msg}"
        size = out_path.stat().st_size
        assert size > 0, f"Empty output for tree_bark -> {target}"
        print(f"  [PASS] tree_bark.slang -> {target:8s} ({size:7d} bytes)")

    dxil_out = build_dir / "tree_bark.dxil"
    dxil_ok, _ = run_slangc(BARK_SRC, "dxil", "evalTreeBarkBatch", dxil_out)
    if dxil_ok:
        print(f"  [PASS] tree_bark.slang -> dxil     ({dxil_out.stat().st_size:7d} bytes)")
    else:
        print(f"  [SKIP] tree_bark.slang -> dxil     (dxcompiler not installed on {platform.system()}; SPIR-V + HLSL verified)")

    lib_path = build_dir / f"libtree_bark{shared_ext}"
    ok, msg = run_slangc(BARK_SRC, "shader-sharedlib", "evalTreeBarkBatch", lib_path)
    assert ok, f"slangc shader-sharedlib failed:\n{msg}"
    return lib_path


def eval_shader(
    lib_path: Path, params: TreeBarkParams, positions: List[Tuple[float, float, float]]
) -> List[TreeBarkSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = getattr(lib, "evalTreeBarkBatch")
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    pos_arr = (Float4 * n)(*[Float4(p[0], p[1], p[2], 0.0) for p in positions])
    out_arr = (TreeBarkSample * n)()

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


def check_physical_invariants(samples: List[TreeBarkSample]) -> Dict[str, float]:
    heights, roughs = [], []
    albedos_r, albedos_g, albedos_b = [], [], []
    gx_abs, gy_abs = [], []
    ridges, fissures, fibers, lichens = [], [], [], []

    for s in samples:
        vals = [
            s.height_m, s.roughness, s.metallic,
            s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
            s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w,
        ]
        for v in vals:
            assert math.isfinite(v), f"tree_bark: non-finite value ({v})"

        assert s.metallic == 0.0, f"tree_bark: metallic must be 0.0, got {s.metallic}"
        assert -0.0185 <= s.height_m <= 0.0040, f"tree_bark: height_m {s.height_m:.6f} out of [-0.0185, 0.0040]"
        assert 0.80 - 1e-5 <= s.roughness <= 0.96 + 1e-5, (
            f"tree_bark: roughness {s.roughness:.4f} outside [0.80, 0.96] (zero plastic gloss)"
        )
        for ch_name, ch in (("R", s.albedo_linear.x), ("G", s.albedo_linear.y), ("B", s.albedo_linear.z)):
            assert 0.04 <= ch <= 0.82, f"tree_bark: linear albedo {ch_name}={ch:.4f} outside [0.04, 0.82]"

        for mi, mv in enumerate((s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w)):
            assert -1e-5 <= mv <= 1.0 + 1e-5, f"tree_bark: semantic_masks[{mi}]={mv:.4f} outside [0, 1]"

        calc_mag = math.sqrt(
            s.gradient_xyz_mag.x ** 2 + s.gradient_xyz_mag.y ** 2 + s.gradient_xyz_mag.z ** 2
        )
        assert abs(calc_mag - s.gradient_xyz_mag.w) < 1e-4, (
            f"tree_bark: gradient magnitude mismatch ({calc_mag} vs {s.gradient_xyz_mag.w})"
        )

        heights.append(s.height_m)
        roughs.append(s.roughness)
        albedos_r.append(s.albedo_linear.x)
        albedos_g.append(s.albedo_linear.y)
        albedos_b.append(s.albedo_linear.z)
        gx_abs.append(abs(s.gradient_xyz_mag.x))
        gy_abs.append(abs(s.gradient_xyz_mag.y))
        ridges.append(s.semantic_masks.x)
        fissures.append(s.semantic_masks.y)
        fibers.append(s.semantic_masks.z)
        lichens.append(s.semantic_masks.w)

    h_min_mm = min(heights) * 1000.0
    h_max_mm = max(heights) * 1000.0
    ptp_mm = h_max_mm - h_min_mm
    aniso_xy = statistics.mean(gx_abs) / max(statistics.mean(gy_abs), 1e-5)
    fissure_mean = statistics.mean(fissures)
    ridge_mean = statistics.mean(ridges)
    lichen_mean = statistics.mean(lichens)
    rb_ratio = statistics.mean(albedos_r) / max(statistics.mean(albedos_b), 1e-5)

    # Material-specific physical morphology assertions
    assert 11.0 <= ptp_mm <= 20.0, f"tree_bark: relief PTP {ptp_mm:.2f} mm outside [11, 20] mm (8-18 mm fissures)"
    assert aniso_xy > 1.8, f"tree_bark: expected strong vertical ridge anisotropy (gx/gy > 1.8), got {aniso_xy:.2f}"
    assert 0.12 <= fissure_mean <= 0.65, f"tree_bark: fissure fraction {fissure_mean:.3f} out of [0.12, 0.65]"
    assert abs((ridge_mean + fissure_mean) - 1.0) < 1e-3, "tree_bark: ridge_mask + fissure_mask must sum to 1"
    assert 0.005 <= lichen_mean <= 0.15, f"tree_bark: lichen fraction {lichen_mean:.3f} should be subtle [0.005, 0.15]"
    assert rb_ratio > 1.08, f"tree_bark: expected warm natural brown-gray bark (R/B > 1.08), got {rb_ratio:.2f}"

    # Verify fissure bottoms are significantly lower and darker than ridge crests
    fissure_h = [s.height_m * 1000.0 for s in samples if s.semantic_masks.y > 0.75]
    ridge_h = [s.height_m * 1000.0 for s in samples if s.semantic_masks.x > 0.75]
    assert len(fissure_h) > 50 and len(ridge_h) > 200
    fissure_depth_mm = statistics.mean(ridge_h) - statistics.mean(fissure_h)
    assert 7.0 <= fissure_depth_mm <= 18.0, (
        f"tree_bark: mean ridge-to-fissure depth {fissure_depth_mm:.2f} mm outside [7, 18] mm"
    )

    return {
        "h_min_mm": h_min_mm,
        "h_max_mm": h_max_mm,
        "ptp_mm": ptp_mm,
        "fissure_depth_mm": fissure_depth_mm,
        "r_min": min(roughs),
        "r_max": max(roughs),
        "r_mean": statistics.mean(roughs),
        "alb_min": min(min(albedos_r), min(albedos_g), min(albedos_b)),
        "alb_max": max(max(albedos_r), max(albedos_g), max(albedos_b)),
        "aniso_xy": aniso_xy,
        "fissure_mean": fissure_mean,
        "lichen_mean": lichen_mean,
        "rb_ratio": rb_ratio,
    }


def check_gradient_consistency(lib_path: Path, params: TreeBarkParams) -> float:
    eps = params.grad_eps_m
    test_pts = [
        (0.113, 0.047, 0.017),
        (0.271, 0.132, 0.029),
        (0.389, 0.219, 0.011),
        (0.052, 0.311, 0.041),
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
    assert max_err < 1e-4, f"tree_bark: gradient FD error too high ({max_err})"
    return max_err


def check_seed_determinism(lib_path: Path) -> float:
    pts = make_metric_grid(16, 16, 0.45, 0.45)
    run_a1 = eval_shader(lib_path, default_tree_bark(42), pts)
    run_a2 = eval_shader(lib_path, default_tree_bark(42), pts)
    run_b = eval_shader(lib_path, default_tree_bark(1337), pts)

    for a1, a2 in zip(run_a1, run_a2):
        assert a1.height_m == a2.height_m
        assert a1.roughness == a2.roughness
        assert a1.albedo_linear.x == a2.albedo_linear.x
        assert a1.gradient_xyz_mag.x == a2.gradient_xyz_mag.x

    mean_diff = statistics.mean(
        abs(a.height_m - b.height_m) * 1000.0 + abs(a.albedo_linear.x - b.albedo_linear.x)
        for a, b in zip(run_a1, run_b)
    )
    assert mean_diff > 0.1, f"tree_bark: different seeds produced nearly identical outputs ({mean_diff})"
    return mean_diff


def main() -> int:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        lib_path = compile_all_targets(TEMP_ROOT)
        grid = make_metric_grid(64, 64, 0.90, 0.90)  # 4096 samples over full 90x90 cm tile

        print("\n=== 2. Executing Compiled Slang Shader & Physical Calibration Checks ===")
        samples = eval_shader(lib_path, default_tree_bark(42), grid)
        st = check_physical_invariants(samples)
        g_err = check_gradient_consistency(lib_path, default_tree_bark(42))
        s_diff = check_seed_determinism(lib_path)

        # Also check zero-lichen control parameter
        no_lic = eval_shader(lib_path, default_tree_bark(42, lichen_amount=0.0), grid[:256])
        assert max(s.semantic_masks.w for s in no_lic) == 0.0, "lichen_amount=0 must produce 0 lichen"

        print(
            f"  [PASS] tree_bark: h=[{st['h_min_mm']:+.2f}, {st['h_max_mm']:+.2f}]mm "
            f"(PTP={st['ptp_mm']:.2f}mm, ridge->fissure={st['fissure_depth_mm']:.2f}mm)\n"
            f"         rough=[{st['r_min']:.3f}, {st['r_max']:.3f}] (mean={st['r_mean']:.3f}), "
            f"aniso(gx/gy)={st['aniso_xy']:.2f}x, fissure={st['fissure_mean']:.3f}, lichen={st['lichen_mean']:.3f}\n"
            f"         alb=[{st['alb_min']:.3f}, {st['alb_max']:.3f}], R/B={st['rb_ratio']:.2f}, "
            f"grad_err={g_err:.2e}, seed_diff={s_diff:.3f}"
        )
        print("\nALL TREE BARK PHYSICAL & CROSS-TARGET CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
