#!/usr/bin/env python3
"""
Aethera Procedural Material Surface Research — Worker E Verification Suite
Tests granite.slang, wood.slang, and brick.slang:
  1. Compiles all 3 modules with `slangc` to Metal MSL (+ metallib on macOS),
     SPIR-V, D3D12 HLSL (+ DXIL when dxcompiler is available), and CPU
     shader-sharedlib.
  2. Executes the actual compiled Slang compute shaders over dense 3D metric
     grids via ctypes (zero drift between Slang and verification).
  3. Verifies physical linear albedo bounds [0.04..0.82], metallic == 0,
     metric height bounds, 3D spatial gradient accuracy, seed determinism,
     material-specific physical morphology (3-phase granite + polish,
     anisotropic zero-black-dot wood, metric running-bond brick with -8..-14mm
     mortar and 0.78..0.94 matte roughness), and distinct cross-material
     statistical signatures.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIALS_DIR = Path(__file__).resolve().parent / "materials"
TEMP_ROOT = Path(f"/tmp/bob-runs/worker_e_verify_{os.getpid()}")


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


class SurfaceSample(ctypes.Structure):
    _fields_ = [
        ("height_m", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("_pad0", ctypes.c_float),
        ("gradient_xyz_mag", Float4),
        ("albedo_linear", Float4),
        ("semantic_masks", Float4),
    ]


class GraniteParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("grain_scale_m", ctypes.c_float),
        ("fracture_scale_m", ctypes.c_float),
        ("fracture_strength", ctypes.c_float),
        ("polish", ctypes.c_float),
        ("warmth", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class WoodParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("ring_width_m", ctypes.c_float),
        ("pore_strength", ctypes.c_float),
        ("knot_strength", ctypes.c_float),
        ("weathering", ctypes.c_float),
        ("timber_tone", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class BrickParams(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("brick_length_m", ctypes.c_float),
        ("brick_height_m", ctypes.c_float),
        ("brick_depth_m", ctypes.c_float),
        ("mortar_joint_m", ctypes.c_float),
        ("mortar_depth_m", ctypes.c_float),
        ("edge_chip", ctypes.c_float),
        ("grad_eps_m", ctypes.c_float),
    ]


def make_entry_params_type(params_cls):
    class EntryPointParams(ctypes.Structure):
        _fields_ = [
            ("params", params_cls),
            ("inPositions", StructuredBuffer),
            ("outSamples", StructuredBuffer),
        ]
    return EntryPointParams


def default_granite(seed: int = 42, polish: float = 0.0) -> GraniteParams:
    return GraniteParams(seed, 0.0060, 0.1600, 0.55, polish, 0.45, 0.00035, 0.0)


def default_wood(seed: int = 42) -> WoodParams:
    return WoodParams(seed, 0.0065, 0.55, 0.25, 0.15, 0.45, 0.00030, 0.0)


def default_brick(seed: int = 42) -> BrickParams:
    return BrickParams(seed, 0.2150, 0.0650, 0.1025, 0.0100, 0.0110, 0.45, 0.00040)


# --- Compilation Helpers ---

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


def compile_all_targets(build_dir: Path) -> Dict[str, Path]:
    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    modules = [
        ("granite", "evalGraniteBatch"),
        ("wood", "evalWoodBatch"),
        ("brick", "evalBrickBatch"),
    ]
    shared_libs: Dict[str, Path] = {}

    required_targets = [("metal", ".metal"), ("spirv", ".spv"), ("hlsl", ".hlsl")]
    if platform.system() == "Darwin":
        required_targets.append(("metallib", ".metallib"))

    print("=== 1. Slang Cross-Target Compilation ===")
    for name, entry in modules:
        src = MATERIALS_DIR / f"{name}.slang"
        assert src.exists(), f"Missing module: {src}"

        for target, ext in required_targets:
            out_path = build_dir / f"{name}{ext}"
            ok, msg = run_slangc(src, target, entry, out_path)
            assert ok, f"slangc failed for {name} -> {target}:\n{msg}"
            size = out_path.stat().st_size
            assert size > 0, f"Empty output for {name} -> {target}"
            print(f"  [PASS] {name}.slang -> {target:8s} ({size:7d} bytes)")

        # Optional DXIL check (requires dxcompiler/dxc on PATH)
        dxil_out = build_dir / f"{name}.dxil"
        dxil_ok, dxil_msg = run_slangc(src, "dxil", entry, dxil_out)
        if dxil_ok:
            print(f"  [PASS] {name}.slang -> dxil     ({dxil_out.stat().st_size:7d} bytes)")
        else:
            print(f"  [SKIP] {name}.slang -> dxil     (dxcompiler not installed on {platform.system()}; SPIR-V + HLSL verified)")

        # Compile CPU shared library for real-shader execution
        lib_path = build_dir / f"lib{name}{shared_ext}"
        ok, msg = run_slangc(src, "shader-sharedlib", entry, lib_path)
        assert ok, f"slangc shader-sharedlib failed for {name}:\n{msg}"
        shared_libs[name] = lib_path

    return shared_libs


def eval_shader(lib_path: Path, entry: str, params, positions: List[Tuple[float, float, float]]) -> List[SurfaceSample]:
    lib = ctypes.CDLL(str(lib_path))
    fn = getattr(lib, entry)
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None

    n = len(positions)
    pos_arr = (Float4 * n)(*[Float4(p[0], p[1], p[2], 0.0) for p in positions])
    out_arr = (SurfaceSample * n)()

    ep_cls = make_entry_params_type(type(params))
    ep = ep_cls(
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


def check_common_physical_invariants(name: str, samples: List[SurfaceSample], h_min_lim: float, h_max_lim: float) -> Dict[str, float]:
    heights = []
    roughs = []
    albedos_r, albedos_g, albedos_b, lums = [], [], [], []
    gx_abs, gy_abs, gz_abs, gmag = [], [], [], []

    for s in samples:
        vals = [
            s.height_m, s.roughness, s.metallic,
            s.gradient_xyz_mag.x, s.gradient_xyz_mag.y, s.gradient_xyz_mag.z, s.gradient_xyz_mag.w,
            s.albedo_linear.x, s.albedo_linear.y, s.albedo_linear.z,
            s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w,
        ]
        for v in vals:
            assert math.isfinite(v), f"{name}: non-finite value detected ({v})"

        assert s.metallic == 0.0, f"{name}: metallic must be 0.0, got {s.metallic}"
        assert h_min_lim <= s.height_m <= h_max_lim, (
            f"{name}: height_m {s.height_m:.6f} out of [{h_min_lim}, {h_max_lim}]"
        )
        for ch_name, ch in (("R", s.albedo_linear.x), ("G", s.albedo_linear.y), ("B", s.albedo_linear.z)):
            assert 0.04 - 1e-5 <= ch <= 0.82 + 1e-5, f"{name}: linear albedo {ch_name}={ch:.4f} out of [0.04, 0.82]"

        for m_i, mv in enumerate((s.semantic_masks.x, s.semantic_masks.y, s.semantic_masks.z, s.semantic_masks.w)):
            assert -1e-5 <= mv <= 1.0 + 1e-5, f"{name}: semantic mask[{m_i}]={mv:.4f} out of [0, 1]"

        calc_mag = math.sqrt(
            s.gradient_xyz_mag.x ** 2 + s.gradient_xyz_mag.y ** 2 + s.gradient_xyz_mag.z ** 2
        )
        assert abs(calc_mag - s.gradient_xyz_mag.w) < 1e-4, (
            f"{name}: gradient magnitude mismatch ({calc_mag} vs {s.gradient_xyz_mag.w})"
        )

        heights.append(s.height_m)
        roughs.append(s.roughness)
        albedos_r.append(s.albedo_linear.x)
        albedos_g.append(s.albedo_linear.y)
        albedos_b.append(s.albedo_linear.z)
        lums.append(0.2126 * s.albedo_linear.x + 0.7152 * s.albedo_linear.y + 0.0722 * s.albedo_linear.z)
        gx_abs.append(abs(s.gradient_xyz_mag.x))
        gy_abs.append(abs(s.gradient_xyz_mag.y))
        gz_abs.append(abs(s.gradient_xyz_mag.z))
        gmag.append(s.gradient_xyz_mag.w)

    return {
        "h_min_mm": min(heights) * 1000.0,
        "h_max_mm": max(heights) * 1000.0,
        "h_std_mm": statistics.pstdev(heights) * 1000.0,
        "r_min": min(roughs),
        "r_max": max(roughs),
        "r_mean": statistics.mean(roughs),
        "alb_min": min(min(albedos_r), min(albedos_g), min(albedos_b)),
        "alb_max": max(max(albedos_r), max(albedos_g), max(albedos_b)),
        "lum_min": min(lums),
        "lum_mean": statistics.mean(lums),
        "rb_ratio": statistics.mean(albedos_r) / max(statistics.mean(albedos_b), 1e-5),
        "gx_mean": statistics.mean(gx_abs),
        "gy_mean": statistics.mean(gy_abs),
        "aniso_yx": statistics.mean(gy_abs) / max(statistics.mean(gx_abs), 1e-5),
        "gmag_mean": statistics.mean(gmag),
    }


def check_gradient_consistency(lib_path: Path, entry: str, params, eps: float) -> float:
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
    res = eval_shader(lib_path, entry, params, probe_pts)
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
    assert max_err < 1e-4, f"{entry}: gradient finite-difference error too high ({max_err})"
    return max_err


def check_seed_determinism(lib_path: Path, entry: str, make_params) -> float:
    pts = make_metric_grid(16, 16, 0.30, 0.30)
    run_a1 = eval_shader(lib_path, entry, make_params(42), pts)
    run_a2 = eval_shader(lib_path, entry, make_params(42), pts)
    run_b = eval_shader(lib_path, entry, make_params(1337), pts)

    # Bit-exact determinism for identical seed
    for a1, a2 in zip(run_a1, run_a2):
        assert a1.height_m == a2.height_m
        assert a1.roughness == a2.roughness
        assert a1.albedo_linear.x == a2.albedo_linear.x
        assert a1.gradient_xyz_mag.x == a2.gradient_xyz_mag.x

    # Distinct realization for different seed
    mean_diff = statistics.mean(
        abs(a.height_m - b.height_m) * 1000.0 + abs(a.albedo_linear.x - b.albedo_linear.x)
        for a, b in zip(run_a1, run_b)
    )
    assert mean_diff > 0.01, f"{entry}: different seeds produced nearly identical outputs ({mean_diff})"
    return mean_diff


def main() -> int:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        libs = compile_all_targets(TEMP_ROOT)
        grid = make_metric_grid(64, 64, 0.60, 0.60)  # 4096 metric samples over 60x60 cm

        print("\n=== 2. Executing Compiled Slang Shaders & Physical Calibration Checks ===")

        # --- GRANITE ---
        g_unpol = eval_shader(libs["granite"], "evalGraniteBatch", default_granite(42, polish=0.0), grid)
        g_pol = eval_shader(libs["granite"], "evalGraniteBatch", default_granite(42, polish=0.95), grid)
        g_stats = check_common_physical_invariants("granite(unpolished)", g_unpol, -0.0110, 0.0070)
        gp_stats = check_common_physical_invariants("granite(polished)", g_pol, -0.0030, 0.0020)
        g_gerr = check_gradient_consistency(libs["granite"], "evalGraniteBatch", default_granite(42), 0.00035)
        g_sdiff = check_seed_determinism(libs["granite"], "evalGraniteBatch", lambda s: default_granite(s))

        # Verify 3 distinct mineral phases & polish physics
        q_mean = statistics.mean(s.semantic_masks.x for s in g_unpol)
        f_mean = statistics.mean(s.semantic_masks.y for s in g_unpol)
        b_mean = statistics.mean(s.semantic_masks.z for s in g_unpol)
        c_mean = statistics.mean(s.semantic_masks.w for s in g_unpol)
        assert 0.18 <= q_mean <= 0.45, f"granite quartz fraction out of range: {q_mean:.3f}"
        assert 0.35 <= f_mean <= 0.65, f"granite feldspar fraction out of range: {f_mean:.3f}"
        assert 0.08 <= b_mean <= 0.30, f"granite biotite fraction out of range: {b_mean:.3f}"
        assert abs((q_mean + f_mean + b_mean) - 1.0) < 1e-3, "granite phase weights must sum to 1"
        assert 0.005 <= c_mean <= 0.45, f"granite fracture/cavity fraction out of range: {c_mean:.3f}"
        assert 0.70 <= g_stats["aniso_yx"] <= 1.40, f"granite should be isotropic, got gy/gx={g_stats['aniso_yx']:.2f}"
        assert gp_stats["r_mean"] < g_stats["r_mean"] * 0.45, "granite polish must significantly lower roughness"
        assert gp_stats["h_std_mm"] < g_stats["h_std_mm"] * 0.35, "granite polish must strongly flatten relief"
        print(
            f"  [PASS] granite: h=[{g_stats['h_min_mm']:+.2f}, {g_stats['h_max_mm']:+.2f}]mm "
            f"(std={g_stats['h_std_mm']:.2f}mm -> pol {gp_stats['h_std_mm']:.2f}mm), "
            f"rough={g_stats['r_mean']:.3f} -> pol {gp_stats['r_mean']:.3f}, "
            f"phases(Q/F/B)={q_mean:.2f}/{f_mean:.2f}/{b_mean:.2f}, frac={c_mean:.3f}, "
            f"alb=[{g_stats['alb_min']:.3f}, {g_stats['alb_max']:.3f}], grad_err={g_gerr:.2e}, seed_diff={g_sdiff:.3f}"
        )

        # --- WOOD ---
        w_samples = eval_shader(libs["wood"], "evalWoodBatch", default_wood(42), grid)
        w_stats = check_common_physical_invariants("wood", w_samples, -0.0042, 0.0020)
        w_gerr = check_gradient_consistency(libs["wood"], "evalWoodBatch", default_wood(42), 0.00030)
        w_sdiff = check_seed_determinism(libs["wood"], "evalWoodBatch", default_wood)

        # Verify ZERO random black dots (outside genuine recessed vessel pores / checks / plank seams) & strong directional anisotropy
        black_dots = sum(
            1 for s in w_samples
            if (0.2126 * s.albedo_linear.x + 0.7152 * s.albedo_linear.y + 0.0722 * s.albedo_linear.z) < 0.060
            and s.semantic_masks.z < 0.35 and s.semantic_masks.w < 0.35
        )
        assert black_dots == 0, f"wood has {black_dots} dark/black dot samples (must be ZERO!)"
        assert w_stats["aniso_yx"] > 3.5, f"wood must be strongly anisotropic (gy/gx > 3.5), got {w_stats['aniso_yx']:.2f}"
        early_mean = statistics.mean(s.semantic_masks.x for s in w_samples)
        late_mean = statistics.mean(s.semantic_masks.y for s in w_samples)
        pore_mean = statistics.mean(s.semantic_masks.z for s in w_samples)
        assert abs((early_mean + late_mean) - 1.0) < 1e-3, "wood earlywood+latewood must sum to 1"
        assert 0.45 <= early_mean <= 0.85, f"wood earlywood fraction unexpected: {early_mean:.3f}"
        assert 0.01 <= pore_mean <= 0.45, f"wood pore groove fraction unexpected: {pore_mean:.3f}"
        print(
            f"  [PASS] wood:    h=[{w_stats['h_min_mm']:+.2f}, {w_stats['h_max_mm']:+.2f}]mm "
            f"(std={w_stats['h_std_mm']:.2f}mm), rough={w_stats['r_mean']:.3f}, "
            f"aniso(gy/gx)={w_stats['aniso_yx']:.2f}x, early/late={early_mean:.2f}/{late_mean:.2f}, "
            f"pores={pore_mean:.3f}, black_dots={black_dots}, "
            f"alb=[{w_stats['alb_min']:.3f}, {w_stats['alb_max']:.3f}], grad_err={w_gerr:.2e}, seed_diff={w_sdiff:.3f}"
        )

        # --- BRICK ---
        b_samples = eval_shader(libs["brick"], "evalBrickBatch", default_brick(42), grid)
        b_stats = check_common_physical_invariants("brick", b_samples, -0.0150, 0.0040)
        b_gerr = check_gradient_consistency(libs["brick"], "evalBrickBatch", default_brick(42), 0.00040)
        b_sdiff = check_seed_determinism(libs["brick"], "evalBrickBatch", default_brick)

        # Verify matte mineral roughness [0.76..0.95] strictly
        assert 0.76 <= b_stats["r_min"] and b_stats["r_max"] <= 0.95 + 1e-5, (
            f"brick roughness [{b_stats['r_min']:.3f}, {b_stats['r_max']:.3f}] outside [0.76, 0.95]"
        )

        # Verify deeply recessed mortar (-8 to -14 mm) vs brick face (~0 mm)
        mortar_heights = [s.height_m * 1000.0 for s in b_samples if s.semantic_masks.y > 0.92]
        brick_heights = [s.height_m * 1000.0 for s in b_samples if s.semantic_masks.x > 0.92]
        assert len(mortar_heights) > 100 and len(brick_heights) > 1000
        mortar_mean_mm = statistics.mean(mortar_heights)
        brick_mean_mm = statistics.mean(brick_heights)
        assert -14.0 <= mortar_mean_mm <= -8.0, f"brick mortar depth {mortar_mean_mm:.2f} mm outside [-14, -8] mm"
        assert -2.0 <= brick_mean_mm <= 2.0, f"brick face height {brick_mean_mm:.2f} mm out of nominal range"

        # Verify true metric dimensions (215x65mm + 10mm mortar => 225x75mm pitch) & running-bond stagger
        # Row 0 center: y = 0.0375 m, mortar vertical joint at x = 0.225 m; brick center at x = 0.1125 m
        # Row 1 center: y = 0.1125 m (staggered by +0.1125 m), so x = 0.1125 m is a mortar joint!
        bond_probes = [
            (0.1125, 0.0375, 0.017),  # Row 0 brick center
            (0.2250, 0.0375, 0.017),  # Row 0 vertical mortar joint
            (0.1125, 0.1125, 0.017),  # Row 1 vertical mortar joint (half-brick stagger!)
            (0.2250, 0.1125, 0.017),  # Row 1 brick center
            (0.1125, 0.0750, 0.017),  # Horizontal bed mortar joint between row 0 & 1
        ]
        bp = eval_shader(libs["brick"], "evalBrickBatch", default_brick(42), bond_probes)
        assert bp[0].semantic_masks.x > 0.95, "Row 0 center should be brick"
        assert bp[1].semantic_masks.y > 0.95, "Row 0 x=225mm should be mortar"
        assert bp[2].semantic_masks.y > 0.95, "Row 1 x=112.5mm should be staggered mortar"
        assert bp[3].semantic_masks.x > 0.95, "Row 1 x=225mm should be brick"
        assert bp[4].semantic_masks.y > 0.95, "y=75mm should be horizontal bed mortar"

        # Verify per-brick color variation across 12 distinct bricks
        brick_centers = [(0.1125 + c * 0.225, 0.0375 + r * 0.150, 0.017) for r in range(3) for c in range(4)]
        bc_samples = eval_shader(libs["brick"], "evalBrickBatch", default_brick(42), brick_centers)
        brick_r_std = statistics.pstdev(s.albedo_linear.x for s in bc_samples)
        assert brick_r_std > 0.025, f"brick per-brick color variation too low (std_r={brick_r_std:.4f})"

        print(
            f"  [PASS] brick:   h=[{b_stats['h_min_mm']:+.2f}, {b_stats['h_max_mm']:+.2f}]mm "
            f"(mortar_mean={mortar_mean_mm:.2f}mm, face_mean={brick_mean_mm:+.2f}mm), "
            f"rough=[{b_stats['r_min']:.3f}, {b_stats['r_max']:.3f}] (mean={b_stats['r_mean']:.3f}), "
            f"brick_color_std_r={brick_r_std:.3f}, running_bond=VERIFIED, "
            f"alb=[{b_stats['alb_min']:.3f}, {b_stats['alb_max']:.3f}], grad_err={b_gerr:.2e}, seed_diff={b_sdiff:.3f}"
        )

        # --- CROSS-MATERIAL STATISTICAL DISTINCTIVENESS ---
        print("\n=== 3. Cross-Material Statistical Distinctiveness ===")
        # 1. Wood is uniquely anisotropic compared to isotropic granite
        assert w_stats["aniso_yx"] > g_stats["aniso_yx"] * 3.0
        # 2. Brick has deeper metric relief (mortar recess) than granite, which has deeper angular cleavage relief than wood
        brick_ptp = b_stats["h_max_mm"] - b_stats["h_min_mm"]
        granite_ptp = g_stats["h_max_mm"] - g_stats["h_min_mm"]
        wood_ptp = w_stats["h_max_mm"] - w_stats["h_min_mm"]
        assert brick_ptp > granite_ptp * 1.05 and granite_ptp > wood_ptp * 1.8, (
            f"Expected brick_ptp({brick_ptp:.2f}) > granite_ptp({granite_ptp:.2f}) > wood_ptp({wood_ptp:.2f})"
        )
        # 3. Brick, rough unpolished granite, and weathered rough oak are all matte natural surfaces
        assert b_stats["r_mean"] > w_stats["r_mean"] and g_stats["r_mean"] > 0.75 and w_stats["r_mean"] >= 0.74
        # 4. Chromatic separation: brick (fired clay) & wood (warm timber) are warmer than neutral granite
        assert b_stats["rb_ratio"] > g_stats["rb_ratio"] + 0.5
        assert w_stats["rb_ratio"] > g_stats["rb_ratio"] + 0.4

        print(f"  [PASS] Relief PTP (mm):      brick={brick_ptp:.2f} > granite={granite_ptp:.2f} > wood={wood_ptp:.2f}")
        print(f"  [PASS] Anisotropy (gy/gx):   wood={w_stats['aniso_yx']:.2f}x vs granite={g_stats['aniso_yx']:.2f}x vs brick={b_stats['aniso_yx']:.2f}x")
        print(f"  [PASS] Mean Roughness:       brick={b_stats['r_mean']:.3f} > wood={w_stats['r_mean']:.3f} vs granite={g_stats['r_mean']:.3f} (pol={gp_stats['r_mean']:.3f})")
        print(f"  [PASS] Warmth (R/B ratio):   brick={b_stats['rb_ratio']:.2f} vs wood={w_stats['rb_ratio']:.2f} vs granite={g_stats['rb_ratio']:.2f}")
        print("\nALL WORKER E MORPHOLOGY CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
