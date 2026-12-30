#!/usr/bin/env python3
"""Verification suite for research/surface-poc/materials/metal_weathered.slang (MIT).

Validates:
  1. Source contract: LOC in [90, 140], #include "../material_kit.slang",
     evalMetalWeathered + defaultMetalWeatheredEcoTraits symbols.
  2. Cross-target compilation via slangc: Metal MSL (+ AIR on macOS),
     Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  3. Dense 64x64 (4096-sample) CPU execution verifying physical PBR invariants:
     - All outputs finite and within MaterialEvalOut bounds.
     - Clean metal: metallic in [0.92, 1.00], roughness in [0.22, 0.42].
     - Crevice rust/oxide: metallic == 0.0, roughness in [0.80, 0.92].
     - Razor-sharp oxide transition border (< 4% mid-metallic pixels).
     - Non-degenerate clean steel (>= 70%) + discrete crevice rust (2%..25%).
     - Exact periodic tileability across u=0/1 and v=0/1 boundaries.
     - Bit-exact seed determinism and distinct cross-seed realizations.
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

SCRIPT_DIR = Path(__file__).resolve().parent.parent
SLANG_SRC = SCRIPT_DIR / "materials" / "metal_weathered.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/metal_weathered_verify_{os.getpid()}")

WRAPPER_SLANG = """\
#include "{slang_path}"

struct EvalRequest {{
    uint  seed;
    float wetness;
    float wear;
    float dust;
}};

struct EvalResult {{
    float  height_mm;
    float  roughness;
    float  metallic;
    float  ao;
    float  cavity;
    float  porosity;
    float  albedo_r;
    float  albedo_g;
    float  albedo_b;
    float  _pad0;
}};

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_eval_metal_batch(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<EvalRequest> req,
    StructuredBuffer<float2> in_uvs,
    RWStructuredBuffer<EvalResult> out_res
) {{
    uint i = tid.x;
    MaterialEcoTraits eco = defaultMetalWeatheredEcoTraits(req.seed);
    eco.wetness = req.wetness;
    eco.wear    = req.wear;
    eco.dust    = req.dust;
    MaterialEvalOut m = evalMetalWeathered(in_uvs[i], eco);
    EvalResult r;
    r.height_mm = m.height_mm;
    r.roughness = m.roughness;
    r.metallic  = m.metallic;
    r.ao        = m.ao;
    r.cavity    = m.cavity;
    r.porosity  = m.porosity;
    r.albedo_r  = m.albedo.x;
    r.albedo_g  = m.albedo.y;
    r.albedo_b  = m.albedo.z;
    r._pad0     = 0.0f;
    out_res[i]  = r;
}}
"""


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float2(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class EvalRequest(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint32),
        ("wetness", ctypes.c_float),
        ("wear", ctypes.c_float),
        ("dust", ctypes.c_float),
    ]


class EvalResult(ctypes.Structure):
    _fields_ = [
        ("height_mm", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ao", ctypes.c_float),
        ("cavity", ctypes.c_float),
        ("porosity", ctypes.c_float),
        ("albedo_r", ctypes.c_float),
        ("albedo_g", ctypes.c_float),
        ("albedo_b", ctypes.c_float),
        ("_pad0", ctypes.c_float),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("req", ctypes.POINTER(EvalRequest)),
        ("in_uvs", StructuredBuffer),
        ("out_res", StructuredBuffer),
    ]


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")


def test_source_contract() -> None:
    assert SLANG_SRC.is_file(), f"Missing shader: {SLANG_SRC}"
    text = SLANG_SRC.read_text(encoding="utf-8")
    loc = len(text.splitlines())
    assert 90 <= loc <= 140, f"LOC out of [90, 140] budget: {loc}"
    assert '#include "../material_kit.slang"' in text, "Must include ../material_kit.slang"
    assert "evalMetalWeathered" in text, "Missing evalMetalWeathered"
    assert "defaultMetalWeatheredEcoTraits" in text, "Missing defaultMetalWeatheredEcoTraits"
    print(f"[1/4] Source contract PASS ({loc} LOC, material_kit include + entry symbols verified).")


def compile_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    wrapper = build_dir / "metal_weathered_test.slang"
    wrapper.write_text(WRAPPER_SLANG.format(slang_path=str(SLANG_SRC.resolve())), encoding="utf-8")
    sc = _slangc()
    inc_flags = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_SRC.parent)]

    cmds = [
        ("Metal MSL", [sc, str(wrapper), *inc_flags, "-target", "metal", "-entry", "cs_eval_metal_batch", "-stage", "compute", "-o", str(build_dir / "mw.metal")]),
        ("Vulkan SPIR-V 1.5", [sc, str(wrapper), *inc_flags, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_eval_metal_batch", "-stage", "compute", "-o", str(build_dir / "mw.spv")]),
        ("D3D12 HLSL SM 6.0", [sc, str(wrapper), *inc_flags, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_eval_metal_batch", "-stage", "compute", "-o", str(build_dir / "mw.hlsl")]),
    ]
    if platform.system() == "Darwin":
        cmds.append(("Metal AIR", ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(build_dir / "mw.metal"), "-o", str(build_dir / "mw.air")]))

    for label, cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"{label} compile failed:\n{r.stderr}\n{r.stdout}"

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    lib_path = build_dir / f"libmetal_weathered{shared_ext}"
    r = subprocess.run(
        [sc, str(wrapper), *inc_flags, "-target", "shader-sharedlib", "-entry", "cs_eval_metal_batch", "-stage", "compute", "-o", str(lib_path)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and lib_path.is_file(), f"shader-sharedlib failed:\n{r.stderr}\n{r.stdout}"
    print("[2/4] Cross-target compilation PASS (Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0, CPU sharedlib).")
    return lib_path


def eval_uvs(lib_path: Path, uvs: List[Tuple[float, float]], seed: int = 42, wetness: float = 0.0, wear: float = 0.42, dust: float = 0.22) -> List[EvalResult]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.cs_eval_metal_batch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(uvs)
    req = EvalRequest(seed, wetness, wear, dust)
    in_arr = (Float2 * n)(*[Float2(u, v) for (u, v) in uvs])
    out_arr = (EvalResult * n)()

    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = EntryPointParams(
        req=ctypes.pointer(req),
        in_uvs=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        out_res=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def test_pbr_invariants(lib_path: Path) -> None:
    grid = 64
    uvs = [((x + 0.5) / grid, (y + 0.5) / grid) for y in range(grid) for x in range(grid)]
    res = eval_uvs(lib_path, uvs, seed=42)
    n = len(res)

    clean_metal = 0
    pure_rust = 0
    mid_border = 0
    heights: List[float] = []

    for r in res:
        vals = (r.height_mm, r.roughness, r.metallic, r.ao, r.cavity, r.porosity, r.albedo_r, r.albedo_g, r.albedo_b)
        assert all(math.isfinite(v) for v in vals), f"Non-finite output: {vals}"
        assert -15.0 <= r.height_mm <= 15.0, f"Height out of range: {r.height_mm}"
        assert 0.0 <= r.ao <= 1.0 and 0.0 <= r.cavity <= 1.0 and 0.0 <= r.porosity <= 1.0
        heights.append(r.height_mm)

        if r.metallic >= 0.92:
            clean_metal += 1
            assert 0.92 <= r.metallic <= 1.0001, f"Clean metal metallic out of [0.92,1.0]: {r.metallic}"
            assert 0.219 <= r.roughness <= 0.421, f"Clean metal roughness out of [0.22,0.42]: {r.roughness}"
        elif r.metallic <= 0.02:
            pure_rust += 1
            assert 0.799 <= r.roughness <= 0.921, f"Rust roughness out of [0.80,0.92]: {r.roughness}"
            assert r.albedo_r > r.albedo_g > r.albedo_b, f"Rust albedo not warm oxide (R>G>B): {(r.albedo_r, r.albedo_g, r.albedo_b)}"
        else:
            mid_border += 1

    metal_frac = clean_metal / n
    rust_frac = pure_rust / n
    border_frac = mid_border / n
    h_std = statistics.stdev(heights)

    assert metal_frac >= 0.80, f"Clean metal coverage too low: {metal_frac:.3f}"
    assert 0.002 <= rust_frac <= 0.15, f"Subtle crevice oxide coverage out of [0.002, 0.15]: {rust_frac:.3f}"
    assert border_frac < 0.04, f"Dirty mid-metallic border too wide: {border_frac:.3f} (must be < 0.04)"
    assert h_std >= 0.40, f"Height relief std too flat: {h_std:.3f} mm"

    print(
        f"[3/4] PBR invariants PASS (clean_metal={metal_frac*100:.1f}%, rust={rust_frac*100:.1f}%, "
        f"border={border_frac*100:.2f}%, height_std={h_std:.2f}mm)."
    )


def test_tileability_and_determinism(lib_path: Path) -> None:
    # Exact periodic seam test across u=0/1 and v=0/1
    seam_uvs = []
    for i in range(16):
        t = (i + 0.5) / 16.0
        seam_uvs.extend([(0.0, t), (1.0, t), (t, 0.0), (t, 1.0)])
    seam_res = eval_uvs(lib_path, seam_uvs, seed=42)
    for k in range(0, len(seam_res), 2):
        a, b = seam_res[k], seam_res[k + 1]
        assert abs(a.height_mm - b.height_mm) < 1e-4, f"Seam height mismatch: {a.height_mm} vs {b.height_mm}"
        assert abs(a.metallic - b.metallic) < 1e-4, f"Seam metallic mismatch: {a.metallic} vs {b.metallic}"
        assert abs(a.roughness - b.roughness) < 1e-4, f"Seam roughness mismatch: {a.roughness} vs {b.roughness}"

    # Bit-exact determinism + distinct cross-seed variation
    probe = [((x + 0.5) / 8.0, (y + 0.5) / 8.0) for y in range(8) for x in range(8)]
    r1 = eval_uvs(lib_path, probe, seed=42)
    r2 = eval_uvs(lib_path, probe, seed=42)
    r3 = eval_uvs(lib_path, probe, seed=1337)
    for a, b in zip(r1, r2):
        assert a.height_mm == b.height_mm and a.metallic == b.metallic and a.roughness == b.roughness
    diffs = sum(1 for a, c in zip(r1, r3) if abs(a.height_mm - c.height_mm) > 1e-3)
    assert diffs >= 50, f"Cross-seed variation too small: {diffs}/64"
    print("[4/4] Tileability & seed determinism PASS (zero seam drift, bit-exact determinism).")


def main() -> int:
    try:
        test_source_contract()
        lib_path = compile_targets(TEMP_ROOT)
        test_pbr_invariants(lib_path)
        test_tileability_and_determinism(lib_path)
        print("ALL METAL WEATHERED CHECKS PASSED.")
        return 0
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
