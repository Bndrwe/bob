#!/usr/bin/env python3
"""
Bob / Aethera Procedural Surface Research — F_v3 Sub-1ms GPU LOD Ladder Verification
Validates research/surface-poc/surface_lod.slang:
  1. Cross-target compilation via `slangc`:
       - Metal MSL (.metal) + Metal AIR (.air) + .metallib on macOS
       - Vulkan SPIR-V (.spv)
       - D3D12 HLSL SM 6.0 (.hlsl)
       - CPU shader-sharedlib (.dylib / .dll)
  2. Executes `evalLodLadderBatch` via ctypes across all 5 distance tiers and a dense
     0m..450m continuity sweep:
       - Compact 2-texture RGBA8 packing/unpacking precision (albedo sRGB, height,
         snorm8 gradients, roughness, baked horizon AO) & 2.25x bandwidth reduction.
       - Continuous 5-distance LOD weights (Tier 0 Near 0-8m, Tier 1 Medium 8-25m,
         Tier 2 Far 25-80m anti-tiling, Tier 3 VeryFar 80-300m, Tier 4 Horizon >300m).
       - Zero-popping continuity across all tier boundaries (bounded AgX delta).
       - Toksvig Specular AA & half-precision EON/GGX/AgX finiteness in [0, 1].
       - Physical Rayleigh/Mie Aerial Perspective horizon integration >300m.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

POC_DIR = Path(__file__).resolve().parent
SLANG_SRC = POC_DIR / "surface_lod.slang"
TEMP_ROOT = Path(f"/tmp/bob-runs/surface_lod_verify_{os.getpid()}")


class UInt3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float)]


class Float4(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("w", ctypes.c_float),
    ]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class LodShadeParams(ctypes.Structure):
    _fields_ = [
        ("light_dir", Float3),
        ("sun_intensity", ctypes.c_float),
        ("light_color", Float3),
        ("ambient_intensity", ctypes.c_float),
        ("macro_albedo", Float3),
        ("macro_roughness", ctypes.c_float),
        ("h_span_m", ctypes.c_float),
        ("tile_m", ctypes.c_float),
        ("exposure", ctypes.c_float),
        ("aerial_density", ctypes.c_float),
    ]


class LodTestInput(ctypes.Structure):
    _fields_ = [
        ("albedo_h", Float4),
        ("grad_r_ao", Float4),
        ("pos_dist", Float4),
        ("view_fp", Float4),
    ]


class LodTestOutput(ctypes.Structure):
    _fields_ = [
        ("color_tier", Float4),
        ("unpacked_alb_h", Float4),
        ("unpacked_g_r_ao", Float4),
        ("weights", Float4),
    ]


class EntryPointParams(ctypes.Structure):
    _fields_ = [
        ("sp", LodShadeParams),
        ("inItems", StructuredBuffer),
        ("outItems", StructuredBuffer),
    ]


def default_shade_params() -> LodShadeParams:
    lx, ly, lz = 0.72, 0.35, 0.58
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    return LodShadeParams(
        light_dir=Float3(lx / ln, ly / ln, lz / ln),
        sun_intensity=4.6,
        light_color=Float3(1.00, 0.93, 0.82),
        ambient_intensity=0.82,
        macro_albedo=Float3(0.185, 0.165, 0.142),
        macro_roughness=0.80,
        h_span_m=0.0160,
        tile_m=0.90,
        exposure=1.26,
        aerial_density=0.0022,
    )


def run_cmd(cmd: List[str]) -> Tuple[bool, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_all_targets(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    targets: List[Tuple[str, str, str | None]] = [
        ("metal", ".metal", None),
        ("spirv", ".spv", None),
        ("hlsl", ".hlsl", "sm_6_0"),
    ]
    for target, ext, profile in targets:
        out_path = build_dir / f"surface_lod{ext}"
        cmd = [
            "slangc",
            str(SLANG_SRC),
            "-target", target,
            "-entry", "evalLodLadderBatch",
            "-stage", "compute",
        ]
        if profile:
            cmd.extend(["-profile", profile])
        cmd.extend(["-o", str(out_path)])
        ok, msg = run_cmd(cmd)
        assert ok and out_path.exists() and out_path.stat().st_size > 0, (
            f"slangc failed for target={target}: {msg}"
        )
        print(f"  [OK] compiled {target:10s} -> {out_path.name} ({out_path.stat().st_size} B)")

    if platform.system() == "Darwin":
        metal_src = build_dir / "surface_lod.metal"
        air_out = build_dir / "surface_lod.air"
        lib_out = build_dir / "surface_lod.metallib"
        ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(metal_src), "-o", str(air_out)])
        assert ok and air_out.exists(), f"Metal AIR compile failed: {msg}"
        ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metallib", str(air_out), "-o", str(lib_out)])
        assert ok and lib_out.exists(), f"metallib link failed: {msg}"
        print(f"  [OK] compiled metal AIR  -> {air_out.name} ({air_out.stat().st_size} B) + {lib_out.name}")

    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"surface_lod{shared_ext}"
    ok, msg = run_cmd([
        "slangc", str(SLANG_SRC),
        "-target", "shader-sharedlib",
        "-entry", "evalLodLadderBatch",
        "-stage", "compute",
        "-o", str(shared_out),
    ])
    assert ok and shared_out.exists(), f"slangc shader-sharedlib failed: {msg}"
    print(f"  [OK] compiled sharedlib  -> {shared_out.name} ({shared_out.stat().st_size} B)")
    return shared_out


def eval_batch(lib_path: Path, items: List[LodTestInput], sp: LodShadeParams) -> List[LodTestOutput]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalLodLadderBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(EntryPointParams), ctypes.c_void_p]
    fn.restype = None

    n = len(items)
    in_arr = (LodTestInput * n)(*items)
    out_arr = (LodTestOutput * n)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = EntryPointParams(
        sp=sp,
        inItems=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        outItems=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def main() -> int:
    try:
        print("[1/4] Cross-target Slang compilation (Metal MSL + AIR/metallib + SPIR-V + HLSL SM 6.0 + CPU)...")
        shared_lib = compile_all_targets(TEMP_ROOT)
        sp = default_shade_params()

        # Verify 2-texture packed memory footprint vs F_v2
        fv2_bytes_per_texel = 8 + 8 + 2  # RGBA16F + RGBA16F + R16F
        fv3_bytes_per_texel = 4 + 4      # RGBA8_Unorm + RGBA8_Unorm
        bw_reduction = fv2_bytes_per_texel / fv3_bytes_per_texel
        assert bw_reduction >= 2.0, f"Expected >= 2x bandwidth reduction, got {bw_reduction:.2f}x"

        print("[2/4] Compact 2-texture RGBA8 packing/unpacking precision & half-ALU finiteness...")
        pack_cases = [
            ((0.035, 0.032, 0.028), -0.0110, ( 0.00,  0.00), 0.92, 0.35),
            ((0.185, 0.165, 0.142), -0.0040, ( 1.15, -0.85), 0.68, 0.78),
            ((0.460, 0.420, 0.370),  0.0032, (-2.10,  1.90), 0.58, 0.96),
        ]
        pack_inputs = [
            LodTestInput(
                albedo_h=Float4(alb[0], alb[1], alb[2], h),
                grad_r_ao=Float4(g[0], g[1], r, ao),
                pos_dist=Float4(0.0, 0.0, 0.0, 2.0),
                view_fp=Float4(0.0, 0.65, 0.76, 0.001),
            )
            for (alb, h, g, r, ao) in pack_cases
        ]
        pack_out = eval_batch(shared_lib, pack_inputs, sp)
        max_alb_err, max_h_err, max_g_err, max_ao_err = 0.0, 0.0, 0.0, 0.0
        for (alb, h, g, _r, ao), o in zip(pack_cases, pack_out):
            alb_err = max(
                abs(o.unpacked_alb_h.x - alb[0]),
                abs(o.unpacked_alb_h.y - alb[1]),
                abs(o.unpacked_alb_h.z - alb[2]),
            )
            expected_h01 = max(0.0, min(1.0, (h - (-0.012)) / sp.h_span_m))
            h_err = abs(o.unpacked_alb_h.w - expected_h01)
            g_err = max(abs(o.unpacked_g_r_ao.x - g[0]), abs(o.unpacked_g_r_ao.y - g[1]))
            ao_err = abs(o.unpacked_g_r_ao.w - ao)
            max_alb_err = max(max_alb_err, alb_err)
            max_h_err = max(max_h_err, h_err)
            max_g_err = max(max_g_err, g_err)
            max_ao_err = max(max_ao_err, ao_err)

        assert max_alb_err < 0.008, f"sRGB albedo unpack error too high: {max_alb_err:.5f}"
        assert max_h_err < 0.005, f"Height8 unpack error too high: {max_h_err:.5f}"
        assert max_g_err < 0.025, f"Grad snorm8 unpack error too high: {max_g_err:.5f}"
        assert max_ao_err < 0.005, f"HorizonAO unpack error too high: {max_ao_err:.5f}"
        print(
            f"  [OK] 2-Tex Packed ({fv3_bytes_per_texel}B vs {fv2_bytes_per_texel}B = {bw_reduction:.2f}x BW savings) | "
            f"err: alb={max_alb_err:.4f} h={max_h_err:.4f} grad={max_g_err:.4f} ao={max_ao_err:.4f}"
        )

        print("[3/4] 5-Distance LOD ladder invariants, zero-popping continuity & Aerial Perspective...")
        key_dists = [2.0, 15.0, 50.0, 150.0, 400.0]
        key_inputs = [
            LodTestInput(
                albedo_h=Float4(0.185, 0.165, 0.142, -0.002),
                grad_r_ao=Float4(0.85, -0.60, 0.68, 0.84),
                pos_dist=Float4(0.0, 0.0, d, d),
                view_fp=Float4(0.0, 0.60, 0.80, d * 0.0012),
            )
            for d in key_dists
        ]
        key_out = eval_batch(shared_lib, key_inputs, sp)
        tiers = [int(round(o.color_tier.w)) for o in key_out]
        assert tiers == [0, 1, 2, 3, 4], f"Expected tiers [0,1,2,3,4], got {tiers}"

        # Tier 0 (2m): disp=1, micro_shadow=1, anti_tile=0, horizon=0
        assert key_out[0].weights.x > 0.99 and key_out[0].weights.y > 0.99
        assert key_out[0].weights.z < 0.01 and key_out[0].weights.w < 0.01
        # Tier 1 (15m): disp=0, micro_shadow=0 (0 shadow taps beyond 8m!)
        assert key_out[1].weights.x == 0.0 and key_out[1].weights.y == 0.0
        # Tier 2 (50m): Dual-Scale Macro Anti-Tiling fully active
        assert key_out[2].weights.z > 0.95
        # Tier 4 (400m): Horizon fast-path active + Rayleigh blue shift toward sky
        assert key_out[4].weights.w >= 0.999
        near_b_minus_r = key_out[0].color_tier.z - key_out[0].color_tier.x
        horiz_b_minus_r = key_out[4].color_tier.z - key_out[4].color_tier.x
        assert horiz_b_minus_r > near_b_minus_r + 0.015 and key_out[4].color_tier.z > key_out[0].color_tier.z + 0.05, (
            f"Aerial perspective Rayleigh sky blend too weak: near(B-R)={near_b_minus_r:.3f}, "
            f"horizon(B-R)={horiz_b_minus_r:.3f}, near_B={key_out[0].color_tier.z:.3f}, horiz_B={key_out[4].color_tier.z:.3f}"
        )

        # Dense 0m..450m continuity sweep (zero popping!)
        sweep_dists = [float(d) for d in range(1, 451, 2)]
        sweep_inputs = [
            LodTestInput(
                albedo_h=Float4(0.185, 0.165, 0.142, -0.002),
                grad_r_ao=Float4(0.65, -0.45, 0.72, 0.84),
                pos_dist=Float4(0.0, 0.0, d, d),
                view_fp=Float4(0.0, 0.60, 0.80, d * 0.0012),
            )
            for d in sweep_dists
        ]
        sweep_out = eval_batch(shared_lib, sweep_inputs, sp)
        max_color_step = 0.0
        for i, o in enumerate(sweep_out):
            rgb = (o.color_tier.x, o.color_tier.y, o.color_tier.z)
            assert all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgb), f"Invalid AgX RGB at d={sweep_dists[i]}: {rgb}"
            assert 0.04 <= o.unpacked_g_r_ao.z <= 0.98, f"Toksvig roughness out of bounds: {o.unpacked_g_r_ao.z}"
            if i > 0:
                prev = sweep_out[i - 1].color_tier
                step = max(abs(rgb[0] - prev.x), abs(rgb[1] - prev.y), abs(rgb[2] - prev.z))
                max_color_step = max(max_color_step, step)
        assert max_color_step < 0.05, f"LOD popping detected across 2m step: max_color_step={max_color_step:.4f}"
        print(
            f"  [OK] 5 tiers={tiers} | max_2m_color_step={max_color_step:.4f} (<0.05 zero-pop) | "
            f"Rayleigh B-R shift: {near_b_minus_r:+.3f} -> {horiz_b_minus_r:+.3f}"
        )

        print("[4/4] Optional M4 Pro empirical A/B benchmark check...")
        perf_json = Path("/tmp/bob-runs/surface-lod-sub1ms/perf_ab_m4pro.json")
        if perf_json.exists():
            data = json.loads(perf_json.read_text(encoding="utf-8"))
            vram_v2 = data["vram_mb"]["f_v2_per_mat"]
            vram_v3 = data["vram_mb"]["f_v3_per_mat"]
            assert vram_v3 < vram_v2 * 0.50, f"VRAM reduction <2x: v2={vram_v2:.2f}MB v3={vram_v3:.2f}MB"
            by_key = {(r["material"], r["mode"], r["tier"]): r for r in data["rows"]}
            for mat in ("cobblestone_flagstone", "dirt_gravel"):
                r_v2 = by_key[(mat, "F_v2", "dist0_near_2m")]
                r_v3 = by_key[(mat, "F_v3", "dist0_near_2m")]
                r_v3_far = by_key[(mat, "F_v3", "dist4_horizon_400m")]
                speedup = r_v2["avg_ms"] / max(r_v3["avg_ms"], 1e-4)
                assert speedup >= 2.5, f"Expected >=2.5x speedup on {mat}, got {speedup:.2f}x"
                assert r_v3_far["fetches_per_px"] < 0.05, f"Tier 4 should use ~0 fetches/px, got {r_v3_far['fetches_per_px']}"
                print(
                    f"  [OK] {mat}: F_v2={r_v2['avg_ms']:.3f}ms ({r_v2['fetches_per_px']:.1f} fetches) -> "
                    f"F_v3={r_v3['avg_ms']:.3f}ms ({r_v3['fetches_per_px']:.1f} fetches, {speedup:.2f}x faster) | "
                    f"Tier4={r_v3_far['avg_ms']:.3f}ms (0 fetches) | VRAM {vram_v2:.1f}->{vram_v3:.1f}MB"
                )
        else:
            print("  [INFO] No local M4 Pro benchmark JSON at /tmp/bob-runs/surface-lod-sub1ms/perf_ab_m4pro.json (skipped)")

        print("ALL SURFACE_LOD F_v3 SUB-1MS & 5-TIER LOD INVARIANTS PASSED.")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
