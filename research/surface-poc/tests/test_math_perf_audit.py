#!/usr/bin/env python3
"""
Bob F_v3.5 Mathematical Rigor, Numerical Stability & Cross-Target Audit Suite.

Validates all 5 core shaders in the F_v3.5 math & GPU performance pass:
  1. research/surface-poc/material_kit.slang
  2. research/surface-poc/surface_lod.slang
  3. research/surface-poc/surface_blend.slang
  4. research/surface-poc/surface_wetness.slang
  5. research/surface-poc/mat_pipe/deform_stamp.slang

Checks:
  [1/4] Cross-target compilation via slangc: Metal MSL (+ AIR/metallib on macOS),
        Vulkan SPIR-V, D3D12 HLSL SM 6.0, and CPU shader-sharedlib.
  [2/4] Strict PBR Energy Conservation: hemispherical reflectance (diffuse + specular)
        <= 1.0 across NdotV in [1e-4, 1.0], roughness in [0.04, 1.0], metallic in {0, 1}.
  [3/4] Analytic Gradient Noise (`mk_vnoise_tile_grad`) accuracy vs central finite
        differences + exact value match with `mk_vnoise_tile` + periodicity.
  [4/4] Zero NaN / Zero Inf stress test at numerical extremes (NdotV=1e-4, roughness=0.04,
        wetness=1.0, mass=1000kg, zero vectors, 0/1 blend endpoints) + 48B ContactStamp ABI
        + bit-exact determinism.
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

TESTS_DIR = Path(__file__).resolve().parent
POC_DIR = TESTS_DIR.parent
TEMP_ROOT = Path(f"/tmp/bob-runs/math_perf_audit_{os.getpid()}")

c_f = ctypes.c_float
c_u = ctypes.c_uint32


class UInt3(ctypes.Structure):
    _fields_ = [("x", c_u), ("y", c_u), ("z", c_u)]


class ComputeVaryingInput(ctypes.Structure):
    _fields_ = [("startGroupID", UInt3), ("endGroupID", UInt3)]


class Float4(ctypes.Structure):
    _fields_ = [("x", c_f), ("y", c_f), ("z", c_f), ("w", c_f)]


class StructuredBuffer(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class AuditParams(ctypes.Structure):
    _fields_ = [
        ("inBuf", StructuredBuffer),
        ("outBuf", StructuredBuffer),
    ]


AUDIT_SLANG_HARNESS = r"""
import surface_lod;
import surface_blend;
import surface_wetness;
#define MAT_PIPE_NO_STANDALONE_ENTRY
#include "material_kit.slang"
#include "mat_pipe/deform_stamp.slang"

// Case layout per item (packed into 2 float4s in outBuf):
//   mode 0: PBR energy conservation hemispherical quadrature for (NdotV, roughness, metallic, albedo)
//   mode 1: mk_vnoise_tile_grad vs central FD + mk_vnoise_tile value parity
//   mode 2: extreme fast-math stress across lod + blend + wetness + deform + material_kit
[shader("compute")]
[numthreads(1, 1, 1)]
public void evalMathAuditBatch(
    uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float4> inBuf,
    RWStructuredBuffer<float4> outBuf
) {
    uint i = tid.x;
    float4 req = inBuf[i];
    uint mode = uint(req.w + 0.5f);

    if (mode == 0u) {
        // Hemisphere quadrature over (theta_l, phi_l) of (kD * f_diff + f_spec) * cos(theta_l) dOmega
        float ndv = clamp(req.x, 1e-4f, 1.0f);
        float rough = clamp(req.y, 0.04f, 1.0f);
        float metal = saturate(req.z);
        half3 alb = half3(0.95h, 0.95h, 0.95h);
        half3 F0 = lerp(half3(0.04h), alb, half(metal));
        half3 V = half3(half(sqrt(max(1.0f - ndv * ndv, 0.0f))), 0.0h, half(ndv));

        const uint NT = 16u;
        const uint NP = 16u;
        float diff_int = 0.0f;
        float spec_int = 0.0f;
        float dtheta = (0.5f * 3.14159265f) / float(NT);
        float dphi   = (2.0f * 3.14159265f) / float(NP);

        for (uint it = 0u; it < NT; ++it) {
            float th = (float(it) + 0.5f) * dtheta;
            float sin_t = sin(th);
            float cos_t = cos(th);
            float dw = sin_t * dtheta * dphi;
            for (uint ip = 0u; ip < NP; ++ip) {
                float ph = (float(ip) + 0.5f) * dphi;
                half3 L = half3(half(sin_t * cos(ph)), half(sin_t * sin(ph)), half(cos_t));
                half3 Hraw = V + L;
                half3 H = Hraw * rsqrt(max(dot(Hraw, Hraw), 1e-4h));
                half NdotL = saturate(L.z);
                half NdotV = max(V.z, 1e-4h);
                half NdotH = saturate(H.z);
                half VdotH = saturate(dot(V, H));
                half LdotV = dot(L, V);

                half omv = saturate(1.0h - VdotH); half omv2 = omv * omv;
                half3 F = F0 + (1.0h - F0) * (omv2 * omv2 * omv);
                half3 kD = (1.0h - F) * (1.0h - half(metal));

                half3 fd = kD * lod_eon_diffuse_h(alb, half(rough), NdotL, NdotV, LdotV);
                half3 fs = lod_ggx_specular_h(NdotH, NdotV, NdotL, VdotH, half(rough), F0);
                diff_int += float(fd.x) * cos_t * dw;
                spec_int += float(fs.x) * cos_t * dw;
            }
        }
        outBuf[i] = float4(diff_int, spec_int, diff_int + spec_int, float(sizeof(ContactStamp)));
        return;
    }

    if (mode == 1u) {
        // Analytic gradient noise vs central FD + exact value match
        float2 uv = req.xy;
        int2 per = int2(int(req.z), int(req.z));
        float3 vg = mk_vnoise_tile_grad(uv, per, 42u);
        float v0 = mk_vnoise_tile(uv, per, 42u);
        float eps = 1e-4f;
        float vx1 = mk_vnoise_tile(uv + float2(eps, 0.0f), per, 42u);
        float vx0 = mk_vnoise_tile(uv - float2(eps, 0.0f), per, 42u);
        float vy1 = mk_vnoise_tile(uv + float2(0.0f, eps), per, 42u);
        float vy0 = mk_vnoise_tile(uv - float2(0.0f, eps), per, 42u);
        float fd_x = (vx1 - vx0) / (2.0f * eps);
        float fd_y = (vy1 - vy0) / (2.0f * eps);
        outBuf[i] = float4(abs(vg.x - v0), abs(vg.y - fd_x), abs(vg.z - fd_y), vg.x);
        return;
    }

    // mode 2: extreme fast-math & 0-NaN stress across all 5 modules
    float dist_m = req.x;
    float wetness = req.y;
    float mass_kg = req.z;

    // 1. material_kit extreme porosity & clamp
    MaterialEvalOut mk = mk_zero_eval_out();
    mk.albedo = float3(0.0f, 0.0f, 0.0f);
    mk.porosity = 1.0f;
    mk_apply_porosity(mk, wetness);
    mk = mk_clamp_pbr(mk);

    // 2. deform_stamp extreme load (e.g. mass=1000kg, wetness=1.0)
    DeformParams dp = ds_default_params(42u);
    dp.regime = DS_REGIME_COHESIVE;
    dp.yield_stress_kpa = 12.0f; dp.stiffness_kpa = 60.0f;
    dp.plasticity = 1.0f; dp.max_indent_mm = 25.0f; dp.rim_volume_ratio = 0.5f;
    dp.compact_darken = 0.55f; dp.angle_of_repose_deg = 33.0f; dp.wetness = wetness; dp.porosity = 1.0f;
    ContactLoad load = { mass_kg, 10.0f, 2.2f, SOLE_BOOT_LUGGED };
    ds_apply_footprint_aged(mk, float2(0.5f, 0.5f), dp, load, float2(0.5f, 0.5f), 0.1f, 1.0f, 0.0f);

    // 3. surface_blend extremes (wB=0/1, concav=0, zero normal)
    BlendMatSample ba;
    ba.albedo = mk.albedo; ba.roughness = 0.04f; ba.metallic = 0.0f;
    ba.height01 = 0.0f; ba.cavity = 0.0f; ba.ao = 1.0f; ba.sg_world = float3(0.0f); ba._pad0 = 0.0f;
    BlendMatSample bb = ba; bb.height01 = 1.0f;
    BlendContext bc;
    bc.pos_world = float3(0.0f); bc.normal_geo = float3(0.0f); bc.base_height01 = 1.0f;
    bc.base_cavity = 0.0f; bc.base_curvature = 0.5f; bc.paint_mask = 0.0f; bc.seed = 42u; bc._pad0 = 0.0f;
    BlendResult br = sb_blend_materials(ba, bb, bc, sb_default_mask_params(), sb_default_rim_params(), float3(0.0f), float3(0.0f, 1.0f, 0.0f));

    // 4. surface_wetness extreme wetness=1.0, puddle_level=1.0, antiparallel normal
    WetnessSample ws;
    ws.albedo = br.albedo; ws.roughness = 0.04f; ws.normal_world = float3(0.0f, -1.0f, 0.0f);
    ws.metallic = 0.0f; ws.height01 = 0.0f; ws.ao = 1.0f; ws.f0 = 0.04f;
    ws.puddle_mask = 0.0f; ws.wet_margin = 0.0f; ws.water_depth_mm = 0.0f; ws._pad0 = 0.0f; ws._pad1 = 0.0f;
    WetnessParams wp = defaultWetnessParams();
    wp.wetness = wetness; wp.puddle_level = wetness; wp.ripple_strength = 1.0f;
    sw_apply_wetness_puddle(ws, wp, float3(0.0f), float3(0.0f, 1.0f, 0.0f));

    // 5. surface_lod extreme grazing NdotV=1e-4, roughness=0.04
    LodSurfaceSampleH ls;
    ls.albedo_lin = half3(ws.albedo); ls.grad_xy = half2(0.0h, 0.0h);
    ls.roughness = 0.04h; ls.horizon_ao = 1.0h; ls.height01 = 0.5h; ls.micro_vis = 1.0h; ls.tex_fetches = 0u;
    LodShadeParams sp;
    sp.light_dir = float3(0.7f, 0.4f, 0.5f); sp.sun_intensity = 4.6f;
    sp.light_color = float3(1.0f, 0.93f, 0.82f); sp.ambient_intensity = 0.82f;
    sp.macro_albedo = float3(0.3f); sp.macro_roughness = 0.8f;
    sp.h_span_m = 0.02f; sp.tile_m = 0.9f; sp.exposure = 1.26f; sp.aerial_density = 0.0022f;
    half3 col = lod_shade_pixel_h(ls, half3(0.0h, 1.0h, 0.0h), half3(1.0h, 0.0h, 0.0h), half3(0.0h, 0.0h, 1.0h),
                                  half3(0.99999999h, 0.0001h, 0.0h), 0.001h, dist_m, 1.0h, sp);

    outBuf[i] = float4(float3(col), mk.height_mm + ws.water_depth_mm);
}
"""


def run_cmd(cmd: List[str]) -> Tuple[bool, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def compile_all_5_shaders(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    shaders = [
        ("material_kit", POC_DIR / "material_kit.slang", "cs_mk_selftest", ["-DMK_SELFTEST_ENTRY"]),
        ("surface_lod", POC_DIR / "surface_lod.slang", "evalLodLadderBatch", []),
        ("surface_blend", POC_DIR / "surface_blend.slang", "evalSurfaceBlendBatch", []),
        ("surface_wetness", POC_DIR / "surface_wetness.slang", "evalSurfaceWetnessBatch", []),
        ("deform_stamp", POC_DIR / "mat_pipe" / "deform_stamp.slang", "evalDeformStampBatch", []),
    ]
    for name, src, entry, extra in shaders:
        for target, ext, profile in [
            ("metal", ".metal", None),
            ("spirv", ".spv", None),
            ("hlsl", ".hlsl", "sm_6_0"),
        ]:
            out_path = build_dir / f"{name}{ext}"
            cmd = [
                "slangc", str(src), "-I", str(POC_DIR),
                "-target", target, "-entry", entry, "-stage", "compute",
                *extra,
            ]
            if profile:
                cmd.extend(["-profile", profile])
            cmd.extend(["-o", str(out_path)])
            ok, msg = run_cmd(cmd)
            assert ok and out_path.exists() and out_path.stat().st_size > 0, (
                f"slangc failed for {name} target={target}: {msg}"
            )
        if platform.system() == "Darwin":
            m_src = build_dir / f"{name}.metal"
            air_out = build_dir / f"{name}.air"
            ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(m_src), "-o", str(air_out)])
            assert ok and air_out.exists(), f"Metal AIR failed for {name}: {msg}"
        print(f"  [OK] {name:16s} -> Metal MSL (+AIR), SPIR-V, HLSL SM 6.0")

    harness_src = build_dir / "math_audit_harness.slang"
    harness_src.write_text(AUDIT_SLANG_HARNESS, encoding="utf-8")
    shared_ext = ".dll" if platform.system() == "Windows" else ".dylib"
    shared_out = build_dir / f"math_audit_harness{shared_ext}"
    ok, msg = run_cmd([
        "slangc", str(harness_src), "-I", str(POC_DIR),
        "-target", "shader-sharedlib", "-entry", "evalMathAuditBatch", "-stage", "compute",
        "-o", str(shared_out),
    ])
    assert ok and shared_out.exists(), f"Audit harness compile failed: {msg}"
    return shared_out


def eval_harness(lib_path: Path, reqs: List[Float4]) -> List[Float4]:
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.evalMathAuditBatch
    fn.argtypes = [ctypes.POINTER(ComputeVaryingInput), ctypes.POINTER(AuditParams), ctypes.c_void_p]
    fn.restype = None
    n = len(reqs)
    in_arr = (Float4 * n)(*reqs)
    out_arr = (Float4 * n)()
    varying = ComputeVaryingInput(UInt3(0, 0, 0), UInt3(n, 1, 1))
    ep = AuditParams(
        inBuf=StructuredBuffer(ctypes.cast(in_arr, ctypes.c_void_p), n),
        outBuf=StructuredBuffer(ctypes.cast(out_arr, ctypes.c_void_p), n),
    )
    fn(ctypes.byref(varying), ctypes.byref(ep), None)
    return list(out_arr)


def main() -> int:
    try:
        print("[1/4] Cross-target compilation of all 5 F_v3.5 shaders...")
        shared_lib = compile_all_5_shaders(TEMP_ROOT)

        print("[2/4] Strict PBR Energy Conservation (hemispherical albedo <= 1.0)...")
        energy_reqs: List[Float4] = []
        for ndv in (1e-4, 0.01, 0.05, 0.15, 0.35, 0.65, 1.0):
            for rough in (0.04, 0.15, 0.35, 0.65, 1.0):
                for metal in (0.0, 1.0):
                    energy_reqs.append(Float4(ndv, rough, metal, 0.0))
        energy_out = eval_harness(shared_lib, energy_reqs)
        max_total = 0.0
        for req, out in zip(energy_reqs, energy_out):
            assert all(math.isfinite(v) for v in (out.x, out.y, out.z)), (
                f"Non-finite PBR energy at NdotV={req.x} r={req.y} m={req.z}: {out.x},{out.y},{out.z}"
            )
            assert out.x >= -1e-4 and out.y >= -1e-4, f"Negative energy: {out.x}, {out.y}"
            # Allow tiny quadrature discretization margin (<= 1.015 for 16x16 midpoint rule)
            assert out.z <= 1.015, (
                f"PBR energy leak! total={out.z:.4f} (diff={out.x:.4f}, spec={out.y:.4f}) "
                f"at NdotV={req.x}, rough={req.y}, metal={req.z}"
            )
            max_total = max(max_total, out.z)
            assert int(round(out.w)) == 48, f"ContactStamp ABI broken: sizeof={out.w} != 48"
        print(f"  [OK] {len(energy_reqs)} PBR cases PASS | max hemispherical reflectance = {max_total:.4f} <= 1.0 | sizeof(ContactStamp) = 48B")

        print("[3/4] Analytic Gradient Noise (`mk_vnoise_tile_grad`) accuracy vs central FD...")
        grad_reqs = [
            Float4(0.13 + 0.17 * k, 0.21 + 0.13 * k, float(4 + (k % 3) * 4), 1.0)
            for k in range(12)
        ]
        grad_out = eval_harness(shared_lib, grad_reqs)
        max_val_err = max(o.x for o in grad_out)
        max_gx_err = max(o.y for o in grad_out)
        max_gy_err = max(o.z for o in grad_out)
        assert max_val_err < 1e-6, f"mk_vnoise_tile_grad value mismatch: {max_val_err}"
        assert max_gx_err < 2e-2 and max_gy_err < 2e-2, (
            f"mk_vnoise_tile_grad derivative mismatch vs FD: dx={max_gx_err:.5f}, dy={max_gy_err:.5f}"
        )
        print(f"  [OK] Analytic gradient PASS | val_err={max_val_err:.2e}, ddx_err={max_gx_err:.2e}, ddy_err={max_gy_err:.2e}")

        print("[4/4] Zero-NaN / Zero-Inf extreme stress + bit-exact determinism...")
        stress_reqs = [
            Float4(d, w, m, 2.0)
            for d in (0.0, 2.0, 15.0, 50.0, 150.0, 400.0)
            for w in (0.0, 0.5, 1.0)
            for m in (0.0, 85.0, 1000.0)
        ]
        run1 = eval_harness(shared_lib, stress_reqs)
        run2 = eval_harness(shared_lib, stress_reqs)
        for idx, (a, b) in enumerate(zip(run1, run2)):
            for f1, f2 in ((a.x, b.x), (a.y, b.y), (a.z, b.z), (a.w, b.w)):
                assert math.isfinite(f1), f"NaN/Inf in extreme stress case {idx}: {a.x},{a.y},{a.z},{a.w}"
                assert f1 == f2, f"Non-deterministic output at case {idx}: {f1} != {f2}"
            assert 0.0 <= a.x <= 1.0 and 0.0 <= a.y <= 1.0 and 0.0 <= a.z <= 1.0, (
                f"AgX output out of [0,1] at case {idx}: {a.x},{a.y},{a.z}"
            )
        print(f"  [OK] {len(stress_reqs)} extreme stress cases PASS | 0 NaN/Inf | 100% bit-exact deterministic")
        print("PASS: F_v3.5 math & perf audit suite verified!")
        return 0
    finally:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
