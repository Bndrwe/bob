#!/usr/bin/env python3
"""Canonical Slang Shader Nodes (Fase 1A) compilation & numerical invariant test suite.

Verifies:
1. tools/slang/shader_nodes.slang <= 380 LOC, clean-room MIT, exports all 15 canonical nodes.
2. Compiles cleanly via slangc to BOTH Metal MSL (macOS) AND Vulkan SPIR-V (Win/Linux),
   plus Apple Metal AIR validation on macOS.
3. Executes all 15 nodes on real Metal GPU (macOS) and validates numerical invariants:
   finiteness, [0,1] ranges, analytical vs finite-diff gradient, Nyquist band-limiting by fp,
   Voronoi F1/SmoothF1/DistanceToEdge, SDF signs, and sn_clamp_shading_normal / sn_bump_3d
   safety (dot(N, N_geo) >= 0.25, dot(N, V) >= 0.05, zero NaN/flip).
"""
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLANG_DIR = ROOT / "tools" / "slang"
SHADER_NODES = SLANG_DIR / "shader_nodes.slang"

REQUIRED_EXPORTS = (
    "ShaderNodeOut",
    "sn_mapping_3d",
    "sn_map_range",
    "sn_shaping_bias_gain",
    "sn_color_ramp_3",
    "sn_color_ramp_4",
    "sn_mix_color",
    "sn_noise_3d_fp",
    "sn_voronoi_3d",
    "sn_wave_3d",
    "sn_brick_2d",
    "sn_sdf_shape_2d",
    "sn_domain_warp_3d",
    "sn_clamp_shading_normal",
    "sn_bump_3d",
    "sn_height_blend",
    "sn_slope_cavity_mask",
    "sn_principled_pack",
)

NUM_SLOTS = 96

HARNESS_SLANG = r"""
import shader_nodes;

RWStructuredBuffer<float4> gOut;

[shader("compute")]
[numthreads(1, 1, 1)]
void eval_shader_nodes(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) return;

    // 0..1: sn_mapping_3d
    gOut[0] = float4(sn_mapping_3d(float3(1.0f, 2.0f, 3.0f), float3(0.0f), float3(0.0f), float3(1.0f)), 0.0f);
    gOut[1] = float4(sn_mapping_3d(float3(1.0f, 0.0f, 0.0f), float3(1.0f, 2.0f, 3.0f), float3(0.0f, 0.0f, 1.5707963f), float3(2.0f, 1.0f, 1.0f)), 0.0f);
    // 2..3: sn_map_range
    gOut[2] = float4(sn_map_range(0.5f, 0.0f, 1.0f, 10.0f, 20.0f, true), sn_map_range(2.0f, 0.0f, 1.0f, 10.0f, 20.0f, true),
                     sn_map_range(2.0f, 0.0f, 1.0f, 10.0f, 20.0f, false), sn_map_range(5.0f, 2.0f, 2.0f, 3.0f, 9.0f, true));
    gOut[3] = float4(sn_map_range(-1.0f, 0.0f, 1.0f, 10.0f, 0.0f, true), sn_map_range(0.25f, 0.0f, 1.0f, 10.0f, 0.0f, true), 0.0f, 0.0f);
    // 4..5: sn_shaping_bias_gain
    gOut[4] = float4(sn_shaping_bias_gain(0.0f, 0.5f, 0.5f), sn_shaping_bias_gain(0.25f, 0.5f, 0.5f),
                     sn_shaping_bias_gain(0.75f, 0.5f, 0.5f), sn_shaping_bias_gain(1.0f, 0.5f, 0.5f));
    gOut[5] = float4(sn_shaping_bias_gain(0.5f, 0.8f, 0.5f), sn_shaping_bias_gain(0.5f, 0.2f, 0.5f),
                     sn_shaping_bias_gain(0.25f, 0.5f, 0.8f), sn_shaping_bias_gain(0.75f, 0.5f, 0.8f));
    // 6..11: sn_color_ramp_3 & sn_color_ramp_4
    float3 r0 = float3(1, 0, 0), r1 = float3(0, 1, 0), r2 = float3(0, 0, 1), r3 = float3(1, 1, 0);
    gOut[6]  = float4(sn_color_ramp_3(-0.5f, 0.0f, r0, 0.5f, r1, 1.0f, r2), 0.0f);
    gOut[7]  = float4(sn_color_ramp_3(0.25f, 0.0f, r0, 0.5f, r1, 1.0f, r2), 0.0f);
    gOut[8]  = float4(sn_color_ramp_3(1.5f,  0.0f, r0, 0.5f, r1, 1.0f, r2), 0.0f);
    gOut[9]  = float4(sn_color_ramp_4(0.5f,  0.0f, r0, 0.25f, r1, 0.75f, r2, 1.0f, r3), 0.0f);
    gOut[10] = float4(sn_color_ramp_4(0.875f, 0.0f, r0, 0.25f, r1, 0.75f, r2, 1.0f, r3), 0.0f);
    gOut[11] = float4(sn_color_ramp_3(0.5f,  0.5f, r0, 0.5f, r1, 0.5f, r2), 0.0f);
    // 12..16: sn_mix_color (0=mix, 1=mul, 2=add, 3=overlay, 4=screen)
    float3 ma = float3(0.2f, 0.6f, 0.8f), mb = float3(0.5f, 0.4f, 0.5f);
    gOut[12] = float4(sn_mix_color(ma, mb, 0.5f, 0), 0.0f);
    gOut[13] = float4(sn_mix_color(ma, mb, 1.0f, 1), 0.0f);
    gOut[14] = float4(sn_mix_color(ma, mb, 1.0f, 2), 0.0f);
    gOut[15] = float4(sn_mix_color(ma, mb, 1.0f, 3), 0.0f);
    gOut[16] = float4(sn_mix_color(ma, mb, 1.0f, 4), 0.0f);

    // 17..25: sn_noise_3d_fp (gradient check + fp band-limiting sweep + distortion)
    float3 np = float3(1.37f, -0.83f, 2.41f);
    float eps = 1e-3f;
    gOut[17] = sn_noise_3d_fp(np, 2.0f, 3.0f, 0.5f, 0.0f, 0.0f);
    float nx_p = sn_noise_3d_fp(np + float3(eps, 0.0f, 0.0f), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    float nx_m = sn_noise_3d_fp(np - float3(eps, 0.0f, 0.0f), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    float ny_p = sn_noise_3d_fp(np + float3(0.0f, eps, 0.0f), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    float ny_m = sn_noise_3d_fp(np - float3(0.0f, eps, 0.0f), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    float nz_p = sn_noise_3d_fp(np + float3(0.0f, 0.0f, eps), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    float nz_m = sn_noise_3d_fp(np - float3(0.0f, 0.0f, eps), 2.0f, 3.0f, 0.5f, 0.0f, 0.0f).x;
    gOut[18] = float4(0.0f, (nx_p - nx_m) / (2.0f * eps), (ny_p - ny_m) / (2.0f * eps), (nz_p - nz_m) / (2.0f * eps));

    // Band-limiting sweep over 16 sample points: compute mean abs(val-0.5) & mean |grad| for fp=0, 0.08, 0.25, 2.0
    float fps[4] = { 0.0f, 0.08f, 0.25f, 2.0f };
    for (int fi = 0; fi < 4; ++fi) {
        float dev = 0.0f, gmag = 0.0f, vmin = 10.0f, vmax = -10.0f;
        for (int s = 0; s < 16; ++s) {
            float3 sp = float3(float(s) * 0.43f + 0.17f, float(s) * 0.71f - 1.3f, float(s) * 0.29f + 0.5f);
            float4 r = sn_noise_3d_fp(sp, 2.0f, 4.0f, 0.55f, 0.3f, fps[fi]);
            dev += abs(r.x - 0.5f);
            gmag += length(r.yzw);
            vmin = min(vmin, r.x);
            vmax = max(vmax, r.x);
        }
        gOut[19 + fi] = float4(dev / 16.0f, gmag / 16.0f, vmin, vmax);
    }

    // 23..28: sn_voronoi_3d (0=F1, 1=SmoothF1, 2=DistanceToEdge)
    float3 vp = float3(1.23f, 2.47f, -0.61f);
    gOut[23] = sn_voronoi_3d(vp, 2.0f, 1.0f, 0);
    gOut[24] = sn_voronoi_3d(vp, 2.0f, 1.0f, 1);
    gOut[25] = sn_voronoi_3d(vp, 2.0f, 1.0f, 2);
    // Deterministic cell center vs cell edge with randomness=0
    gOut[26] = sn_voronoi_3d(float3(0.5f, 0.5f, 0.5f), 1.0f, 0.0f, 0);
    gOut[27] = sn_voronoi_3d(float3(0.5f, 0.5f, 0.5f), 1.0f, 0.0f, 2);
    gOut[28] = sn_voronoi_3d(float3(1.0f, 0.5f, 0.5f), 1.0f, 0.0f, 2);

    // 29..30: sn_wave_3d (0=sin, 1=saw, 2=tri, distorted & undistorted)
    gOut[29] = float4(sn_wave_3d(float3(0.25f, 0.1f, 0.2f), 1.0f, 0.0f, 2.0f, 0), sn_wave_3d(float3(0.25f, 0.1f, 0.2f), 1.0f, 0.0f, 2.0f, 1),
                      sn_wave_3d(float3(0.25f, 0.1f, 0.2f), 1.0f, 0.0f, 2.0f, 2), sn_wave_3d(float3(0.5f,  0.1f, 0.2f), 1.0f, 0.0f, 2.0f, 2));
    gOut[30] = float4(sn_wave_3d(float3(0.37f, 1.2f, -0.4f), 3.0f, 2.5f, 3.0f, 0), sn_wave_3d(float3(0.37f, 1.2f, -0.4f), 3.0f, 2.5f, 3.0f, 1),
                      sn_wave_3d(float3(0.37f, 1.2f, -0.4f), 3.0f, 2.5f, 3.0f, 2), 0.0f);
    // 31..33: sn_brick_2d (center of brick vs mortar seam vs neighbor brick)
    gOut[31] = float4(sn_brick_2d(float2(0.5f, 0.25f), 1.0f, 0.05f, 0.01f, 0.0f, 0.5f), 0.0f);
    gOut[32] = float4(sn_brick_2d(float2(0.005f, 0.25f), 1.0f, 0.05f, 0.01f, 0.0f, 0.5f), 0.0f);
    gOut[33] = float4(sn_brick_2d(float2(1.5f, 0.25f), 1.0f, 0.05f, 0.01f, 0.0f, 0.5f), 0.0f);
    // 34..37: sn_sdf_shape_2d (0=circle, 1=box, 2=hex, 3=capsule) at (0,0), (0.5,0), (1.0,0)
    for (int k = 0; k < 4; ++k)
        gOut[34 + k] = float4(sn_sdf_shape_2d(float2(0.0f, 0.0f), k, 0.5f, 0.05f), sn_sdf_shape_2d(float2(0.5f, 0.0f), k, 0.5f, 0.05f),
                              sn_sdf_shape_2d(float2(1.0f, 0.0f), k, 0.5f, 0.05f), 0.0f);

    // 38..40: sn_domain_warp_3d (fp=0, strength=0, fp=2.0 band-limited)
    float3 wp = float3(1.2f, -0.5f, 0.8f);
    gOut[38] = float4(sn_domain_warp_3d(wp, 2.0f, 0.5f, 0.0f), 0.0f);
    gOut[39] = float4(sn_domain_warp_3d(wp, 2.0f, 0.0f, 0.0f), 0.0f);
    gOut[40] = float4(sn_domain_warp_3d(wp, 2.0f, 0.5f, 2.0f), 0.0f);

    // 41..47: sn_clamp_shading_normal & sn_bump_3d stress tests
    float3 Ng = float3(0.0f, 0.0f, 1.0f);
    float3 V_grazing = normalize(float3(0.996f, 0.0f, 0.089f)); // dot(Ng, V) ~ 0.089 >= 0.05
    float3 V_up = float3(0.0f, 0.0f, 1.0f);
    float nan_v = asfloat(0x7FC00000u | tid.x);
    gOut[41] = float4(sn_clamp_shading_normal(float3(0.0f, 0.0f, -1.0f), Ng, V_up), 0.0f);      // inverted
    gOut[42] = float4(sn_clamp_shading_normal(float3(0.0f, 0.0f, 0.0f), Ng, V_up), 0.0f);       // zero
    gOut[43] = float4(sn_clamp_shading_normal(float3(nan_v, 0.0f, 1.0f), Ng, V_up), 0.0f);      // NaN
    gOut[44] = float4(sn_clamp_shading_normal(normalize(float3(-0.98f, 0.0f, 0.2f)), Ng, V_grazing), 0.0f); // backfacing V
    gOut[45] = float4(sn_bump_3d(Ng, V_grazing, float3(1e5f, -1e5f, 0.0f), 1.0f, 10.0f), 0.0f); // extreme gradient
    gOut[46] = float4(sn_bump_3d(Ng, V_up, float3(0.5f, 0.0f, 0.0f), 1.0f, 0.5f), 0.0f);        // mild bump
    gOut[47] = float4(sn_bump_3d(Ng, V_up, float3(nan_v, nan_v, 0.0f), 1.0f, 1.0f), 0.0f);      // NaN grad

    // 48: sn_height_blend
    gOut[48] = float4(sn_height_blend(0.8f, 0.2f, 0.0f, 0.2f), sn_height_blend(0.2f, 0.8f, 1.0f, 0.2f),
                      sn_height_blend(0.2f, 0.9f, 0.5f, 0.2f), sn_height_blend(0.9f, 0.2f, 0.5f, 0.2f));
    // 49: sn_slope_cavity_mask
    gOut[49] = float4(sn_slope_cavity_mask(float3(0, 0, 1), 0.0f, 0.3f, 0.7f, 0.0f), sn_slope_cavity_mask(float3(1, 0, 0), 0.0f, 0.3f, 0.7f, 0.0f),
                      sn_slope_cavity_mask(float3(1, 0, 0), 1.0f, 0.3f, 0.7f, 0.5f), sn_slope_cavity_mask(float3(0, 0, 0.5f), 0.5f, 0.3f, 0.7f, 0.0f));

    // 50..53: sn_principled_pack (normal + NaN/out-of-range sanitization)
    ShaderNodeOut o1 = sn_principled_pack(float3(0.2f, 0.4f, 0.8f), float3(0.0f, 3.0f, 4.0f), 0.35f, 0.75f, 0.9f, 0.12f);
    gOut[50] = float4(o1.albedo, o1.roughness);
    gOut[51] = float4(o1.normal, o1.metallic);
    gOut[52] = float4(o1.ao, o1.height, 0.0f, 0.0f);
    ShaderNodeOut o2 = sn_principled_pack(float3(nan_v, -1.0f, 2.0f), float3(0.0f, 0.0f, 0.0f), nan_v, 2.5f, -0.5f, nan_v);
    gOut[53] = float4(o2.albedo.x, o2.roughness, o2.metallic, o2.ao);
    gOut[54] = float4(o2.normal, o2.height);
}
"""

METAL_RUNNER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4) return 2;
        NSString* mslPath = [NSString stringWithUTF8String:argv[1]];
        NSString* outPath = [NSString stringWithUTF8String:argv[2]];
        NSUInteger count = (NSUInteger)strtoul(argv[3], nullptr, 10);

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:mslPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "read msl failed: %s\n", err.localizedDescription.UTF8String); return 3; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 4; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "metal compile failed: %s\n", err.localizedDescription.UTF8String); return 5; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"eval_shader_nodes"];
        if (!fn) { fprintf(stderr, "function eval_shader_nodes not found\n"); return 6; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "pso failed: %s\n", err.localizedDescription.UTF8String); return 7; }

        NSUInteger bytes = count * sizeof(float) * 4;
        id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        memset(buf.contents, 0, bytes);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "gpu error: %s\n", cb.error.localizedDescription.UTF8String); return 8; }

        FILE* f = fopen(outPath.UTF8String, "wb");
        if (!f) return 9;
        fwrite(buf.contents, 1, bytes, f);
        fclose(f);
        return 0;
    }
}
"""


def find_slangc():
    for c in (os.environ.get("SLANGC"), "/Users/rodrigosouza/.local/bin/slangc", shutil.which("slangc")):
        if c and Path(c).is_file():
            return str(c)
    return None


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def len3(a):
    return math.sqrt(dot3(a, a))


class TestShaderNodes(unittest.TestCase):
    def test_loc_budget_license_and_exports(self):
        self.assertTrue(SHADER_NODES.is_file(), f"missing {SHADER_NODES}")
        src = SHADER_NODES.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        self.assertLessEqual(loc, 380, f"shader_nodes.slang exceeds 380 LOC ({loc})")
        self.assertIn("MIT", src[:400], "missing MIT clean-room header")
        self.assertNotIn("GPL", src.upper(), "GPL reference forbidden in clean-room module")
        for sym in REQUIRED_EXPORTS:
            pat = rf"\bpublic\s+(?:struct\s+|float\d?\s+|ShaderNodeOut\s+){re.escape(sym)}\b"
            self.assertRegex(src, pat, f"missing public export: {sym}")

    def test_compile_metal_spirv_and_execute_invariants(self):
        slangc = find_slangc()
        if not slangc:
            self.skipTest("slangc not installed on this host")

        out = Path("/tmp/bob-runs/shader-nodes-test")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        try:
            harness = out / "eval_nodes.slang"
            harness.write_text(HARNESS_SLANG, encoding="utf-8")
            msl = out / "eval_nodes.metal"
            spv = out / "eval_nodes.spv"

            # 1. Compile to Metal MSL
            r_msl = subprocess.run(
                [slangc, str(harness), "-I", str(SLANG_DIR), "-target", "metal",
                 "-entry", "eval_shader_nodes", "-stage", "compute", "-o", str(msl)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_msl.returncode, 0, f"slangc metal failed:\n{r_msl.stderr}")
            self.assertTrue(msl.is_file() and msl.stat().st_size > 0)

            # 2. Compile to Vulkan SPIR-V
            r_spv = subprocess.run(
                [slangc, str(harness), "-I", str(SLANG_DIR), "-target", "spirv",
                 "-profile", "spirv_1_5", "-entry", "eval_shader_nodes", "-stage", "compute", "-o", str(spv)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_spv.returncode, 0, f"slangc spirv failed:\n{r_spv.stderr}")
            spv_bytes = spv.read_bytes()
            self.assertGreater(len(spv_bytes), 64)
            magic = struct.unpack("<I", spv_bytes[:4])[0]
            self.assertEqual(magic, 0x07230203, f"invalid SPIR-V magic: {hex(magic)}")

            # 3. On macOS, validate with Apple Metal compiler and run real GPU numerical unit tests
            if platform.system() != "Darwin" or not shutil.which("clang++"):
                return

            air = out / "eval_nodes.air"
            r_air = subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-c", str(msl), "-o", str(air)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_air.returncode, 0, f"Apple metal compiler failed:\n{r_air.stderr}")

            runner_mm = out / "run_metal.mm"
            runner_bin = out / "run_metal"
            bin_out = out / "results.bin"
            runner_mm.write_text(METAL_RUNNER_MM, encoding="utf-8")
            r_cc = subprocess.run(
                ["clang++", "-std=c++17", "-fobjc-arc", str(runner_mm),
                 "-framework", "Metal", "-framework", "Foundation", "-o", str(runner_bin)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_cc.returncode, 0, f"clang++ Metal runner failed:\n{r_cc.stderr}")

            r_run = subprocess.run(
                [str(runner_bin), str(msl), str(bin_out), str(NUM_SLOTS)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_run.returncode, 0, f"Metal GPU run failed:\n{r_run.stderr}")

            raw = bin_out.read_bytes()
            vals = [struct.unpack_from("<4f", raw, i * 16) for i in range(NUM_SLOTS)]

            # Global finiteness invariant across all populated slots (0..54)
            for idx in range(55):
                for c in vals[idx]:
                    self.assertTrue(math.isfinite(c), f"non-finite output at slot {idx}: {vals[idx]}")

            # 1. sn_mapping_3d
            self.assertAlmostEqual(vals[0][0], 1.0, places=5)
            self.assertAlmostEqual(vals[0][1], 2.0, places=5)
            self.assertAlmostEqual(vals[0][2], 3.0, places=5)
            # (1,0,0) * scale(2,1,1) = (2,0,0), rotZ(pi/2) -> (0,2,0), + loc(1,2,3) -> (1,4,3)
            self.assertAlmostEqual(vals[1][0], 1.0, places=4)
            self.assertAlmostEqual(vals[1][1], 4.0, places=4)
            self.assertAlmostEqual(vals[1][2], 3.0, places=4)

            # 2. sn_map_range
            self.assertAlmostEqual(vals[2][0], 15.0, places=4)
            self.assertAlmostEqual(vals[2][1], 20.0, places=4)
            self.assertAlmostEqual(vals[2][2], 30.0, places=4)
            self.assertAlmostEqual(vals[2][3], 3.0, places=4)  # zero-span guard
            self.assertAlmostEqual(vals[3][0], 10.0, places=4)
            self.assertAlmostEqual(vals[3][1], 7.5, places=4)

            # 3. sn_shaping_bias_gain
            self.assertAlmostEqual(vals[4][0], 0.0, places=4)
            self.assertAlmostEqual(vals[4][1], 0.25, places=4)
            self.assertAlmostEqual(vals[4][2], 0.75, places=4)
            self.assertAlmostEqual(vals[4][3], 1.0, places=4)
            self.assertGreater(vals[5][0], 0.7)   # bias=0.8 lifts midpoint
            self.assertLess(vals[5][1], 0.3)      # bias=0.2 lowers midpoint
            self.assertLess(vals[5][2], 0.25)     # gain=0.8 steepens S-curve
            self.assertGreater(vals[5][3], 0.75)

            # 4. sn_color_ramp_3 & sn_color_ramp_4
            self.assertAlmostEqual(vals[6][0], 1.0, places=4)
            self.assertAlmostEqual(vals[7][0], 0.5, places=4)
            self.assertAlmostEqual(vals[7][1], 0.5, places=4)
            self.assertAlmostEqual(vals[8][2], 1.0, places=4)
            self.assertAlmostEqual(vals[9][1], 0.5, places=4)
            self.assertAlmostEqual(vals[9][2], 0.5, places=4)
            self.assertAlmostEqual(vals[10][0], 0.5, places=4)
            self.assertAlmostEqual(vals[10][1], 0.5, places=4)
            self.assertAlmostEqual(vals[10][2], 0.5, places=4)

            # 5. sn_mix_color
            self.assertAlmostEqual(vals[12][0], 0.35, places=4)  # mix
            self.assertAlmostEqual(vals[13][0], 0.10, places=4)  # mul
            self.assertAlmostEqual(vals[14][0], 0.70, places=4)  # add
            self.assertAlmostEqual(vals[15][0], 0.20, places=4)  # overlay (2*0.2*0.5)
            self.assertAlmostEqual(vals[16][0], 0.60, places=4)  # screen (1-0.8*0.5)

            # 6. sn_noise_3d_fp: range [0,1], analytical grad == finite-diff grad, fp band-limiting
            self.assertTrue(0.0 <= vals[17][0] <= 1.0)
            for axis in (1, 2, 3):
                self.assertAlmostEqual(vals[17][axis], vals[18][axis], delta=0.05,
                                       msg=f"analytical grad mismatch axis {axis}: {vals[17]} vs {vals[18]}")
            devs = [vals[19 + i][0] for i in range(4)]
            gmags = [vals[19 + i][1] for i in range(4)]
            for i in range(4):
                self.assertGreaterEqual(vals[19 + i][2], 0.0)
                self.assertLessEqual(vals[19 + i][3], 1.0)
            self.assertGreater(devs[0], 0.02, "noise at fp=0 should have non-trivial variance")
            self.assertGreater(gmags[0], gmags[1], "fp=0.08 should attenuate high-freq gradient vs fp=0")
            self.assertGreater(gmags[1], gmags[2], "fp=0.25 should attenuate gradient vs fp=0.08")
            self.assertLess(devs[3], 1e-5, f"large fp=2.0 must converge to 0.5 (dev={devs[3]})")
            self.assertLess(gmags[3], 1e-5, f"large fp=2.0 must converge gradient to 0 (gmag={gmags[3]})")

            # 7. sn_voronoi_3d
            for slot in (23, 24, 25):
                self.assertGreaterEqual(vals[slot][0], 0.0)
                for ch in (1, 2, 3):
                    self.assertTrue(0.0 <= vals[slot][ch] <= 1.0)
            self.assertLessEqual(vals[24][0], vals[23][0] + 1e-4, "SmoothF1 must be <= F1")
            self.assertAlmostEqual(vals[26][0], 0.0, places=4)    # center of cell, randomness=0 -> dist=0
            self.assertAlmostEqual(vals[27][0], 0.5, places=4)    # center of cell -> dist to edge = 0.5
            self.assertAlmostEqual(vals[28][0], 0.0, places=4)    # on cell border -> dist to edge = 0.0

            # 8. sn_wave_3d
            for slot in (29, 30):
                for ch in range(4):
                    self.assertTrue(0.0 <= vals[slot][ch] <= 1.0)
            self.assertAlmostEqual(vals[29][0], 1.0, places=4)    # sin(pi/2) -> 1.0
            self.assertAlmostEqual(vals[29][1], 0.25, places=4)   # saw(0.25) -> 0.25
            self.assertAlmostEqual(vals[29][2], 0.5, places=4)    # tri(0.25) -> 0.5
            self.assertAlmostEqual(vals[29][3], 1.0, places=4)    # tri(0.5) -> 1.0

            # 9. sn_brick_2d
            for slot in (31, 32, 33):
                for ch in range(3):
                    self.assertTrue(0.0 <= vals[slot][ch] <= 1.0)
            self.assertAlmostEqual(vals[31][1], 0.0, places=4)    # brick center: no mortar
            self.assertGreater(vals[32][1], 0.9)                  # brick seam: mortar
            self.assertNotAlmostEqual(vals[31][2], vals[33][2], places=4)  # distinct cell hashes

            # 10. sn_sdf_shape_2d (0=circle, 1=box, 2=hex, 3=capsule)
            for k in range(4):
                inside, edge, outside = vals[34 + k][0], vals[34 + k][1], vals[34 + k][2]
                self.assertLess(inside, 0.0, f"SDF kind {k} should be < 0 at origin, got {inside}")
                self.assertAlmostEqual(edge, 0.0, delta=0.08, msg=f"SDF kind {k} edge mismatch: {edge}")
                self.assertGreater(outside, 0.3, f"SDF kind {k} should be > 0 outside, got {outside}")

            # 11. sn_domain_warp_3d
            wp = (1.2, -0.5, 0.8)
            self.assertGreater(len3(tuple(vals[38][i] - wp[i] for i in range(3))), 1e-3)
            for i in range(3):
                self.assertAlmostEqual(vals[39][i], wp[i], places=5)  # strength=0
                self.assertAlmostEqual(vals[40][i], wp[i], places=4)  # fp=2.0 band-limited to identity

            # 12. sn_clamp_shading_normal & sn_bump_3d safety invariants
            ng = (0.0, 0.0, 1.0)
            v_graz = (0.996 / math.sqrt(0.996**2 + 0.089**2), 0.0, 0.089 / math.sqrt(0.996**2 + 0.089**2))
            v_map = {41: ng, 42: ng, 43: ng, 44: v_graz, 45: v_graz, 46: ng, 47: ng}
            for slot, v_dir in v_map.items():
                n = vals[slot][:3]
                self.assertAlmostEqual(len3(n), 1.0, delta=1e-3, msg=f"slot {slot} not unit: {n}")
                self.assertGreaterEqual(dot3(n, ng), 0.25 - 1e-4, msg=f"slot {slot} flipped N_geo: {n}")
                self.assertGreaterEqual(dot3(n, v_dir), 0.05 - 1e-4, msg=f"slot {slot} black-acne V: {n}")
            # Mild positive dH/dx bump tilts normal toward -X
            self.assertLess(vals[46][0], -0.1)

            # 13. sn_height_blend
            self.assertAlmostEqual(vals[48][0], 0.0, places=4)
            self.assertAlmostEqual(vals[48][1], 1.0, places=4)
            self.assertGreater(vals[48][2], 0.8)
            self.assertLess(vals[48][3], 0.2)

            # 14. sn_slope_cavity_mask
            self.assertAlmostEqual(vals[49][0], 1.0, places=4)
            self.assertAlmostEqual(vals[49][1], 0.0, places=4)
            self.assertAlmostEqual(vals[49][2], 0.5, places=4)
            self.assertAlmostEqual(vals[49][3], 1.0, places=4)  # (0,0,0.5) normalized -> (0,0,1)

            # 15. sn_principled_pack
            self.assertAlmostEqual(vals[50][0], 0.2, places=4)
            self.assertAlmostEqual(vals[50][3], 0.35, places=4)
            self.assertAlmostEqual(len3(vals[51][:3]), 1.0, places=4)
            self.assertAlmostEqual(vals[51][3], 0.75, places=4)
            self.assertAlmostEqual(vals[52][0], 0.9, places=4)
            self.assertAlmostEqual(vals[52][1], 0.12, places=4)
            # NaN/out-of-range sanitization
            self.assertAlmostEqual(vals[53][0], 0.5, places=4)  # NaN albedo -> 0.5
            self.assertAlmostEqual(vals[53][1], 0.5, places=4)  # NaN roughness -> 0.5
            self.assertAlmostEqual(vals[53][2], 1.0, places=4)  # metallic 2.5 -> 1.0
            self.assertAlmostEqual(vals[53][3], 0.0, places=4)  # ao -0.5 -> 0.0
            self.assertAlmostEqual(len3(vals[54][:3]), 1.0, places=4)  # zero normal -> (0,0,1)
            self.assertAlmostEqual(vals[54][3], 0.0, places=4)  # NaN height -> 0.0
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
