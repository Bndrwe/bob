#!/usr/bin/env python3
"""Bob F_v2 Express Material Benchmark & Critic CLI (MIT, zero external Python deps).

Compiles the F_v2 Metal Arena host ONCE into ~/.cache/bob-mat-bench/arena_host,
then per material: slangc->metallib, GPU-bake 2048x2048x11-mip, 4x 1080p renders,
M4 Pro GPU ms @ 100% 1080p, ref-anchored critic, organic anti-slop, and VPS judge.
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
ARENA_DIR = SCRIPT_DIR / "arena"
CACHE_DIR = Path.home() / ".cache" / "bob-mat-bench"
HOST_BIN, HOST_SRC, HOST_HASH_FILE = CACHE_DIR / "arena_host", CACHE_DIR / "arena_host.mm", CACHE_DIR / "arena_host.sha256"

ARENA_HOST_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_geom.hpp"
#include "arena_image.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>
namespace fs = std::filesystem;
struct BenchBakeParams { uint32_t seed, tex_size; float tile_m, h_min_mm, inv_span_mm, wetness, wear, moss_cover, dust; uint32_t _p0, _p1, _p2; };
struct GpuMesh { id<MTLBuffer> src = nil, dst = nil, idx = nil; uint32_t vc = 0, ic = 0; };
static GpuMesh upload_mesh(id<MTLDevice> d, const CpuMesh& c) {
    GpuMesh g; g.vc = (uint32_t)c.vertices.size(); g.ic = (uint32_t)c.indices.size();
    g.src = [d newBufferWithBytes:c.vertices.data() length:g.vc * sizeof(VertexIn) options:MTLResourceStorageModeShared];
    g.dst = [d newBufferWithLength:g.vc * sizeof(DisplacedVertex) options:MTLResourceStorageModePrivate];
    g.idx = [d newBufferWithBytes:c.indices.data() length:g.ic * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    return g;
}
int main(int argc, const char** argv) {
@autoreleasepool {
    std::string libPath, outDir; uint32_t seed = 42u;
    float tile_m = 0.90f, h_min = -12.0f, h_max = 8.0f, wet = 0.0f, wear = 0.25f, moss = 0.0f, dust = 0.15f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--metallib") libPath = argv[i + 1]; else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]); else if (a == "--tile-m") tile_m = std::stof(argv[i + 1]);
        else if (a == "--h-min-mm") h_min = std::stof(argv[i + 1]); else if (a == "--h-max-mm") h_max = std::stof(argv[i + 1]);
        else if (a == "--wetness") wet = std::stof(argv[i + 1]); else if (a == "--wear") wear = std::stof(argv[i + 1]);
        else if (a == "--moss") moss = std::stof(argv[i + 1]); else if (a == "--dust") dust = std::stof(argv[i + 1]);
    }
    if (libPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (!dev) return 1;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath.c_str()]] error:&err];
    if (!lib) return 1;
    auto mkC = [&](NSString* n) { id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err]; if (!p) std::exit(1); return p; };
    auto mkR = [&](NSString* vs, NSString* fs, bool col) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new]; d.vertexFunction = [lib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [lib newFunctionWithName:fs]; if (col) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err]; if (!p) std::exit(1); return p;
    };
    id<MTLComputePipelineState> psoBake = mkC(@"cs_bake_material_2048"), psoDisp = mkC(@"cs_displace_mesh");
    id<MTLRenderPipelineState> psoShadow = mkR(@"vs_shadow", nil, false), psoArena = mkR(@"vs_arena", @"fs_arena", true), psoSky = mkR(@"vs_sky", @"fs_sky", true);
    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new]; ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds]; ds.depthWriteEnabled = NO; id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];
    MTLSamplerDescriptor* asd = [MTLSamplerDescriptor new]; asd.minFilter = asd.magFilter = MTLSamplerMinMagFilterLinear; asd.mipFilter = MTLSamplerMipFilterLinear; asd.maxAnisotropy = 8; asd.sAddressMode = asd.tAddressMode = MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> aniso = [dev newSamplerStateWithDescriptor:asd];
    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new]; ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest; ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> sSamp = [dev newSamplerStateWithDescriptor:ssd]; id<MTLCommandQueue> q = [dev newCommandQueue];
    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool m, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:m];
        if (m) td.mipmapLevelCount = kCacheMipCount; td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> colTex = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> depTex = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> shdTex = mkT(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> cAlb = mkT(MTLPixelFormatRGBA16Float, kCacheTexSize, kCacheTexSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> cSg  = mkT(MTLPixelFormatRGBA16Float, kCacheTexSize, kCacheTexSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> cH   = mkT(MTLPixelFormatR16Float, kCacheTexSize, kCacheTexSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    float h_span_mm = std::max(h_max - h_min, 0.5f), h_min_m = h_min * 0.001f, h_span_m = h_span_mm * 0.001f;
    double bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        BenchBakeParams bp = { seed, kCacheTexSize, tile_m, h_min, 1.0f / h_span_mm, wet, wear, moss, dust, 0, 0, 0 };
        [ce setComputePipelineState:psoBake]; [ce setBytes:&bp length:sizeof(bp) atIndex:0];
        [ce setTexture:cAlb atIndex:0]; [ce setTexture:cSg atIndex:1]; [ce setTexture:cH atIndex:2];
        [ce dispatchThreads:MTLSizeMake(kCacheTexSize, kCacheTexSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder]; [be generateMipmapsForTexture:cAlb]; [be generateMipmapsForTexture:cSg]; [be generateMipmapsForTexture:cH]; [be endEncoding];
        [cb commit]; [cb waitUntilCompleted]; bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    GpuMesh floorM = upload_mesh(dev, build_arena_floor()), sceneM = upload_mesh(dev, build_arena_scene(1)), benchM = upload_mesh(dev, make_grid_plane(1.60f, 0.90f, 64, 36, false));
    auto disp = [&](id<MTLCommandBuffer> cb, const GpuMesh& gm, float sc) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; DisplaceParams dp = { gm.vc, 0u, seed, 1u, sc, tile_m, h_min_m, h_span_m };
        [e setComputePipelineState:psoDisp]; [e setBytes:&dp length:sizeof(dp) atIndex:1]; [e setBuffer:gm.src offset:0 atIndex:2]; [e setBuffer:gm.dst offset:0 atIndex:3];
        [e setTexture:cH atIndex:3]; [e setSamplerState:aniso atIndex:0]; [e dispatchThreads:MTLSizeMake(gm.vc, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [e endEncoding];
    };
    { id<MTLCommandBuffer> cb = [q commandBuffer]; disp(cb, floorM, 0.0f); disp(cb, sceneM, 1.0f); disp(cb, benchM, 1.0f); [cb commit]; [cb waitUntilCompleted]; }
    auto render = [&](const GpuMesh& gm, const ArenaUniforms& uni, bool doShd, bool doFlr, const ArenaUniforms* skyU) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (doShd) {
            MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor]; sp.depthAttachment.texture = shdTex; sp.depthAttachment.loadAction = MTLLoadActionClear; sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:sp]; [e setRenderPipelineState:psoShadow]; [e setDepthStencilState:dsOn]; [e setFrontFacingWinding:MTLWindingCounterClockwise]; [e setCullMode:MTLCullModeBack];
            [e setVertexBytes:&uni length:sizeof(uni) atIndex:5]; [e setVertexBuffer:gm.dst offset:0 atIndex:6]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.ic indexType:MTLIndexTypeUInt32 indexBuffer:gm.idx indexBufferOffset:0]; [e endEncoding];
        }
        {
            MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor]; mp.colorAttachments[0].texture = colTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear; mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.28, 0.44, 1.0);
            mp.depthAttachment.texture = depTex; mp.depthAttachment.loadAction = MTLLoadActionClear; mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:mp]; [e setRenderPipelineState:psoArena]; [e setDepthStencilState:dsOn]; [e setFrontFacingWinding:MTLWindingCounterClockwise]; [e setCullMode:MTLCullModeBack];
            [e setFragmentTexture:cAlb atIndex:4]; [e setFragmentTexture:cSg atIndex:5]; [e setFragmentTexture:cH atIndex:6]; [e setFragmentTexture:shdTex atIndex:7]; [e setFragmentSamplerState:aniso atIndex:1]; [e setFragmentSamplerState:sSamp atIndex:2];
            [e setVertexBytes:&uni length:sizeof(uni) atIndex:7]; [e setVertexBuffer:gm.dst offset:0 atIndex:8]; [e setFragmentBytes:&uni length:sizeof(uni) atIndex:9]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.ic indexType:MTLIndexTypeUInt32 indexBuffer:gm.idx indexBufferOffset:0];
            if (doFlr) { ArenaUniforms uf = uni; uf.flags.z = 1u; [e setVertexBytes:&uf length:sizeof(uf) atIndex:7]; [e setVertexBuffer:floorM.dst offset:0 atIndex:8]; [e setFragmentBytes:&uf length:sizeof(uf) atIndex:9]; [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:floorM.ic indexType:MTLIndexTypeUInt32 indexBuffer:floorM.idx indexBufferOffset:0]; }
            if (skyU) { [e setRenderPipelineState:psoSky]; [e setDepthStencilState:dsOff]; [e setCullMode:MTLCullModeNone]; [e setFragmentBytes:skyU length:sizeof(ArenaUniforms) atIndex:4]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
            [e endEncoding];
        }
        [cb commit]; [cb waitUntilCompleted]; return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };
    simd::float3 L = simd::normalize(f3(0.62f, 0.56f, 0.54f));
    const std::vector<CameraPreset> cams = { { "closeup", f3(0.08f,0.38f,0.88f), f3(-0.02f,0.25f,0.44f), 34.0f }, { "grazing_15", f3(1.48f,0.24f,0.62f), f3(-0.15f,0.24f,0.05f), 38.0f }, { "oblique_45", f3(1.28f,0.78f,1.32f), f3(0.00f,0.34f,-0.02f), 42.0f }, { "silhouette_edge", f3(-1.08f,0.40f,0.65f), f3(-0.62f,0.30f,-0.04f), 34.0f } };
    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4);
    for (const auto& c : cams) {
        ArenaUniforms u = makeUniforms(c.eye, c.target, c.fov_deg, L, 0u, 5u, false, false, true); u.disp_cfg = simd::make_float4(h_span_m, tile_m, 0.0f, 0.0f);
        ArenaUniforms su = makeSkyUniforms(c.eye, c.target, c.fov_deg, L); render(sceneM, u, true, true, &su);
        [colTex getBytes:rgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0]; save_rgba_png(outDir + "/" + c.name + ".png", rgba.data(), kWidth, kHeight);
    }
    ArenaUniforms bu = makeUniforms(f3(0.52f,0.16f,0.92f), f3(0,0,0), 45.0f, L, 0u, 5u, false, false, false, mat_scale(f3(1.600f,1.400f,1.0f))); bu.disp_cfg = simd::make_float4(h_span_m, tile_m, 0.0f, 0.0f);
    for (int w = 0; w < 6; ++w) render(benchM, bu, false, false, nullptr);
    std::vector<double> ts; ts.reserve(25); for (int f = 0; f < 25; ++f) ts.push_back(render(benchM, bu, false, false, nullptr));
    double avg = std::accumulate(ts.begin(), ts.end(), 0.0) / (double)ts.size(), p95 = percentile(ts, 95.0), mx = *std::max_element(ts.begin(), ts.end());
    std::ofstream(outDir + "/gpu_metrics.json") << std::fixed << std::setprecision(4) << "{\"gpu_device\":\"" << dev.name.UTF8String << "\",\"resolution\":\"1920x1080\",\"bake_ms\":" << bake_ms << ",\"gpu_avg_ms\":" << avg << ",\"gpu_p95_ms\":" << p95 << ",\"gpu_max_ms\":" << mx << "}\n";
}
return 0;
}
"""

BENCH_SLANG_TEMPLATE = r"""
#include "{material_slang_path}"
static const float ARENA_PI = 3.14159265358979323846f;
struct ArenaUniforms { float4x4 view_proj, light_view_proj, model; float4 camera_pos, light_dir, light_color; uint4 config, flags; float4 disp_cfg; };
struct VertexIn { float4 pos_u, norm_v, tang_sign; };
struct DisplacedVertex { float4 pos_u, norm_v, tang_sign, base_pos_h; };
struct VSOut { float4 clip_pos : SV_Position; float3 world_pos : TEXCOORD0; float3 base_pos : TEXCOORD1; float3 world_n : TEXCOORD2; float3 world_t : TEXCOORD3; float3 world_b : TEXCOORD4; float2 uv_m : TEXCOORD5; float4 light_clip : TEXCOORD6; };
struct SkyVSOut { float4 clip_pos : SV_Position; float2 ndc : TEXCOORD0; };
struct BenchBakeParams { uint seed, tex_size; float tile_m, h_min_mm, inv_span_mm, wetness, wear, moss_cover, dust; uint _p0, _p1, _p2; };
struct DisplaceParams { uint vertex_count, material_id, seed, use_cache_tex; float disp_scale, tile_m, h_min, h_span; };
float3 arena_sky_tr(float y_up, float k) { float el = max(y_up, 0.0f) * 800.0f, am = 1601.0f / (sqrt(el * el + 1601.0f) + el); return exp(-am * ((float3(0.046f, 0.108f, 0.265f) + 0.01035f) * k + float3(0.03f, 0.035f, 0.002f))); }
float3 arena_sky_eval(float3 d, float3 sd) {
    float y = d.y, cg = clamp(dot(d, sd), -1.0f, 1.0f), day = smoothstep(-0.12f, 0.0f, sd.y), mie = 0.00945f, hg = max(1.5776f - 1.52f * cg, 1e-4f);
    float3 ray = float3(0.046f, 0.108f, 0.265f), sc = ray * (0.0597f * (1.0f + cg * cg)) + mie * 0.0337f / (hg * sqrt(hg)), ext = ray + mie * 1.1f;
    float yp = saturate(y), k = 1.0f - yp; float3 dusk = arena_sky_tr(sd.y, 0.15f), ts = arena_sky_tr(sd.y, k * k * k * k) + 0.2f * dusk, c = (sc / ext) * (1.0f - arena_sky_tr(y, 1.0f)) * ts * (4.6f * day), st = dusk * dusk * dusk;
    if (y >= 0.0f) { float zen = sqrt(yp), anti = 0.55f + 0.45f * saturate(0.5f - 0.5f * cg), cgp = saturate(cg), p = cgp * cgp; p *= p; p *= p; p *= p; p *= p; return c + lerp(float3(0.46f,0.66f,0.96f), float3(0.24f,0.48f,0.96f), zen) * (day * 0.28f * anti * (0.35f + 0.65f * zen)) + st * ((p * 0.32f + p * p * p * 0.80f + smoothstep(0.99978f, 0.99993f, cgp) * 2.4f) * saturate(y * 25.0f) * 0.483f * day); }
    return lerp(c, float3(0.36f, 0.29f, 0.22f) * (st * 0.32f + float3(0.08f, 0.11f, 0.17f)) * day, sqrt(saturate(-y)));
}
float3 arena_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f,0.0784f,0.0792f)), dot(c, float3(0.0423f,0.8785f,0.0792f)), dot(c, float3(0.0424f,0.0784f,0.8791f)));
    float3 v = saturate((log(max(x, float3(1e-10f))) * 1.442695f + 12.47393f) / 16.5f), v2 = v * v, v4 = v2 * v2;
    float3 q = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
    float3 o = pow(saturate(float3(dot(q, float3(1.1969f,-0.0980f,-0.0990f)), dot(q, float3(-0.0529f,1.1519f,-0.0990f)), dot(q, float3(-0.0530f,-0.0980f,1.1511f)))), float3(1.16f));
    float l = dot(o, float3(0.2126f,0.7152f,0.0722f)); return saturate(float3(l) + (o - float3(l)) * 1.12f);
}
float3 eval_ibl(float3 N, float3 V, float3 sd, float3 alb, float r, float met, float amb, float ao) {
    float3 R = reflect(-V, N);
    float3 ed = lerp(float3(0.32f,0.25f,0.18f), float3(0.30f,0.48f,0.78f), saturate(N.y * 0.5f + 0.5f));
    float3 sky_r = arena_sky_eval(R, sd), env_r = lerp(float3(0.30f,0.25f,0.20f), float3(0.42f,0.60f,0.92f), saturate(R.y * 0.5f + 0.5f));
    float3 es = lerp(sky_r * (1.0f - r * 0.72f), lerp(sky_r, env_r, r * r * 0.55f) * (1.0f - r * 0.32f) * 1.35f, met);
    float NV = max(dot(N, V), 0.05f);
    float3 F0 = lerp(float3(0.04f), alb, met), F = F0 + (max(float3(1.0f - r), F0) - F0) * pow(1.0f - NV, 5.0f);
    float spec_ao = lerp(ao, saturate(pow(NV + ao, exp2(-16.0f * r - 1.0f)) - 1.0f + ao), met);
    return ((1.0f - F) * (1.0f - met) * alb * ed * ao + F * es * spec_ao) * amb;
}
float sample_shadow_pcf(Texture2D<float> sm, SamplerState ss, float4 lc) {
    float3 p = lc.xyz / max(lc.w, 1e-5f); float2 uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    if (uv.x < 0.01f || uv.x > 0.99f || uv.y < 0.01f || uv.y > 0.99f || p.z < 0.0f || p.z > 1.0f) return 1.0f;
    float vis = 0.0f; for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) vis += (p.z - 0.001f <= sm.SampleLevel(ss, uv + float2(float(x), float(y)) * (1.0f / 2048.0f), 0.0f)) ? 1.0f : 0.0f;
    return vis * (1.0f / 9.0f);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_bake_material_2048(uint3 tid : SV_DispatchThreadID, ConstantBuffer<BenchBakeParams> p, RWTexture2D<float4> out_alb, RWTexture2D<float4> out_sg, RWTexture2D<float> out_h) {
    if (tid.x >= p.tex_size || tid.y >= p.tex_size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(p.tex_size); MaterialEcoTraits eco = { p.wetness, p.wear, p.moss_cover, p.dust, p.tile_m, p.seed };
    MaterialEvalOut m = mk_clamp_pbr({entry_func}(uv, eco)); float du = 1.0f / float(p.tex_size), step_m = 2.0f * du * max(p.tile_m, 1e-4f);
    float hpx = mk_finite_safe({entry_func}(frac(uv + float2(du, 0.0f)), eco).height_mm, m.height_mm), hmx = mk_finite_safe({entry_func}(frac(uv + float2(1.0f - du, 0.0f)), eco).height_mm, m.height_mm);
    float hpy = mk_finite_safe({entry_func}(frac(uv + float2(0.0f, du)), eco).height_mm, m.height_mm), hmy = mk_finite_safe({entry_func}(frac(uv + float2(0.0f, 1.0f - du)), eco).height_mm, m.height_mm);
    out_alb[tid.xy] = float4(m.albedo, m.roughness); out_h[tid.xy] = saturate((m.height_mm - p.h_min_mm) * p.inv_span_mm);
    out_sg[tid.xy] = float4(clamp(((hpx - hmx) * 0.001f) / step_m, -12.0f, 12.0f), clamp(((hpy - hmy) * 0.001f) / step_m, -12.0f, 12.0f), saturate(m.metallic), saturate(m.ao * (1.0f - m.cavity * 0.35f)));
}
[shader("compute")] [numthreads(64, 1, 1)]
void cs_displace_mesh(uint3 tid : SV_DispatchThreadID, ConstantBuffer<DisplaceParams> p, StructuredBuffer<VertexIn> src, RWStructuredBuffer<DisplacedVertex> dst, Texture2D<float> htex, SamplerState samp) {
    uint i = tid.x; if (i >= p.vertex_count) return;
    VertexIn v = src[i]; float3 pos = v.pos_u.xyz, n = normalize(v.norm_v.xyz);
    float h = (p.disp_scale > 1e-6f) ? (p.h_min + htex.SampleLevel(samp, float2(v.pos_u.w, v.norm_v.w) / max(p.tile_m, 1e-4f), 2.0f) * p.h_span) * p.disp_scale : 0.0f;
    DisplacedVertex o = { float4(pos + n * h, v.pos_u.w), v.norm_v, v.tang_sign, float4(pos, h) }; dst[i] = o;
}
[shader("vertex")] SkyVSOut vs_sky(uint vid : SV_VertexID) { float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f); SkyVSOut o = { float4(pos, 1.0f, 1.0f), pos }; return o; }
[shader("fragment")] float4 fs_sky(SkyVSOut inp, ConstantBuffer<ArenaUniforms> u) : SV_Target0 { return float4(arena_agx(arena_sky_eval(normalize(u.model[2].xyz + u.model[0].xyz * (inp.ndc.x * u.disp_cfg.z * u.disp_cfg.w) + u.model[1].xyz * (inp.ndc.y * u.disp_cfg.w)), normalize(u.light_dir.xyz)) * u.camera_pos.w), 1.0f); }
[shader("vertex")] float4 vs_shadow(uint vid : SV_VertexID, ConstantBuffer<ArenaUniforms> u, StructuredBuffer<DisplacedVertex> verts) : SV_Position { return mul(u.light_view_proj, mul(u.model, float4(verts[vid].pos_u.xyz, 1.0f))); }
[shader("vertex")] VSOut vs_arena(uint vid : SV_VertexID, ConstantBuffer<ArenaUniforms> u, StructuredBuffer<DisplacedVertex> verts) {
    DisplacedVertex v = verts[vid]; float4 wp = mul(u.model, float4(v.pos_u.xyz, 1.0f)); float3x3 m3 = (float3x3)u.model;
    float3 wn = normalize(mul(m3, v.norm_v.xyz)), wt = normalize(mul(m3, v.tang_sign.xyz));
    VSOut o = { mul(u.view_proj, wp), wp.xyz, v.base_pos_h.xyz, wn, wt, normalize(cross(wn, wt) * v.tang_sign.w), float2(v.pos_u.w, v.norm_v.w), mul(u.light_view_proj, wp) }; return o;
}
[shader("fragment")]
float4 fs_arena(VSOut inp, ConstantBuffer<ArenaUniforms> u, Texture2D<float4> c_alb, Texture2D<float4> c_sg, Texture2D<float> c_h, Texture2D<float> smap, SamplerState asamp, SamplerState ssamp) : SV_Target0 {
    float3 Ng = normalize(inp.world_n), Tg = normalize(inp.world_t - dot(inp.world_t, Ng) * Ng), Bg = normalize(cross(Ng, Tg)), V = normalize(u.camera_pos.xyz - inp.world_pos), L = normalize(u.light_dir.xyz);
    if (u.flags.z != 0u) { float vis = (u.flags.y != 0u) ? sample_shadow_pcf(smap, ssamp, inp.light_clip) : 1.0f; float3 fa = float3(0.24f,0.23f,0.21f); return float4(arena_agx(((fa * (1.0f / ARENA_PI)) * u.light_color.rgb * (u.light_dir.w * saturate(dot(Ng, L)) * vis) + eval_ibl(Ng, V, L, fa, 0.88f, 0.0f, u.light_color.w, 1.0f)) * u.camera_pos.w), 1.0f); }
    float h_span = max(u.disp_cfg.x, 1e-4f), tile_m = max(u.disp_cfg.y, 0.1f);
    float3 vts = normalize(float3(dot(V, Tg), dot(V, Bg), max(dot(V, Ng), 1e-4f))), lts = normalize(float3(dot(L, Tg), dot(L, Bg), dot(L, Ng)));
    float2 uv01 = inp.uv_m / tile_m, dux = ddx(uv01), duy = ddy(uv01), cur_uv = uv01, ratio = vts.xy / max(vts.z, 0.08f);
    float ign = frac(52.9829189f * frac(dot(inp.clip_pos.xy, float2(0.06711056f, 0.00583715f)))), gw = smoothstep(0.06f, 0.24f, vts.z);
    if (length(ratio) > 3.2f) ratio *= (3.2f / length(ratio));
    float cur_h = c_h.SampleGrad(asamp, cur_uv, dux, duy);
    if (gw > 0.01f) {
        float ls = 0.1f, ld = ign * 0.05f; float2 duv = ratio * ((h_span * 0.65f / tile_m) * gw) * ls; cur_uv -= duv * (ign * 0.5f); cur_h = c_h.SampleGrad(asamp, cur_uv, dux, duy);
        float sd = 1.0f - cur_h, pld = 0.0f, psd = sd; float2 puv = cur_uv; uint st = 0u;
        [loop] while (ld < sd && st < 10u) { pld = ld; psd = sd; puv = cur_uv; cur_uv -= duv; ld += ls; cur_h = c_h.SampleGrad(asamp, cur_uv, dux, duy); sd = 1.0f - cur_h; st += 1u; }
        float lt = pld, ht = ld, lsd = psd, hsd = sd; float2 luv = puv, huv = cur_uv;
        if (st > 0u && ld >= sd) for (uint b = 0u; b < 3u; ++b) { float mt = 0.5f * (lt + ht); float2 muv = 0.5f * (luv + huv); float msd = 1.0f - c_h.SampleGrad(asamp, muv, dux, duy); if (mt < msd) { lt = mt; lsd = msd; luv = muv; } else { ht = mt; hsd = msd; huv = muv; } }
        float den = (lsd - lt) - (hsd - ht), w = (den > 1e-5f) ? saturate((lsd - lt) / den) : 0.5f; cur_uv = lerp(luv, huv, w); cur_h = saturate(1.0f - lerp(lt, ht, w));
    }
    float lvis = 1.0f;
    if (lts.z > 0.04f) {
        float rem = 1.0f - cur_h - 0.018f;
        if (rem > 0.01f) { float2 lr = lts.xy / max(lts.z, 0.12f); if (length(lr) > 4.5f) lr *= (4.5f / length(lr)); float2 sp = lr * ((h_span / tile_m) * rem); float mo = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { float t = (float(s) + 0.35f + 0.65f * ign) * 0.125f, sh = c_h.SampleGrad(asamp, cur_uv + sp * t, dux, duy), rh = cur_h + 0.018f + rem * t; if (sh > rh) mo = max(mo, (sh - rh) * (1.0f - t * 0.72f) * 3.4f); }
            lvis = saturate(1.0f - mo); }
    } else lvis = 0.0f;
    float4 ar = c_alb.SampleGrad(asamp, cur_uv, dux, duy), sg = c_sg.SampleGrad(asamp, cur_uv, dux, duy);
    float3 Nraw = Ng - (Tg * sg.x + Bg * sg.y), Ns = (dot(Nraw, Nraw) > 1e-10f) ? (Nraw * rsqrt(dot(Nraw, Nraw))) : Ng;
    if (dot(Ns, V) < 0.02f) Ns = normalize(lerp(Ns, Ng, 0.5f));
    float3 dnx = ddx(Ns), dny = ddy(Ns), H = normalize(V + L);
    float rough = sqrt(saturate(ar.a * ar.a + min(0.35f * (dot(dnx, dnx) + dot(dny, dny)), 0.22f)));
    float vis = ((u.flags.y != 0u) ? sample_shadow_pcf(smap, ssamp, inp.light_clip) : 1.0f) * lvis;
    float NL = saturate(dot(Ns, L)), NV = max(dot(Ns, V), 0.05f), NH = saturate(dot(Ns, H)), VH = saturate(dot(V, H)), a = max(rough * rough, 0.002f), a2 = a * a, d = (NH * NH) * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(ARENA_PI * d * d, 1e-6f), Vis = 0.5f / max(NL * sqrt(NV * NV * (1.0f - a2) + a2) + NV * sqrt(NL * NL * (1.0f - a2) + a2), 1e-5f);
    float met = saturate(sg.z);
    float3 F0 = lerp(float3(0.04f), ar.rgb, met), F = F0 + (float3(1.0f) - F0) * pow(saturate(1.0f - VH), 5.0f);
    float3 dir = ((1.0f - F) * (1.0f - met) * ar.rgb * (1.0f / ARENA_PI) + D * Vis * F) * u.light_color.rgb * (u.light_dir.w * NL * vis);
    return float4(arena_agx((dir + eval_ibl(Ns, V, L, ar.rgb, rough, met, u.light_color.w, sg.w)) * u.camera_pos.w), 1.0f);
}
"""


def _load_analyze_ref_module() -> Any:
    mod_path = REPO_ROOT / "tools" / "shader_agent" / "analyze_ref.py"
    spec = importlib.util.spec_from_file_location("bob_analyze_ref", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load analyze_ref module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect_voronoi_crack_mud_slop_grid(luma_grid: list[list[float]]) -> dict[str, Any]:
    """Detect dark polygonal Voronoi crack networks with uniform width on organic materials."""
    n = len(luma_grid)
    if n < 16 or any(len(row) != n for row in luma_grid):
        raise ValueError(f"luma_grid must be square >= 16x16, got {n}")
    sat = [[0.0] * (n + 1) for _ in range(n + 1)]
    for y in range(n):
        acc = 0.0
        for x in range(n):
            acc += luma_grid[y][x]
            sat[y + 1][x + 1] = sat[y][x + 1] + acc
    r = max(3, n // 24)
    residuals = [[luma_grid[y][x] - (sat[min(n, y + r + 1)][min(n, x + r + 1)] - sat[max(0, y - r)][min(n, x + r + 1)] - sat[min(n, y + r + 1)][max(0, x - r)] + sat[max(0, y - r)][max(0, x - r)]) / float((min(n, y + r + 1) - max(0, y - r)) * (min(n, x + r + 1) - max(0, x - r))) for x in range(n)] for y in range(n)]
    n_pix = float(n * n)
    res_mean = sum(v for row in residuals for v in row) / n_pix
    m2 = sum((v - res_mean) ** 2 for row in residuals for v in row)
    m3 = sum((v - res_mean) ** 3 for row in residuals for v in row)
    res_std = math.sqrt(m2 / n_pix)
    res_skew = (m3 / n_pix) / max(res_std ** 3, 1e-12)
    thresh = max(0.022, 0.85 * res_std)
    mask = [[residuals[y][x] < -thresh for x in range(n)] for y in range(n)]
    crack_count = sum(b for row in mask for b in row)

    run_h, run_v = [[0] * n for _ in range(n)], [[0] * n for _ in range(n)]
    for y in range(n):
        x = 0
        while x < n:
            if not mask[y][x]:
                x += 1; continue
            x0 = x
            while x < n and mask[y][x]: x += 1
            for k in range(x0, x): run_h[y][k] = x - x0
    for x in range(n):
        y = 0
        while y < n:
            if not mask[y][x]:
                y += 1; continue
            y0 = y
            while y < n and mask[y][x]: y += 1
            for k in range(y0, y): run_v[k][x] = y - y0

    max_w = max(4, n // 24)
    widths = [min(run_h[y][x], run_v[y][x]) for y in range(n) for x in range(n) if mask[y][x]]
    thin_count = sum(1 for w in widths if w <= max_w)
    h_thin = sum(1 for y in range(n) for x in range(n) if mask[y][x] and run_h[y][x] <= max_w)
    v_thin = sum(1 for y in range(n) for x in range(n) if mask[y][x] and run_v[y][x] <= max_w)
    mean_w = (sum(widths) / len(widths)) if widths else 0.0
    std_w = math.sqrt(sum((w - mean_w) ** 2 for w in widths) / len(widths)) if widths else 0.0
    width_uniformity = max(0.0, 1.0 - (std_w / max(mean_w, 1e-6))) if widths else 0.0
    thin_frac, crack_isotropy = thin_count / n_pix, min(h_thin, v_thin) / max(h_thin, v_thin, 1)
    is_slop = res_std >= 0.015 and res_skew <= -0.58 and thin_frac >= 0.035 and width_uniformity >= 0.25 and crack_isotropy >= 0.40
    return {
        "voronoi_crack_mud_slop": bool(is_slop), "res_std": round(res_std, 5), "res_skew": round(res_skew, 4),
        "crack_frac": round(crack_count / n_pix, 4), "thin_crack_frac": round(thin_frac, 4),
        "mean_trench_width_px": round(mean_w, 3), "width_uniformity": round(width_uniformity, 4), "crack_isotropy": round(crack_isotropy, 4),
    }


def detect_voronoi_crack_mud_slop(image_path: Path, size: int = 128) -> dict[str, Any]:
    ar = _load_analyze_ref_module()
    w, h, rgb = ar._load_image_rgb_resized(Path(image_path), size)
    grid = [[(0.2126 * rgb[(y * w + x) * 3] + 0.7152 * rgb[(y * w + x) * 3 + 1] + 0.0722 * rgb[(y * w + x) * 3 + 2]) / 255.0 for x in range(w)] for y in range(h)]
    return detect_voronoi_crack_mud_slop_grid(grid)


def ensure_arena_host() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(ARENA_HOST_MM.encode("utf-8"))
    for hdr in ("arena_geom.hpp", "arena_image.hpp"):
        if (ARENA_DIR / hdr).is_file():
            h.update((ARENA_DIR / hdr).read_bytes())
    want = h.hexdigest()
    if HOST_BIN.is_file() and HOST_HASH_FILE.is_file() and HOST_HASH_FILE.read_text(encoding="utf-8").strip() == want:
        return False
    HOST_SRC.write_text(ARENA_HOST_MM, encoding="utf-8")
    tmp = CACHE_DIR / f"arena_host.tmp.{os.getpid()}"
    cmd = ["clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra", "-I", str(ARENA_DIR), str(HOST_SRC),
           "-framework", "Metal", "-framework", "Foundation", "-framework", "CoreGraphics", "-framework", "ImageIO", "-framework", "UniformTypeIdentifiers", "-o", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile Metal arena_host:\n{r.stderr}")
    tmp.replace(HOST_BIN)
    HOST_HASH_FILE.write_text(want + "\n", encoding="utf-8")
    return True


def compile_material_metallib(slang_path: Path, entry_func: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    w_slang, m_path, a_path, lib_path = out_dir / "_bench_shader.slang", out_dir / "_bench_shader.metal", out_dir / "_bench_shader.air", out_dir / "_bench_shader.metallib"
    w_slang.write_text(BENCH_SLANG_TEMPLATE.replace("{material_slang_path}", str(slang_path.resolve())).replace("{entry_func}", entry_func), encoding="utf-8")
    slangc = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")
    for cmd in (
        [slangc, str(w_slang), "-I", str(SCRIPT_DIR), "-I", str(slang_path.resolve().parent), "-target", "metal", "-o", str(m_path)],
        ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(m_path), "-o", str(a_path)],
        ["xcrun", "-sdk", "macosx", "metallib", str(a_path), "-o", str(lib_path)],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed:\n{r.stderr}\n{r.stdout}")
    return lib_path


def run_vps_judge(image_path: Path, prompt: str) -> tuple[float | None, bool | None]:
    vps_bin = Path.home() / ".local" / "bin" / "vps-visual-judge"
    if not vps_bin.is_file():
        return None, None
    r = subprocess.run([str(vps_bin), "--image", str(image_path), "--domain", "material_pbr", "--prompt", prompt or "photorealistic procedural PBR material closeup", "--deep", "always", "--json"], capture_output=True, text=True)
    if not r.stdout.strip():
        return None, False
    try:
        data = json.loads(r.stdout)
        comp = data.get("composite_0_10")
        return (float(comp) if comp is not None else None), (int(data.get("hard_gate_exit_code", 1)) == 0)
    except json.JSONDecodeError:
        return None, False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob F_v2 Express Material Benchmark & Critic CLI")
    ap.add_argument("--slang", required=True, type=Path); ap.add_argument("--entry", required=True, type=str); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ref", type=Path, default=None); ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--organic", action="store_true"); ap.add_argument("--skip-vps", action="store_true")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tile-m", type=float, default=0.90)
    ap.add_argument("--h-min-mm", type=float, default=-12.0); ap.add_argument("--h-max-mm", type=float, default=8.0)
    ap.add_argument("--wetness", type=float, default=0.0); ap.add_argument("--wear", type=float, default=0.25)
    ap.add_argument("--moss", type=float, default=0.0); ap.add_argument("--dust", type=float, default=0.15)
    args = ap.parse_args(argv)
    if not args.slang.is_file():
        print(json.dumps({"error": f"slang file not found: {args.slang}"}), file=sys.stderr); return 2
    t0 = time.perf_counter(); args.out.mkdir(parents=True, exist_ok=True)
    host_rebuilt = ensure_arena_host()
    t_cmp = time.perf_counter(); lib_path = compile_material_metallib(args.slang, args.entry, args.out); compile_time_s = time.perf_counter() - t_cmp
    r_host = subprocess.run([
        str(HOST_BIN), "--metallib", str(lib_path), "--out", str(args.out), "--seed", str(args.seed), "--tile-m", str(args.tile_m),
        "--h-min-mm", str(args.h_min_mm), "--h-max-mm", str(args.h_max_mm), "--wetness", str(args.wetness), "--wear", str(args.wear), "--moss", str(args.moss), "--dust", str(args.dust),
    ], capture_output=True, text=True)
    if r_host.returncode != 0:
        raise RuntimeError(f"arena_host failed:\n{r_host.stderr}\n{r_host.stdout}")
    gpu = json.loads((args.out / "gpu_metrics.json").read_text(encoding="utf-8"))
    renders = {a: str((args.out / f"{a}.png").resolve()) for a in ("closeup", "grazing_15", "oblique_45", "silhouette_edge")}
    closeup = Path(renders["closeup"])
    ref_dist = _load_analyze_ref_module().compare_profiles(_load_analyze_ref_module().analyze_image(args.ref, size=128), _load_analyze_ref_module().analyze_image(closeup, size=128)) if args.ref else None
    slop_metrics = detect_voronoi_crack_mud_slop(closeup, size=128) if args.organic else None
    slop_flags = ["voronoi_crack_mud_slop"] if (slop_metrics and slop_metrics["voronoi_crack_mud_slop"]) else []
    vps_comp, vps_pass = (None, None) if args.skip_vps else run_vps_judge(closeup, args.prompt)
    print(json.dumps({
        "wall_time_s": round(time.perf_counter() - t0, 3), "compile_time_s": round(compile_time_s, 3),
        "host_rebuilt": host_rebuilt, "bake_ms": gpu["bake_ms"], "gpu_avg_ms": gpu["gpu_avg_ms"],
        "gpu_p95_ms": gpu["gpu_p95_ms"], "vps_composite": vps_comp, "vps_pass": vps_pass,
        "ref_distance": ref_dist, "organic_slop_flags": slop_flags, "organic_slop_metrics": slop_metrics, "renders": renders,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
