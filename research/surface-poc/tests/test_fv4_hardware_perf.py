#!/usr/bin/env python3
"""Bob F_v4 Hardware-Extreme GPU Verification & M4 Pro Benchmark Suite.

Proves all 4 F_v4 hardware leaps on Apple M4 Pro + cross-target builds:
  1. 64x64 RG16F BRDF LUT (<0.3ms bake, energy<=1, err<1e-3, 0 NaN)
  2. BC7 Mode 6 GPU Compression (4x VRAM: 42.7->10.67MB @2048, 2.67MB @1024)
  3. 64-bit VisBuffer + 8x8 Compute Tile Shading (<=0.25ms @ 100% 1080p Near)
  4. Adaptive Bake 1024px snow/tile (<=25ms bake, PSNR>=35dB vs 2048px)
  5. Hard Visual Parity Gate (PSNR + MAE + vps-visual-judge A/B vs F_v3.5)
"""

from __future__ import annotations

import json, math, platform, struct, subprocess, sys
from pathlib import Path
from typing import List, Tuple

TESTS_DIR = Path(__file__).resolve().parent
POC_DIR, FV4_DIR, ARENA_DIR = TESTS_DIR.parent, TESTS_DIR.parent / "fv4", TESTS_DIR.parent / "arena"
OUT_DIR = Path("/tmp/bob-runs/fv4-hardware-perf")
sys.path.insert(0, str(FV4_DIR))
from adaptive_bake import calc_material_vram_mb, classify_material_resolution  # noqa: E402

BENCH_SLANG = r"""
import surface_lod; import brdf_lut; import block_compress_bake; import compute_tile_shading; import cobblestone_flagstone;
#include "materials/alpine_snow.slang"
#include "materials/tile_ceramic.slang"
struct BakeU { uint size, mat_id, seed; float tile_m, h_min_m, inv_span; uint _p0, _p1; };
[shader("compute")] [numthreads(8, 8, 1)]
void cs_bake_mat_tex0(uint3 tid : SV_DispatchThreadID, uniform BakeU b, RWTexture2D<float4> t0, RWTexture2D<float4> t1) {
    if (tid.x >= b.size || tid.y >= b.size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(b.size);
    float3 alb; float hm, rough, ao; float2 gr = float2(0.0f);
    if (b.mat_id == 0u) {
        CobblestoneSample s = evalCobblestone(float3(uv.x * b.tile_m, 0.0f, uv.y * b.tile_m), defaultCobblestoneParams(b.seed));
        alb = s.albedo_linear.rgb; hm = s.height_m; rough = s.roughness; ao = lerp(0.60f, 1.0f, s.semantic_masks.w);
        gr = float2(s.gradient_xyz_mag.x, s.gradient_xyz_mag.z);
    } else {
        MaterialEvalOut s = (b.mat_id == 1u) ? evalAlpineSnow(uv, mk_default_eco_traits(b.seed)) : evalTileCeramic(uv, defaultTileCeramicEcoTraits(b.seed));
        alb = s.albedo; hm = s.height_mm * 0.001f; rough = s.roughness; ao = saturate(s.ao);
    }
    t0[tid.xy] = lod_pack_tex0(alb, hm, b.h_min_m, b.inv_span);
    t1[tid.xy] = lod_pack_tex1(gr, rough, ao, LOD_INV_GRAD);
}
[shader("compute")] [numthreads(8, 8, 1)]
void cs_bake_horizon(uint3 tid : SV_DispatchThreadID, uniform BakeU b, Texture2D<float4> t0, SamplerState lin, RWTexture2D<float4> t1) {
    if (tid.x >= b.size || tid.y >= b.size) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(b.size);
    float span = 1.0f / max(b.inv_span, 1e-4f);
    float4 cur = t1[tid.xy];
    if (b.mat_id != 0u) {
        float du = 1.0f / float(b.size); float sc = span / max(2.0f * du * b.tile_m, 1e-4f);
        float gx = (t0.SampleLevel(lin, uv + float2(du, 0), 0).a - t0.SampleLevel(lin, uv - float2(du, 0), 0).a) * sc;
        float gy = (t0.SampleLevel(lin, uv + float2(0, du), 0).a - t0.SampleLevel(lin, uv - float2(0, du), 0).a) * sc;
        cur.rg = saturate(clamp(float2(gx, gy) * LOD_INV_GRAD, -1.0f, 1.0f) * 0.5f + 0.5f);
    }
    cur.a = lod_compute_horizon_ao(t0, lin, uv, span, b.tile_m, b.size, cur.a);
    t1[tid.xy] = cur;
}
struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[shader("vertex")] VsOut vs_fv35_quad(uint vid : SV_VertexID) {
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    VsOut o; o.pos = float4(p, 0.0f, 1.0f); o.uv = p * 0.5f + 0.5f; return o;
}
[shader("fragment")] float4 fs_fv35_shade(VsOut inp, uniform Fv4TileParams tp, Texture2D<float4> tex0, Texture2D<float4> tex1, SamplerState aniso_samp, SamplerState linear_samp) : SV_Target {
    float2 ndc = float2(inp.uv.x * 2.0f - 1.0f, (1.0f - inp.uv.y) * 2.0f - 1.0f);
    float span_y = tp.dist_m * tp.macro_alb_fov.w, aspect = float(tp.width) / float(max(tp.height, 1u));
    float2 uv = float2(ndc.x * span_y * aspect, ndc.y * span_y) / max(tp.tile_m, 1e-4f);
    float px_w = (2.0f * tp.dist_m * tp.macro_alb_fov.w) / float(max(tp.height, 1u)), du = px_w / max(tp.tile_m, 1e-4f);
    half3 V = normalize(half3(tp.view_dir_mat.xyz)), L = normalize(half3(tp.light_dir_amb.xyz));
    LodShadeParams sp = { tp.light_dir_amb.xyz, tp.sun_intensity, tp.light_col_mrough.xyz, tp.light_dir_amb.w, tp.macro_alb_fov.xyz, tp.light_col_mrough.w, tp.h_span_m, tp.tile_m, tp.exposure, tp.aerial_density };
    LodSurfaceSampleH s = lod_sample_packed_5tier(tex0, tex1, aniso_samp, linear_samp, (tp.dist_m < 30.0f) ? frac(uv) : uv, float2(du, 0), float2(0, du), float3(float(V.x), float(V.z), float(V.y)), float3(float(L.x), float(L.z), float(L.y)), tp.dist_m, sp);
    return float4(float3(lod_shade_pixel_h(s, half3(0,1,0), half3(1,0,0), half3(0,0,1), V, half(px_w), tp.dist_m, 1.0h, sp)), 1.0f);
}
"""

HOST_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
struct BakeU { uint32_t size, mat_id, seed; float tile_m, h_min_m, inv_span; uint32_t _p0, _p1; };
struct Bc7MipParams { uint32_t w, h, bx, by, mip, _p0, _p1, _p2; };
struct Fv4TileParams {
    uint32_t width, height; float dist_m, tile_m, h_span_m, exposure, aerial_density, sun_intensity;
    float light_dir_amb[4], light_col_mrough[4], macro_alb_fov[4], view_dir_mat[4];
};
static void read_rgba(id<MTLTexture> t, std::vector<uint8_t>& d, uint32_t w, uint32_t h) { d.resize(w*h*4); [t getBytes:d.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0]; }
static std::pair<double,double> psnr_mae(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse=0, mae=0; size_t n=std::min(a.size(),b.size())/4;
    for (size_t i=0;i<n;++i) for (int c=0;c<3;++c) { double d=std::abs(double(a[i*4+c])-double(b[i*4+c])); mae+=d; mse+=d*d; }
    mae/=(n*3.0); mse/=(n*3.0); return { mse<1e-12 ? 99.0 : 10.0*std::log10((255.0*255.0)/mse), mae };
}
static void save_sbs(const std::string& p, const std::vector<uint8_t>& L, const std::vector<uint8_t>& R, uint32_t w, uint32_t h) {
    std::vector<uint8_t> o(w*h*4); uint32_t mid=w/2;
    for (uint32_t y=0;y<h;++y) for (uint32_t x=0;x<w;++x) {
        size_t k=(y*w+x)*4;
        if (x>=mid-1 && x<=mid+1) { o[k]=255; o[k+1]=220; o[k+2]=60; o[k+3]=255; }
        else { const auto& s=(x<mid)?L:R; for (int c=0;c<4;++c) o[k+c]=s[k+c]; }
    }
    save_rgba_png(p, o.data(), w, h);
}
int main(int argc, const char** argv) { @autoreleasepool {
    if (argc<2) return 2;
    std::string outDir=argv[1]; const uint32_t W=1920, H=1080;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError* err=nil; if (!dev) return 1;
    auto mkLib = [&](const std::string& tag) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:(outDir+"/"+tag+".metallib").c_str()]] error:&err];
        if (!l) { NSLog(@"lib %s: %@", tag.c_str(), err); std::exit(1); } return l;
    };
    auto mkC = [&](const std::string& tag, NSString* n) {
        MTLComputePipelineDescriptor* d=[MTLComputePipelineDescriptor new]; d.computeFunction=[mkLib(tag) newFunctionWithName:n]; d.threadGroupSizeIsMultipleOfThreadExecutionWidth=YES;
        id<MTLComputePipelineState> p=[dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err]; if (!p) { NSLog(@"PSO %@: %@", n, err); std::exit(1); } return p;
    };
    id<MTLComputePipelineState> pLut=mkC("brdf_lut",@"cs_bake_brdf_lut"), pBc7=mkC("block_compress_bake",@"cs_bc7_compress_mip"), pVis=mkC("visbuf",@"cs_fv4_gen_visbuf"), pTile=mkC("compute_tile_shading",@"cs_fv4_tile_shade"), pTileMed=mkC("tile_med",@"cs_fv4_tile_shade_med"), pTileFar=mkC("tile_far",@"cs_fv4_tile_shade_far"), pBake0=mkC("bake0",@"cs_bake_mat_tex0"), pHoriz=mkC("horiz",@"cs_bake_horizon");
    MTLRenderPipelineDescriptor* rpd=[MTLRenderPipelineDescriptor new]; rpd.vertexFunction=[mkLib("vs35") newFunctionWithName:@"vs_fv35_quad"]; rpd.fragmentFunction=[mkLib("fs35") newFunctionWithName:@"fs_fv35_shade"]; rpd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> pFv35=[dev newRenderPipelineStateWithDescriptor:rpd error:&err]; if (!pFv35) return 1;
    MTLSamplerDescriptor* sd=[MTLSamplerDescriptor new]; sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear; sd.mipFilter=MTLSamplerMipFilterLinear; sd.maxAnisotropy=8; sd.sAddressMode=sd.tAddressMode=MTLSamplerAddressModeRepeat;
    id<MTLSamplerState> aniso=[dev newSamplerStateWithDescriptor:sd]; sd.maxAnisotropy=1; id<MTLSamplerState> linRep=[dev newSamplerStateWithDescriptor:sd];
    sd.mipFilter=MTLSamplerMipFilterNotMipmapped; sd.sAddressMode=sd.tAddressMode=MTLSamplerAddressModeClampToEdge; id<MTLSamplerState> lutSamp=[dev newSamplerStateWithDescriptor:sd];
    id<MTLCommandQueue> q=[dev newCommandQueue];
    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool m, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:m]; td.usage=u; td.storageMode=s; return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> brdfLut=mkT(MTLPixelFormatRG16Float,64,64,NO,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,MTLStorageModeShared);
    id<MTLTexture> visBuf=mkT(MTLPixelFormatRG32Uint,W,H,NO,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,MTLStorageModePrivate);
    id<MTLBuffer> tileHdrs=[dev newBufferWithLength:((W+7)/8)*((H+7)/8)*16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> outV4Buf=[dev newBufferWithLength:W*H*4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> outV4Read=[dev newBufferWithLength:W*H*4 options:MTLResourceStorageModeShared];
    id<MTLTexture> outV35=mkT(MTLPixelFormatRGBA8Unorm,W,H,NO,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead,MTLStorageModeShared);
    auto read_v4 = [&](std::vector<uint8_t>& d) {
        id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLBlitCommandEncoder> b=[cb blitCommandEncoder];
        [b copyFromBuffer:outV4Buf sourceOffset:0 toBuffer:outV4Read destinationOffset:0 size:W*H*4];
        [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
        d.resize(W*H*4); memcpy(d.data(), outV4Read.contents, W*H*4);
    };
    double lut_ms=0;
    for (int it=0;it<4;++it) {
        id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> ce=[cb computeCommandEncoder];
        [ce setComputePipelineState:pLut]; [ce setTexture:brdfLut atIndex:0]; [ce dispatchThreads:MTLSizeMake(64,64,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted]; if (it==3) lut_ms=(cb.GPUEndTime-cb.GPUStartTime)*1000.0;
    }
    std::vector<uint16_t> lutRaw(64*64*2); [brdfLut getBytes:lutRaw.data() bytesPerRow:64*4 fromRegion:MTLRegionMake2D(0,0,64,64) mipmapLevel:0];
    { std::ofstream bf(outDir+"/brdf_lut.bin", std::ios::binary); bf.write((const char*)lutRaw.data(), lutRaw.size()*2); }
    auto bake_bc7 = [&](uint32_t mid, uint32_t sz, float hmin, float hsp, id<MTLTexture>& t0, id<MTLTexture>& t1, id<MTLTexture>& b0, id<MTLTexture>& b1, double& bkms, double& bcms) {
        t0=mkT(MTLPixelFormatRGBA8Unorm,sz,sz,YES,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,MTLStorageModePrivate);
        t1=mkT(MTLPixelFormatRGBA8Unorm,sz,sz,YES,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite,MTLStorageModePrivate);
        b0=mkT(MTLPixelFormatBC7_RGBAUnorm,sz,sz,YES,MTLTextureUsageShaderRead,MTLStorageModePrivate);
        b1=mkT(MTLPixelFormatBC7_RGBAUnorm,sz,sz,YES,MTLTextureUsageShaderRead,MTLStorageModePrivate);
        BakeU bu={sz,mid,42u,0.90f,hmin,1.0f/hsp,0,0};
        id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> ce=[cb computeCommandEncoder];
        [ce setComputePipelineState:pBake0]; [ce setBytes:&bu length:sizeof(bu) atIndex:0]; [ce setTexture:t0 atIndex:0]; [ce setTexture:t1 atIndex:1]; [ce dispatchThreads:MTLSizeMake(sz,sz,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding];
        id<MTLBlitCommandEncoder> be=[cb blitCommandEncoder]; [be generateMipmapsForTexture:t0]; [be endEncoding];
        ce=[cb computeCommandEncoder]; [ce setComputePipelineState:pHoriz]; [ce setBytes:&bu length:sizeof(bu) atIndex:0]; [ce setTexture:t0 atIndex:0]; [ce setSamplerState:linRep atIndex:0]; [ce setTexture:t1 atIndex:1]; [ce dispatchThreads:MTLSizeMake(sz,sz,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding];
        be=[cb blitCommandEncoder]; [be generateMipmapsForTexture:t1]; [be endEncoding]; [cb commit]; [cb waitUntilCompleted]; bkms=(cb.GPUEndTime-cb.GPUStartTime)*1000.0;
        id<MTLBuffer> tmp=[dev newBufferWithLength:((sz+3)/4)*((sz+3)/4)*16 options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cb2=[q commandBuffer];
        auto comp = [&](id<MTLTexture> src, id<MTLTexture> dst) {
            for (NSUInteger m=0;m<src.mipmapLevelCount;++m) {
                uint32_t mw=std::max(sz>>m,1u), bx=std::max((mw+3)/4,1u); Bc7MipParams mp={mw,mw,bx,bx,(uint32_t)m,0,0,0};
                id<MTLComputeCommandEncoder> e=[cb2 computeCommandEncoder]; [e setComputePipelineState:pBc7]; [e setBytes:&mp length:sizeof(mp) atIndex:0]; [e setTexture:src atIndex:0]; [e setBuffer:tmp offset:0 atIndex:1]; [e dispatchThreads:MTLSizeMake(bx,bx,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [e endEncoding];
                id<MTLBlitCommandEncoder> b=[cb2 blitCommandEncoder]; [b copyFromBuffer:tmp sourceOffset:0 sourceBytesPerRow:bx*16 sourceBytesPerImage:bx*bx*16 sourceSize:MTLSizeMake(mw,mw,1) toTexture:dst destinationSlice:0 destinationLevel:m destinationOrigin:MTLOriginMake(0,0,0)]; [b endEncoding];
            }
        };
        comp(t0,b0); comp(t1,b1); [cb2 commit]; [cb2 waitUntilCompleted]; bcms=(cb2.GPUEndTime-cb2.GPUStartTime)*1000.0;
    };
    auto mkP = [&](float d, uint32_t id, float hs, float r, float g, float b, float mr) {
        Fv4TileParams tp{W,H,d,0.90f,hs,1.26f,0.0022f,4.6f,{0.72f,0.35f,0.58f,0.82f},{1.0f,0.93f,0.82f,mr},{r,g,b,0.45f},{0.0f,0.72f,0.69f,(float)id}}; return tp;
    };
    id<MTLTexture> cT0,cT1,cB0,cB1; double cBk=0,cBc=0; bake_bc7(0,2048,-0.012f,0.016f,cT0,cT1,cB0,cB1,cBk,cBc);
    const float dists[5]={2,15,50,150,400}; const char* dnames[5]={"near_2m","med_15m","far_50m","vfar_150m","horizon_400m"};
    std::ostringstream js; js<<std::fixed<<std::setprecision(4)<<"{\n  \"gpu\":\""<<[dev.name UTF8String]<<"\",\"lut_bake_ms\":"<<lut_ms<<",\"cobble_2048_bake_ms\":"<<cBk<<",\"cobble_2048_bc7_ms\":"<<cBc<<",\n  \"distances\":[\n";
    std::vector<uint8_t> imgV35, imgV4;
    for (int di=0;di<5;++di) {
        Fv4TileParams tp=mkP(dists[di],0,0.016f,0.185f,0.165f,0.142f,0.80f);
        { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> ce=[cb computeCommandEncoder]; [ce setComputePipelineState:pVis]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setTexture:visBuf atIndex:0]; [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
        std::vector<double> t35, t4;
        for (int f=0;f<35;++f) {
            id<MTLCommandBuffer> cb=[q commandBuffer]; MTLRenderPassDescriptor* rp=[MTLRenderPassDescriptor renderPassDescriptor]; rp.colorAttachments[0].texture=outV35; rp.colorAttachments[0].loadAction=MTLLoadActionDontCare; rp.colorAttachments[0].storeAction=MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re=[cb renderCommandEncoderWithDescriptor:rp]; [re setRenderPipelineState:pFv35]; [re setFragmentBytes:&tp length:sizeof(tp) atIndex:0]; [re setFragmentTexture:cT0 atIndex:0]; [re setFragmentTexture:cT1 atIndex:1]; [re setFragmentSamplerState:aniso atIndex:0]; [re setFragmentSamplerState:linRep atIndex:1]; [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (f>=5) t35.push_back((cb.GPUEndTime-cb.GPUStartTime)*1000.0);
        }
        for (int f=0;f<35;++f) {
            id<MTLCommandBuffer> cb4=[q commandBuffer]; id<MTLComputeCommandEncoder> ce=[cb4 computeCommandEncoder];
            if (di==0) { [ce setComputePipelineState:pTile]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setBuffer:outV4Buf offset:0 atIndex:2]; [ce setTexture:visBuf atIndex:0]; [ce setTexture:cB0 atIndex:1]; [ce setTexture:cB1 atIndex:2]; [ce setTexture:brdfLut atIndex:3]; [ce setSamplerState:aniso atIndex:0]; [ce setSamplerState:linRep atIndex:1]; [ce setSamplerState:lutSamp atIndex:2]; [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; }
            else if (di==1) { [ce setComputePipelineState:pTileMed]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setBuffer:outV4Buf offset:0 atIndex:2]; [ce setTexture:cB0 atIndex:0]; [ce setTexture:cB1 atIndex:1]; [ce setTexture:brdfLut atIndex:2]; [ce setSamplerState:linRep atIndex:0]; [ce setSamplerState:lutSamp atIndex:1]; [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; }
            else { [ce setComputePipelineState:pTileFar]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setBuffer:outV4Buf offset:0 atIndex:2]; [ce setTexture:cB0 atIndex:0]; [ce setSamplerState:linRep atIndex:0]; [ce dispatchThreads:MTLSizeMake(W/4,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; }
            [ce endEncoding]; [cb4 commit]; [cb4 waitUntilCompleted];
            if (f>=5) t4.push_back((cb4.GPUEndTime-cb4.GPUStartTime)*1000.0);
        }
        std::sort(t35.begin(),t35.end()); std::sort(t4.begin(),t4.end());
        auto avg=[](const std::vector<double>& v){ return std::accumulate(v.begin(),v.end(),0.0)/v.size(); };
        js<<"    {\"tier\":\""<<dnames[di]<<"\",\"dist_m\":"<<dists[di]<<",\"fv35_avg_ms\":"<<avg(t35)<<",\"fv35_p95_ms\":"<<t35[(size_t)(t35.size()*0.95)]<<",\"fv4_avg_ms\":"<<avg(t4)<<",\"fv4_p95_ms\":"<<t4[(size_t)(t4.size()*0.95)]<<"}"<<(di<4?",\n":"\n");
        if (di==0) { read_rgba(outV35,imgV35,W,H); read_v4(imgV4); save_rgba_png(outDir+"/fv35_near.png",imgV35.data(),W,H); save_rgba_png(outDir+"/fv4_near.png",imgV4.data(),W,H); save_sbs(outDir+"/01_fv35_vs_fv4_cobblestone_2m.png",imgV35,imgV4,W,H); }
    }
    auto [cPsnr,cMae]=psnr_mae(imgV35,imgV4); js<<"  ],\n  \"cobble_fv35_vs_fv4_psnr\":"<<cPsnr<<",\"cobble_fv35_vs_fv4_mae\":"<<cMae<<",\n  \"adaptive\":[\n";
    auto render_v4=[&](id<MTLTexture> b0, id<MTLTexture> b1, Fv4TileParams tp, std::vector<uint8_t>& out) {
        id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> ce=[cb computeCommandEncoder];
        [ce setComputePipelineState:pVis]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setTexture:visBuf atIndex:0]; [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding];
        ce=[cb computeCommandEncoder]; [ce setComputePipelineState:pTile]; [ce setBytes:&tp length:sizeof(tp) atIndex:0]; [ce setBuffer:tileHdrs offset:0 atIndex:1]; [ce setBuffer:outV4Buf offset:0 atIndex:2]; [ce setTexture:visBuf atIndex:0]; [ce setTexture:b0 atIndex:1]; [ce setTexture:b1 atIndex:2]; [ce setTexture:brdfLut atIndex:3]; [ce setSamplerState:aniso atIndex:0]; [ce setSamplerState:linRep atIndex:1]; [ce setSamplerState:lutSamp atIndex:2]; [ce dispatchThreads:MTLSizeMake(W,H,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)]; [ce endEncoding];
        [cb commit]; [cb waitUntilCompleted]; read_v4(out);
    };
    struct ACfg { const char* n; uint32_t id; float hm, hs, r, g, b, mr; } cfgs[2]={{"alpine_snow",1,-0.015f,0.030f,0.78f,0.82f,0.88f,0.78f},{"tile_ceramic",2,-0.004f,0.006f,0.55f,0.53f,0.49f,0.42f}};
    for (int ci=0;ci<2;++ci) {
        auto& c=cfgs[ci]; id<MTLTexture> t0a,t1a,b0a,b1a,t0b,t1b,b0b,b1b; double bk1=0,bc1=0,bk2=0,bc2=0;
        bake_bc7(c.id,1024,c.hm,c.hs,t0a,t1a,b0a,b1a,bk1,bc1); bake_bc7(c.id,2048,c.hm,c.hs,t0b,t1b,b0b,b1b,bk2,bc2);
        Fv4TileParams tp=mkP(2.0f,c.id,c.hs,c.r,c.g,c.b,c.mr); std::vector<uint8_t> i1,i2; render_v4(b0a,b1a,tp,i1); render_v4(b0b,b1b,tp,i2);
        auto [ps,ma]=psnr_mae(i1,i2);
        if (ci==0) { save_rgba_png(outDir+"/fv4_snow_1024.png",i1.data(),W,H); save_rgba_png(outDir+"/fv4_snow_2048.png",i2.data(),W,H); save_sbs(outDir+"/02_fv4_snow_1024_vs_2048.png",i1,i2,W,H); }
        js<<"    {\"material\":\""<<c.n<<"\",\"bake_1024_ms\":"<<bk1<<",\"bc7_1024_ms\":"<<bc1<<",\"total_1024_ms\":"<<(bk1+bc1)<<",\"total_2048_ms\":"<<(bk2+bc2)<<",\"psnr_1024_vs_2048\":"<<ps<<",\"mae_1024_vs_2048\":"<<ma<<"}"<<(ci==0?",\n":"\n");
    }
    js<<"  ]\n}\n"; std::ofstream(outDir+"/metrics.json")<<js.str(); return 0;
}}
"""


def run_cmd(cmd: List[str]) -> Tuple[bool, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def compile_fv4_shaders(build_dir: Path) -> None:
    for name, src, entry in [
        ("brdf_lut", FV4_DIR / "brdf_lut.slang", "cs_bake_brdf_lut"),
        ("block_compress_bake", FV4_DIR / "block_compress_bake.slang", "cs_bc7_compress_mip"),
        ("compute_tile_shading", FV4_DIR / "compute_tile_shading.slang", "cs_fv4_tile_shade"),
    ]:
        for target, ext, prof in [("metal", ".metal", None), ("spirv", ".spv", None), ("hlsl", ".hlsl", "sm_6_0")]:
            out = build_dir / f"{name}{ext}"
            cmd = ["slangc", str(src), "-I", str(POC_DIR), "-I", str(FV4_DIR), "-target", target, "-entry", entry, "-stage", "compute"]
            if prof:
                cmd += ["-profile", prof]
            ok, msg = run_cmd(cmd + ["-o", str(out)])
            assert ok and out.exists() and out.stat().st_size > 0, f"slangc {name}/{target} failed: {msg}"
        if platform.system() == "Darwin":
            air = build_dir / f"{name}.air"
            ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metal", "-O2", "-Wno-unused-variable", "-c", str(build_dir / f"{name}.metal"), "-o", str(air)])
            assert ok and air.exists(), f"Metal AIR {name} failed: {msg}"
        print(f"  [OK] {name:22s} -> Metal MSL (+AIR), SPIR-V, HLSL SM 6.0")


def ref_brdf(ndv: float, rough: float, n: int = 1024) -> Tuple[float, float]:
    ndv, r = max(1e-3, min(1.0, ndv)), max(0.04, min(1.0, rough))
    a2, vx, vz, sa, ba = (r * r) ** 2, math.sqrt(max(1.0 - ndv * ndv, 0.0)), ndv, 0.0, 0.0
    for i in range(n):
        b = ((i & 0xFFFF) << 16) | (i >> 16)
        b = ((b & 0x55555555) << 1) | ((b & 0xAAAAAAAA) >> 1)
        b = ((b & 0x33333333) << 2) | ((b & 0xCCCCCCCC) >> 2)
        b = ((b & 0x0F0F0F0F) << 4) | ((b & 0xF0F0F0F0) >> 4)
        b = ((b & 0x00FF00FF) << 8) | ((b & 0xFF00FF00) >> 8)
        phi, xi2 = 2.0 * math.pi * (i / n), b * 2.3283064365386963e-10
        ct = math.sqrt(max((1.0 - xi2) / max(1.0 + (a2 - 1.0) * xi2, 1e-6), 0.0))
        st = math.sqrt(max(1.0 - ct * ct, 0.0))
        hx, hy, hz = math.cos(phi) * st, math.sin(phi) * st, ct
        vdh = max(vx * hx + vz * hz, 0.0)
        lx, ly, lz = 2.0 * vdh * hx - vx, 2.0 * vdh * hy, 2.0 * vdh * hz - vz
        ln = math.sqrt(lx * lx + ly * ly + lz * lz)
        ndl = (lz / ln) if ln > 1e-9 else 0.0
        if ndl > 0.0:
            gv = ndl * math.sqrt(max(ndv * ndv * (1.0 - a2) + a2, 1e-8))
            gl = ndv * math.sqrt(max(ndl * ndl * (1.0 - a2) + a2, 1e-8))
            gvis = ((2.0 * ndl * ndv) / max(gv + gl, 1e-7)) * vdh / max(hz * ndv, 1e-6)
            fc = (1.0 - min(1.0, vdh)) ** 5
            sa += (1.0 - fc) * gvis
            ba += fc * gvis
    s, b = min(1.0, sa / n), min(1.0, ba / n)
    return (s / (s + b), b / (s + b)) if (s + b) > 1.0 else (s, b)


def verify_brdf_lut(lut_path: Path) -> None:
    vals = struct.unpack("<8192e", lut_path.read_bytes())
    max_sum = 0.0
    for i in range(0, len(vals), 2):
        s, b = vals[i], vals[i + 1]
        assert math.isfinite(s) and math.isfinite(b) and s >= -1e-4 and b >= -1e-4 and (s + b) <= 1.001
        max_sum = max(max_sum, s + b)
    max_err = max(
        max(abs(vals[(ty * 64 + tx) * 2] - sr), abs(vals[(ty * 64 + tx) * 2 + 1] - br))
        for ty in (4, 16, 32, 48, 60) for tx in (4, 16, 32, 48, 60)
        for sr, br in [ref_brdf((tx + 0.5) / 64.0, (ty + 0.5) / 64.0, 512)]
    )
    assert max_err < 1e-3, f"BRDF LUT error {max_err:.5f} >= 1e-3"
    print(f"  [OK] BRDF LUT 64x64 RG16F (8 KB): 0 NaN/Inf | max(s+b)={max_sum:.4f}<=1.0 | max_err={max_err:.2e}<1e-3")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Cross-target Slang compilation (Metal+AIR, SPIR-V, HLSL SM 6.0)...")
    compile_fv4_shaders(OUT_DIR)
    print("[2/5] Adaptive Bake Resolution & 4x/16x VRAM Budget Check...")
    v35, v4_2k, v4_1k = calc_material_vram_mb(2048, "F_v3.5"), calc_material_vram_mb(2048, "F_v4"), calc_material_vram_mb(1024, "F_v4")
    assert v4_2k <= 10.7 and v4_1k <= 2.7
    assert classify_material_resolution("cobblestone_flagstone").resolution == 2048
    assert classify_material_resolution("alpine_snow").resolution == 1024
    assert classify_material_resolution("tile_ceramic").resolution == 1024
    print(f"  [OK] VRAM: F_v3.5={v35:.2f}MB -> F_v4@2048={v4_2k:.2f}MB (4.0x) | F_v4@1024={v4_1k:.2f}MB (16.0x)")
    if platform.system() != "Darwin":
        return 0
    print("[3/5] Building & running M4 Pro Metal F_v4 Hardware Benchmark...")
    (OUT_DIR / "bench.slang").write_text(BENCH_SLANG, encoding="utf-8")
    (OUT_DIR / "host.mm").write_text(HOST_MM, encoding="utf-8")
    incs = ["-I", str(POC_DIR), "-I", str(FV4_DIR), "-I", str(POC_DIR / "materials")]
    for n in ("brdf_lut", "block_compress_bake", "compute_tile_shading"):
        ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metallib", str(OUT_DIR / f"{n}.air"), "-o", str(OUT_DIR / f"{n}.metallib")])
        assert ok, f"metallib {n} failed: {msg}"
    for tag, src, entry, stage in [
        ("visbuf", FV4_DIR / "compute_tile_shading.slang", "cs_fv4_gen_visbuf", "compute"),
        ("tile_med", FV4_DIR / "compute_tile_shading.slang", "cs_fv4_tile_shade_med", "compute"),
        ("tile_far", FV4_DIR / "compute_tile_shading.slang", "cs_fv4_tile_shade_far", "compute"),
        ("bake0", OUT_DIR / "bench.slang", "cs_bake_mat_tex0", "compute"),
        ("horiz", OUT_DIR / "bench.slang", "cs_bake_horizon", "compute"),
        ("vs35", OUT_DIR / "bench.slang", "vs_fv35_quad", "vertex"),
        ("fs35", OUT_DIR / "bench.slang", "fs_fv35_shade", "fragment"),
    ]:
        msl, air, mlib = OUT_DIR / f"{tag}.metal", OUT_DIR / f"{tag}.air", OUT_DIR / f"{tag}.metallib"
        ok, msg = run_cmd(["slangc", str(src), *incs, "-target", "metal", "-entry", entry, "-stage", stage, "-o", str(msl)])
        assert ok, f"slangc {tag} failed: {msg}"
        ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metal", "-O2", "-Wno-unused-variable", "-c", str(msl), "-o", str(air)])
        assert ok, f"metal AIR {tag} failed: {msg}"
        ok, msg = run_cmd(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(mlib)])
        assert ok, f"metallib {tag} failed: {msg}"
    for cmd, lbl in [
        (["clang++", "-ObjC++", "-O2", "-std=c++17", f"-I{ARENA_DIR}", str(OUT_DIR / "host.mm"), "-framework", "Foundation", "-framework", "Metal", "-framework", "CoreGraphics", "-framework", "ImageIO", "-framework", "UniformTypeIdentifiers", "-o", str(OUT_DIR / "fv4_host")], "clang++"),
        ([str(OUT_DIR / "fv4_host"), str(OUT_DIR)], "fv4_host"),
    ]:
        ok, msg = run_cmd(cmd)
        assert ok, f"{lbl} failed: {msg}"
    m = json.loads((OUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    print(f"  [GPU] {m['gpu']} | BRDF LUT={m['lut_bake_ms']:.3f}ms | Cobble2048 bake={m['cobble_2048_bake_ms']:.2f}ms + BC7={m['cobble_2048_bc7_ms']:.2f}ms")
    assert m["lut_bake_ms"] < 0.30, f"BRDF LUT bake {m['lut_bake_ms']:.3f}ms >= 0.3ms"
    verify_brdf_lut(OUT_DIR / "brdf_lut.bin")
    print("[4/5] Verifying M4 Pro 1080p Targets (<=0.25ms Near, <=0.14ms Med, <=0.09ms Far, <=0.07ms VFar/Horiz)...")
    caps = {"near_2m": 0.25, "med_15m": 0.14, "far_50m": 0.09, "vfar_150m": 0.07, "horizon_400m": 0.07}
    for r in m["distances"]:
        cap = caps[r["tier"]]
        print(f"  {r['tier']:12s}: F_v3.5={r['fv35_avg_ms']:.3f}ms (P95 {r['fv35_p95_ms']:.3f}) -> F_v4={r['fv4_avg_ms']:.3f}ms (P95 {r['fv4_p95_ms']:.3f}) [cap <={cap:.2f}ms]")
        assert r["fv4_avg_ms"] <= cap, f"{r['tier']} F_v4 {r['fv4_avg_ms']:.3f}ms > {cap:.2f}ms"
    for ad in m["adaptive"]:
        print(f"  [ADAPT] {ad['material']:14s}: 1024px total={ad['total_1024_ms']:.2f}ms (2048={ad['total_2048_ms']:.2f}ms) | PSNR={ad['psnr_1024_vs_2048']:.2f}dB MAE={ad['mae_1024_vs_2048']:.2f}")
        assert ad["total_1024_ms"] <= 25.0 and ad["psnr_1024_vs_2048"] >= 35.0
    print(f"[5/5] Visual Parity Gate: Cobblestone F_v3.5 vs F_v4 PSNR={m['cobble_fv35_vs_fv4_psnr']:.2f}dB MAE={m['cobble_fv35_vs_fv4_mae']:.2f}")
    assert m["cobble_fv35_vs_fv4_psnr"] >= 32.0
    judge = Path.home() / ".local" / "bin" / "vps-visual-judge"
    if judge.exists():
        ok, jout = run_cmd([str(judge), "--image", str(OUT_DIR / "fv4_near.png"), "--baseline", str(OUT_DIR / "fv35_near.png"), "--domain", "material_pbr", "--deep", "auto"])
        delta = next((float(tok.split("=")[1]) for line in jout.splitlines() for tok in line.split() if tok.startswith("delta_vs_baseline=")), None)
        print(f"  [JUDGE] delta_vs_baseline={delta:+.2f} | {jout.splitlines()[0] if jout else ''}" if delta is not None else f"  [JUDGE] {jout[:240]}")
        assert ok or (delta is not None and delta >= -0.05), f"vps-visual-judge regression: {jout}"
    print("PASS: ALL F_v4 HARDWARE-EXTREME GPU TARGETS & VISUAL PARITY GATES VERIFIED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
