// Bob Dense Closed-Canopy Forest AAA PoC — Native Metal 1080p Host & GPU Profiler
// Compiles once into ~/.cache/bob-forest-bench/forest_host. License: MIT / Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
#include "forest_math.hpp"
#include "forest_mesh.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <simd/simd.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string bakeLibPath, renderLibPath, outDir;
    uint32_t seed = 42u;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--bake-lib") bakeLibPath = argv[i + 1];
        else if (a == "--render-lib") renderLibPath = argv[i + 1];
        else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
    }
    if (bakeLibPath.empty() || renderLibPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
        if (!l) { std::cerr << "Failed to load " << p << "\n"; std::exit(1); }
        return l;
    };
    id<MTLLibrary> bakeLib = loadLib(bakeLibPath), renderLib = loadLib(renderLibPath);

    auto mkC = [&](id<MTLLibrary> lib, NSString* n) {
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing compute " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "Compute PSO fail " << n.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    auto mkR = [&](id<MTLLibrary> lib, NSString* vs, NSString* fs, bool hasCol) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [lib newFunctionWithName:fs];
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };

    id<MTLComputePipelineState> psoBakeBark  = mkC(bakeLib, @"cs_bake_bark_atlas");
    id<MTLComputePipelineState> psoBakeFloor = mkC(bakeLib, @"cs_bake_floor_atlas");
    id<MTLComputePipelineState> psoBakeLeaf  = mkC(bakeLib, @"cs_bake_leaf_atlas");
    id<MTLRenderPipelineState>  psoSky       = mkR(renderLib, @"vs_sky", @"fs_sky", true);
    id<MTLRenderPipelineState>  psoGround    = mkR(renderLib, @"vs_ground", @"fs_ground", true);
    id<MTLRenderPipelineState>  psoTrunkShd  = mkR(renderLib, @"vs_trunk_shadow", nil, false);
    id<MTLRenderPipelineState>  psoCanShd    = mkR(renderLib, @"vs_canopy_shadow", @"fs_canopy_shadow", false);
    id<MTLRenderPipelineState>  psoTrunk     = mkR(renderLib, @"vs_tree", @"fs_trunk", true);
    id<MTLRenderPipelineState>  psoCanopy    = mkR(renderLib, @"vs_tree", @"fs_canopy", true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];

    MTLSamplerDescriptor* asd = [MTLSamplerDescriptor new];
    asd.minFilter = asd.magFilter = MTLSamplerMinMagFilterLinear;
    asd.mipFilter = MTLSamplerMipFilterLinear;
    asd.sAddressMode = asd.tAddressMode = MTLSamplerAddressModeRepeat;
    asd.maxAnisotropy = 8;
    id<MTLSamplerState> anisoSamp = [dev newSamplerStateWithDescriptor:asd];

    MTLSamplerDescriptor* csd = [MTLSamplerDescriptor new];
    csd.minFilter = csd.magFilter = MTLSamplerMinMagFilterLinear;
    csd.mipFilter = MTLSamplerMipFilterLinear;
    csd.sAddressMode = csd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> clampSamp = [dev newSamplerStateWithDescriptor:csd];

    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> shdSamp = [dev newSamplerStateWithDescriptor:ssd];

    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip];
        td.usage = u; td.storageMode = s;
        return [dev newTextureWithDescriptor:td];
    };
    MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> colTex   = mkT(MTLPixelFormatRGBA8Unorm,    kWidth,          kHeight,         NO,  MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> depTex   = mkT(MTLPixelFormatDepth32Float,  kWidth,          kHeight,         NO,  MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> shdTex   = mkT(MTLPixelFormatDepth32Float,  kShadowSize,     kShadowSize,     NO,  MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> barkTex0 = mkT(MTLPixelFormatRGBA8Unorm,    kBarkAtlasSize,  kBarkAtlasSize,  YES, rw, MTLStorageModePrivate);
    id<MTLTexture> barkTex1 = mkT(MTLPixelFormatRGBA16Float,   kBarkAtlasSize,  kBarkAtlasSize,  YES, rw, MTLStorageModePrivate);
    id<MTLTexture> flrTex0  = mkT(MTLPixelFormatRGBA8Unorm,    kFloorAtlasSize, kFloorAtlasSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> flrTex1  = mkT(MTLPixelFormatRGBA16Float,   kFloorAtlasSize, kFloorAtlasSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> leafTex0 = mkT(MTLPixelFormatRGBA8Unorm,    kLeafAtlasSize,  kLeafAtlasSize,  YES, rw, MTLStorageModePrivate);
    id<MTLTexture> leafTex1 = mkT(MTLPixelFormatRGBA16Float,   kLeafAtlasSize,  kLeafAtlasSize,  YES, rw, MTLStorageModePrivate);

    id<MTLCommandQueue> q = [dev newCommandQueue];

    // 1. Startup GPU-bake 2048px Bark, 2048px Floor, 1024px Leaf Atlases + Mipmaps
    auto bake_atlas = [&](id<MTLComputePipelineState> pso, uint32_t sz, float span,
                          uint32_t bufIdx, uint32_t t0Idx, uint32_t t1Idx,
                          id<MTLTexture> t0, id<MTLTexture> t1) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        BakeParams bp = { sz, seed, span, 0.0f };
        [ce setComputePipelineState:pso];
        [ce setBytes:&bp length:sizeof(bp) atIndex:bufIdx];
        [ce setTexture:t0 atIndex:t0Idx]; [ce setTexture:t1 atIndex:t1Idx];
        [ce dispatchThreads:MTLSizeMake(sz, sz, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:t0]; [be generateMipmapsForTexture:t1];
        [be endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };
    double bake_bark_ms  = bake_atlas(psoBakeBark,  kBarkAtlasSize,  1.85f, 0, 0, 1, barkTex0, barkTex1);
    double bake_floor_ms = bake_atlas(psoBakeFloor, kFloorAtlasSize, 3.60f, 1, 2, 3, flrTex0,  flrTex1);
    double bake_leaf_ms  = bake_atlas(psoBakeLeaf,  kLeafAtlasSize,  1.00f, 2, 4, 5, leafTex0, leafTex1);

    // 2. Build procedural 3D tree/shrub meshes + 260+ forest instances
    ForestMeshLibrary meshes = build_forest_mesh_library(seed);
    std::vector<TreeInstance> all_trees = generate_forest_instances(seed);

    id<MTLBuffer> trunkVBuf = [dev newBufferWithBytes:meshes.trunk.verts.data()   length:meshes.trunk.verts.size() * sizeof(ForestVertex)  options:MTLResourceStorageModeShared];
    id<MTLBuffer> trunkIBuf = [dev newBufferWithBytes:meshes.trunk.indices.data() length:meshes.trunk.indices.size() * sizeof(uint32_t)    options:MTLResourceStorageModeShared];
    id<MTLBuffer> canVBuf   = [dev newBufferWithBytes:meshes.canopy.verts.data()  length:meshes.canopy.verts.size() * sizeof(ForestVertex) options:MTLResourceStorageModeShared];
    id<MTLBuffer> canIBuf   = [dev newBufferWithBytes:meshes.canopy.indices.data() length:meshes.canopy.indices.size() * sizeof(uint32_t)  options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf   = [dev newBufferWithLength:sizeof(TreeInstance) * kMaxTrees * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> shdInstBuf = [dev newBufferWithLength:sizeof(TreeInstance) * kMaxTrees * 2 options:MTLResourceStorageModeShared];

    struct BucketSpan { uint32_t offset, count; };
    BucketSpan visSpans[kNumBuckets] = {}, shdSpans[kNumBuckets] = {};
    uint32_t last_vis_trees = 0, last_lod0 = 0, last_lod1 = 0, last_lod2 = 0;
    uint32_t last_trunk_tris = 0, last_canopy_tris = 0, last_draw_calls = 0;

    auto cull_and_bucket = [&](simd::float3 eye, const simd::float4x4& vp, bool for_shadow,
                               id<MTLBuffer> dstBuf, BucketSpan* spans) {
        Frustum fr = extract_frustum(vp);
        std::vector<TreeInstance> buckets[kNumBuckets];
        uint32_t vis_cnt = 0, l0 = 0, l1 = 0, l2 = 0;
        for (const TreeInstance& src : all_trees) {
            simd::float3 p = simd::make_float3(src.pos_scale.x, src.pos_scale.y, src.pos_scale.z);
            float h = src.meta.x, cr = src.meta.y;
            simd::float3 ctr = p + simd::make_float3(0.0f, h * 0.48f, 0.0f);
            float bound_r = std::max(h * 0.58f, cr * 1.15f);
            if (!for_shadow && !sphere_in_frustum(fr, ctr, bound_r)) continue;
            float dist = simd::length(p - eye);
            if (for_shadow && dist > 58.0f) continue;

            uint32_t sp = (uint32_t)(src.yaw_lean_seed_sp.w + 0.5f);
            // Smooth dithered LOD bands pushed past hero midground: LOD0 [0..38m], LOD1 [35..68m], LOD2 [64m+]
            if (dist < 38.0f) {
                TreeInstance ti = src;
                ti.tint_lod.w = (dist > 35.0f) ? (1.0f - (dist - 35.0f) / 3.0f) : 1.0f;
                buckets[sp * kNumLods + 0].push_back(ti);
                ++l0;
            }
            if (dist >= 35.0f && dist < 68.0f) {
                TreeInstance ti = src;
                if (dist < 38.0f)      ti.tint_lod.w = -((dist - 35.0f) / 3.0f);
                else if (dist > 64.0f) ti.tint_lod.w = (1.0f - (dist - 64.0f) / 4.0f);
                else                   ti.tint_lod.w = 1.0f;
                buckets[sp * kNumLods + 1].push_back(ti);
                if (dist >= 38.0f) ++l1;
            }
            if (dist >= 64.0f) {
                TreeInstance ti = src;
                ti.tint_lod.w = (dist < 68.0f) ? -((dist - 64.0f) / 4.0f) : 1.0f;
                buckets[sp * kNumLods + 2].push_back(ti);
                if (dist >= 68.0f) ++l2;
            }
            ++vis_cnt;
        }
        auto* dst = (TreeInstance*)dstBuf.contents;
        uint32_t cursor = 0, t_tris = 0, c_tris = 0, d_calls = 0;
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            spans[b].offset = cursor;
            spans[b].count  = (uint32_t)buckets[b].size();
            for (const TreeInstance& ti : buckets[b]) dst[cursor++] = ti;
            if (!for_shadow && spans[b].count > 0) {
                t_tris += (meshes.trunk.slices[b].idx_count / 3u) * spans[b].count;
                c_tris += (meshes.canopy.slices[b].idx_count / 3u) * spans[b].count;
                d_calls += 2u; // 1 instanced trunk draw + 1 instanced canopy draw
            }
        }
        if (!for_shadow) {
            last_vis_trees = vis_cnt; last_lod0 = l0; last_lod1 = l1; last_lod2 = l2;
            last_trunk_tris = t_tris; last_canopy_tris = c_tris; last_draw_calls = d_calls + 2u; // +ground +sky
        }
    };

    auto make_uniforms = [&](simd::float3 eye, simd::float3 target, float fov, float wind_t, float fog_d, float shd_span,
                             simd::float3 sun_dir_raw = simd::make_float3(0.46f, 0.54f, -0.70f)) {
        simd::float3 r, u, f;
        float aspect = (float)kWidth / (float)kHeight;
        simd::float4x4 V = make_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
        simd::float4x4 P = make_persp(fov, aspect, 0.12f, 260.0f);
        simd::float4x4 VP = simd_mul(P, V);

        simd::float3 sun_d = simd::normalize(sun_dir_raw);
        simd::float3 shd_ctr = eye + f * (shd_span * 0.42f);
        shd_ctr.y = forest_terrain_y(shd_ctr.x, shd_ctr.z) + 3.5f;
        simd::float3 lr, lu, lf;
        simd::float4x4 LV = make_look_at(shd_ctr + sun_d * 38.0f, shd_ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
        simd::float4x4 LP = make_ortho(-shd_span, shd_span, -shd_span, shd_span, 2.0f, 95.0f);

        ForestUniforms fu = {};
        fu.view_proj        = VP;
        fu.light_view_proj  = simd_mul(LP, LV);
        fu.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, 2.22f);
        fu.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
        fu.light_dir_sun    = simd::make_float4(sun_d.x, sun_d.y, sun_d.z, 19.5f);
        fu.light_col_amb    = simd::make_float4(1.00f, 0.78f, 0.44f, 0.76f);
        fu.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
        fu.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov * 0.5f * 3.14159265f / 180.0f));
        fu.wind_fog_cfg     = simd::make_float4(0.85f, 0.52f, 1.0f, fog_d);
        fu.terrain_cfg      = simd::make_float4(kForestSpanM, kForestSpanM * 0.5f, 3.60f, 1.85f);
        for (int k = 0; k < 4; ++k) {
            fu.hero_root_pos[k] = simd::make_float4(all_trees[k].pos_scale.x, all_trees[k].pos_scale.y,
                                                    all_trees[k].pos_scale.z, 1.55f * all_trees[k].pos_scale.w);
        }
        return fu;
    };

    auto run_shadow = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = shdTex; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];

        [re setRenderPipelineState:psoTrunkShd];
        [re setVertexBytes:&u length:sizeof(u) atIndex:3];
        [re setVertexBuffer:trunkVBuf offset:0 atIndex:4];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (shdSpans[b].count == 0 || meshes.trunk.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:shdInstBuf offset:shdSpans[b].offset * sizeof(TreeInstance) atIndex:5];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.trunk.slices[b].idx_count
                            indexType:MTLIndexTypeUInt32 indexBuffer:trunkIBuf
                    indexBufferOffset:meshes.trunk.slices[b].idx_offset * sizeof(uint32_t)
                        instanceCount:shdSpans[b].count];
        }
        [re setRenderPipelineState:psoCanShd];
        [re setVertexBytes:&u length:sizeof(u) atIndex:6];
        [re setVertexBuffer:canVBuf offset:0 atIndex:7];
        [re setFragmentTexture:leafTex0 atIndex:3]; [re setFragmentSamplerState:clampSamp atIndex:2];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (shdSpans[b].count == 0 || meshes.canopy.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:shdInstBuf offset:shdSpans[b].offset * sizeof(TreeInstance) atIndex:8];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.canopy.slices[b].idx_count
                            indexType:MTLIndexTypeUInt32 indexBuffer:canIBuf
                    indexBufferOffset:meshes.canopy.slices[b].idx_offset * sizeof(uint32_t)
                        instanceCount:shdSpans[b].count];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_ground_sky = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.colorAttachments[0].clearColor = MTLClearColorMake(0.12, 0.16, 0.14, 1.0);
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff]; [re setCullMode:MTLCullModeNone];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn];
        [re setVertexBytes:&u length:sizeof(u) atIndex:1];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:2];
        [re setFragmentTexture:flrTex0 atIndex:0]; [re setFragmentTexture:flrTex1 atIndex:1]; [re setFragmentTexture:shdTex atIndex:2];
        [re setFragmentSamplerState:anisoSamp atIndex:0]; [re setFragmentSamplerState:shdSamp atIndex:1];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kGroundGridRes * kGroundGridRes * 6];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_trunks = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoTrunk]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:9]; [re setVertexBuffer:trunkVBuf offset:0 atIndex:10];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:12];
        [re setFragmentTexture:barkTex0 atIndex:4]; [re setFragmentTexture:barkTex1 atIndex:5]; [re setFragmentTexture:shdTex atIndex:6];
        [re setFragmentSamplerState:anisoSamp atIndex:3]; [re setFragmentSamplerState:shdSamp atIndex:4];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (visSpans[b].count == 0 || meshes.trunk.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:instBuf offset:visSpans[b].offset * sizeof(TreeInstance) atIndex:11];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.trunk.slices[b].idx_count
                            indexType:MTLIndexTypeUInt32 indexBuffer:trunkIBuf
                    indexBufferOffset:meshes.trunk.slices[b].idx_offset * sizeof(uint32_t)
                        instanceCount:visSpans[b].count];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_canopy = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoCanopy]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:9]; [re setVertexBuffer:canVBuf offset:0 atIndex:10];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:13];
        [re setFragmentTexture:leafTex0 atIndex:7]; [re setFragmentTexture:leafTex1 atIndex:8]; [re setFragmentTexture:shdTex atIndex:9];
        [re setFragmentSamplerState:clampSamp atIndex:5]; [re setFragmentSamplerState:shdSamp atIndex:6];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (visSpans[b].count == 0 || meshes.canopy.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:instBuf offset:visSpans[b].offset * sizeof(TreeInstance) atIndex:11];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.canopy.slices[b].idx_count
                            indexType:MTLIndexTypeUInt32 indexBuffer:canIBuf
                    indexBufferOffset:meshes.canopy.slices[b].idx_offset * sizeof(uint32_t)
                        instanceCount:visSpans[b].count];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4), rgba_t0((size_t)kWidth * kHeight * 4);
    auto readback_and_save = [&](const std::string& png_name, std::vector<uint8_t>& dst) {
        [colTex getBytes:dst.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        if (!png_name.empty()) save_rgba_png(outDir + "/" + png_name, dst.data(), kWidth, kHeight);
    };

    // Shot 1: Forest Interior (eye-level inside closed forest looking down sunlit mossy glade)
    float y_int = forest_terrain_y(0.35f, 2.2f);
    ForestUniforms u_int = make_uniforms(simd::make_float3(0.35f, y_int + 1.65f, 2.20f),
                                         simd::make_float3(-0.20f, y_int + 2.25f, -18.0f), 44.0f, 0.0f, 0.0085f, 26.0f,
                                         simd::make_float3(0.32f, 0.70f, -0.64f));
    cull_and_bucket(simd::make_float3(0.35f, y_int + 1.68f, 2.20f), u_int.view_proj, false, instBuf, visSpans);
    cull_and_bucket(simd::make_float3(0.35f, y_int + 1.68f, 2.20f), u_int.view_proj, true,  shdInstBuf, shdSpans);
    run_shadow(u_int); run_ground_sky(u_int); run_trunks(u_int); run_canopy(u_int);
    readback_and_save("forest_interior.png", rgba_t0);

    // GPU Wind Validation: re-render at t = 1.2s and compute frame diff + exact root_lock == 0.0 vs crown sway
    u_int.camera_fwd_time.w = 1.2f;
    run_shadow(u_int); run_ground_sky(u_int); run_trunks(u_int); run_canopy(u_int);
    readback_and_save("", rgba);
    uint64_t diff_px = 0;
    for (size_t i = 0; i < rgba.size(); i += 4) {
        int dr = std::abs((int)rgba[i] - (int)rgba_t0[i]) + std::abs((int)rgba[i+1] - (int)rgba_t0[i+1]) + std::abs((int)rgba[i+2] - (int)rgba_t0[i+2]);
        if (dr > 12) ++diff_px;
    }
    float wind_diff_pct = 100.0f * (float)diff_px / (float)(kWidth * kHeight);

    // Verify exact root_lock == 0.0 on trunk base vertex vs crown tip vertex at t=1.2s
    simd::float3 wp0 = simd::make_float3(all_trees[0].pos_scale.x, all_trees[0].pos_scale.y, all_trees[0].pos_scale.z);
    float s0 = all_trees[0].yaw_lean_seed_sp.z;
    float root_disp  = simd::length(eval_wind_cpu(simd::make_float3(0.4f, 0.1f, 0.0f), simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f), wp0, s0, 1.2f)
                                  - eval_wind_cpu(simd::make_float3(0.4f, 0.1f, 0.0f), simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f), wp0, s0, 0.0f));
    float crown_disp = simd::length(eval_wind_cpu(simd::make_float3(1.2f, 10.5f, 0.8f), simd::make_float4(0.92f, 0.85f, 0.4f, 0.0f), wp0, s0, 1.2f)
                                  - eval_wind_cpu(simd::make_float3(1.2f, 10.5f, 0.8f), simd::make_float4(0.92f, 0.85f, 0.4f, 0.0f), wp0, s0, 0.0f));

    // Benchmark 60 frames @ 100% 1080p on forest_interior (10 warmup + 60 timed)
    for (int w = 0; w < 10; ++w) {
        u_int.camera_fwd_time.w = 0.0167f * w;
        run_shadow(u_int); run_ground_sky(u_int); run_trunks(u_int); run_canopy(u_int);
    }
    ForestMetrics fm = {};
    fm.gpu_name = dev.name.UTF8String;
    fm.bake_bark_ms = bake_bark_ms; fm.bake_floor_ms = bake_floor_ms; fm.bake_leaf_ms = bake_leaf_ms;
    fm.total_trees = (uint32_t)all_trees.size(); fm.visible_trees = last_vis_trees;
    fm.lod0_count = last_lod0; fm.lod1_count = last_lod1; fm.lod2_count = last_lod2;
    fm.visible_trunk_tris = last_trunk_tris; fm.visible_canopy_tris = last_canopy_tris;
    fm.instanced_draw_calls = last_draw_calls;
    fm.vram_bark_bytes  = (uint64_t)kBarkAtlasSize * kBarkAtlasSize * (4 + 8) * 4 / 3;
    fm.vram_floor_bytes = (uint64_t)kFloorAtlasSize * kFloorAtlasSize * (4 + 8) * 4 / 3;
    fm.vram_leaf_bytes  = (uint64_t)kLeafAtlasSize * kLeafAtlasSize * (4 + 8) * 4 / 3;
    fm.vram_mesh_bytes  = trunkVBuf.length + trunkIBuf.length + canVBuf.length + canIBuf.length + instBuf.length;
    fm.wind_root_disp_m = root_disp; fm.wind_crown_disp_m = crown_disp; fm.wind_pixel_diff_pct = wind_diff_pct;

    for (int f = 0; f < 60; ++f) {
        u_int.camera_fwd_time.w = 0.25f + 0.0167f * (float)f;
        double ms_s = run_shadow(u_int), ms_g = run_ground_sky(u_int), ms_t = run_trunks(u_int), ms_c = run_canopy(u_int);
        fm.shadow_ms.push_back(ms_s); fm.ground_ms.push_back(ms_g);
        fm.trunk_ms.push_back(ms_t);  fm.canopy_ms.push_back(ms_c);
        fm.total_ms.push_back(ms_s + ms_g + ms_t + ms_c);
    }

    // Shot 2: Tight Closeup of Hero Oak #0 bark (F_v2 2048px) + fused buttress roots in leaf litter + ferns
    float y_hero = all_trees[0].pos_scale.y;
    simd::float3 cu_eye = simd::make_float3(0.15f, y_hero + 1.18f, -2.00f);
    simd::float3 cu_tgt = simd::make_float3(-2.38f, y_hero + 1.02f, -5.35f);
    ForestUniforms u_cu = make_uniforms(cu_eye, cu_tgt, 40.0f, 0.45f, 0.0075f, 18.0f, simd::make_float3(0.38f, 0.62f, 0.68f));
    u_cu.camera_pos_exp.w = 2.35f;
    cull_and_bucket(cu_eye, u_cu.view_proj, false, instBuf, visSpans);
    cull_and_bucket(cu_eye, u_cu.view_proj, true,  shdInstBuf, shdSpans);
    run_shadow(u_cu); run_ground_sky(u_cu); run_trunks(u_cu); run_canopy(u_cu);
    readback_and_save("forest_closeup.png", rgba);

    // Shot 3: Elevated 3/4 Overview filling 100% of frame with undulating closed canopy (oaks + conical pines)
    float y_ov = forest_terrain_y(14.0f, 18.0f);
    simd::float3 ov_eye = simd::make_float3(15.0f, y_ov + 27.5f, 19.0f);
    simd::float3 ov_tgt = simd::make_float3(-2.0f, -1.5f, -20.0f);
    ForestUniforms u_ov = make_uniforms(ov_eye, ov_tgt, 43.0f, 0.65f, 0.0058f, 48.0f);
    cull_and_bucket(ov_eye, u_ov.view_proj, false, instBuf, visSpans);
    cull_and_bucket(ov_eye, u_ov.view_proj, true,  shdInstBuf, shdSpans);
    run_shadow(u_ov); run_ground_sky(u_ov); run_trunks(u_ov); run_canopy(u_ov);
    readback_and_save("forest_overview.png", rgba);

    write_forest_metrics_json(outDir + "/forest_metrics.json", fm);
}
return 0;
}
