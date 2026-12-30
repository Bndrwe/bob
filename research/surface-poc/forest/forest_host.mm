// Bob Unified Closed-Canopy Forest + Biome Onda 3C — Native Metal 1080p Host & GPU Profiler
// Compiles once into ~/.cache/bob-forest-bench/forest_host. License: MIT / Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
#include "forest_math.hpp"
#include "forest_mesh.hpp"
#include "forest_understory.hpp"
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
    std::string bakeLibPath, renderLibPath, underLibPath, propMatLibPath, outDir;
    uint32_t seed = 42u;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--bake-lib") bakeLibPath = argv[i + 1];
        else if (a == "--render-lib") renderLibPath = argv[i + 1];
        else if (a == "--understory-lib") underLibPath = argv[i + 1];
        else if (a == "--propmat-lib") propMatLibPath = argv[i + 1];
        else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
    }
    if (bakeLibPath.empty() || renderLibPath.empty() || underLibPath.empty() || propMatLibPath.empty() || outDir.empty()) return 2;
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
    id<MTLLibrary> underLib = loadLib(underLibPath), propMatLib = loadLib(propMatLibPath);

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

    id<MTLComputePipelineState> psoBakeBark   = mkC(bakeLib,    @"cs_bake_bark_atlas");
    id<MTLComputePipelineState> psoBakeFloor  = mkC(bakeLib,    @"cs_bake_floor_atlas");
    id<MTLComputePipelineState> psoBakeLeaf   = mkC(bakeLib,    @"cs_bake_leaf_atlas");
    id<MTLComputePipelineState> psoBakePropM  = mkC(propMatLib, @"cs_bake_prop_materials");
    id<MTLComputePipelineState> psoGrassClr   = mkC(underLib,   @"cs_clear_grass_indirect");
    id<MTLComputePipelineState> psoGrassScat  = mkC(underLib,   @"cs_scatter_forest_grass");

    id<MTLRenderPipelineState>  psoSky        = mkR(renderLib,  @"vs_sky", @"fs_sky", true);
    id<MTLRenderPipelineState>  psoGround     = mkR(renderLib,  @"vs_ground", @"fs_ground", true);
    id<MTLRenderPipelineState>  psoTrunkShd   = mkR(renderLib,  @"vs_trunk_shadow", nil, false);
    id<MTLRenderPipelineState>  psoCanShd     = mkR(renderLib,  @"vs_canopy_shadow", @"fs_canopy_shadow", false);
    id<MTLRenderPipelineState>  psoTrunk      = mkR(renderLib,  @"vs_tree", @"fs_trunk", true);
    id<MTLRenderPipelineState>  psoCanopy     = mkR(renderLib,  @"vs_tree", @"fs_canopy", true);
    id<MTLRenderPipelineState>  psoGrass      = mkR(underLib,   @"vs_forest_grass", @"fs_forest_grass", true);
    id<MTLRenderPipelineState>  psoPropShd    = mkR(underLib,   @"vs_forest_prop_shadow", nil, false);
    id<MTLRenderPipelineState>  psoProp       = mkR(underLib,   @"vs_forest_prop", @"fs_forest_prop", true);
    id<MTLRenderPipelineState>  psoLooseLeaf  = mkR(underLib,   @"vs_forest_loose_leaf", @"fs_forest_loose_leaf", true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];

    auto mkSamp = [&](bool lin, bool rep, int aniso) {
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = lin ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        if (lin) sd.mipFilter = MTLSamplerMipFilterLinear;
        sd.sAddressMode = sd.tAddressMode = rep ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        if (aniso > 1) sd.maxAnisotropy = aniso;
        return [dev newSamplerStateWithDescriptor:sd];
    };
    id<MTLSamplerState> anisoSamp = mkSamp(true, true, 8), clampSamp = mkSamp(true, false, 1), shdSamp = mkSamp(false, false, 1);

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
    id<MTLTexture> pBarkT0  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);
    id<MTLTexture> pBarkT1  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);
    id<MTLTexture> pGranT0  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);
    id<MTLTexture> pGranT1  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);
    id<MTLTexture> pMossT0  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);
    id<MTLTexture> pMossT1  = mkT(MTLPixelFormatRGBA8Unorm,    kPropMatSize,    kPropMatSize,    YES, rw, MTLStorageModePrivate);

    id<MTLCommandQueue> q = [dev newCommandQueue];

    // 1. Startup GPU-bake 2048px Bark, 2048px Floor, 1024px Leaf + 512px Onda 3C Prop Material LUTs
    auto bake_atlas = [&](id<MTLComputePipelineState> pso, uint32_t sz, float span, uint32_t bufIdx, uint32_t t0Idx, uint32_t t1Idx, id<MTLTexture> t0, id<MTLTexture> t1) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        BakeParams bp = { sz, seed, span, 0.0f };
        [ce setComputePipelineState:pso]; [ce setBytes:&bp length:sizeof(bp) atIndex:bufIdx];
        [ce setTexture:t0 atIndex:t0Idx]; [ce setTexture:t1 atIndex:t1Idx];
        [ce dispatchThreads:MTLSizeMake(sz, sz, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:t0]; [be generateMipmapsForTexture:t1]; [be endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };
    auto bake_prop_mat = [&](uint32_t mat_id, id<MTLTexture> t0, id<MTLTexture> t1) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        PropMatBakeParams bp = { kPropMatSize, seed, mat_id, 0u };
        [ce setComputePipelineState:psoBakePropM]; [ce setBytes:&bp length:sizeof(bp) atIndex:2];
        [ce setTexture:t0 atIndex:0]; [ce setTexture:t1 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kPropMatSize, kPropMatSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:t0]; [be generateMipmapsForTexture:t1]; [be endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };
    double bake_bark_ms = bake_atlas(psoBakeBark, kBarkAtlasSize, 1.85f, 0, 0, 1, barkTex0, barkTex1);
    double bake_floor_ms = bake_atlas(psoBakeFloor, kFloorAtlasSize, 3.60f, 1, 2, 3, flrTex0, flrTex1);
    double bake_leaf_ms = bake_atlas(psoBakeLeaf, kLeafAtlasSize, 1.00f, 2, 4, 5, leafTex0, leafTex1);
    double bake_prop_mats_ms = bake_prop_mat(0u, pBarkT0, pBarkT1) + bake_prop_mat(1u, pGranT0, pGranT1) + bake_prop_mat(2u, pMossT0, pMossT1);

    // 2. Build procedural 3D tree meshes (286 canopy trees) + Biome Onda 3C understory (grass + 8 prop species + loose leaves)
    ForestMeshLibrary meshes = build_forest_mesh_library(seed);
    std::vector<TreeInstance> all_trees = generate_forest_instances(seed);
    ForestUnderstoryData ud = build_forest_understory(all_trees, seed);

    id<MTLBuffer> trunkVBuf  = [dev newBufferWithBytes:meshes.trunk.verts.data()    length:meshes.trunk.verts.size() * sizeof(ForestVertex)    options:MTLResourceStorageModeShared];
    id<MTLBuffer> trunkIBuf  = [dev newBufferWithBytes:meshes.trunk.indices.data()  length:meshes.trunk.indices.size() * sizeof(uint32_t)      options:MTLResourceStorageModeShared];
    id<MTLBuffer> canVBuf    = [dev newBufferWithBytes:meshes.canopy.verts.data()   length:meshes.canopy.verts.size() * sizeof(ForestVertex)   options:MTLResourceStorageModeShared];
    id<MTLBuffer> canIBuf    = [dev newBufferWithBytes:meshes.canopy.indices.data() length:meshes.canopy.indices.size() * sizeof(uint32_t)     options:MTLResourceStorageModeShared];
    id<MTLBuffer> instBuf    = [dev newBufferWithLength:sizeof(TreeInstance) * kMaxTrees * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> shdInstBuf = [dev newBufferWithLength:sizeof(TreeInstance) * kMaxTrees * 2 options:MTLResourceStorageModeShared];

    id<MTLBuffer> propVBuf    = [dev newBufferWithBytes:ud.prop_meshes.vertices.data() length:ud.prop_meshes.vertices.size() * sizeof(PropVertex) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propIBuf    = [dev newBufferWithBytes:ud.prop_meshes.indices.data()  length:ud.prop_meshes.indices.size() * sizeof(uint32_t)    options:MTLResourceStorageModeShared];
    id<MTLBuffer> propInstBuf = [dev newBufferWithLength:sizeof(ForestPropInstance) * kMaxPropsTotal options:MTLResourceStorageModeShared];
    id<MTLBuffer> propShdBuf  = [dev newBufferWithLength:sizeof(ForestPropInstance) * kMaxPropsTotal options:MTLResourceStorageModeShared];
    id<MTLBuffer> exclBuf     = [dev newBufferWithBytes:ud.exclusions.data()   length:ud.exclusions.size() * sizeof(simd::float4)       options:MTLResourceStorageModeShared];
    id<MTLBuffer> grassBuf    = [dev newBufferWithLength:sizeof(ForestGrassBlade) * kMaxGrassPerTier * kGrassNumTiers options:MTLResourceStorageModePrivate];
    id<MTLBuffer> grassArgBuf = [dev newBufferWithLength:sizeof(GrassIndirectArgs) * kGrassNumTiers options:MTLResourceStorageModeShared];
    id<MTLBuffer> looseLeafBuf = [dev newBufferWithBytes:ud.loose_leaves.data() length:ud.loose_leaves.size() * sizeof(ForestLooseLeaf) options:MTLResourceStorageModeShared];

    TreeBucketSpan visSpans[kNumBuckets] = {}, shdSpans[kNumBuckets] = {};
    PropBucketSpan propVisSpans[kNumPropBuckets] = {}, propShdSpans[kNumPropBuckets] = {};
    uint32_t last_vis_trees = 0, last_lod0 = 0, last_lod1 = 0, last_lod2 = 0;
    uint32_t last_trunk_tris = 0, last_canopy_tris = 0, last_tree_dc = 0;
    uint32_t last_vis_props = 0, last_prop_tris = 0, last_prop_dc = 0;

    auto mkRP = [&](bool clearCol) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].loadAction = clearCol ? MTLLoadActionClear : MTLLoadActionLoad;
        if (clearCol) rp.colorAttachments[0].clearColor = MTLClearColorMake(0.12, 0.16, 0.14, 1.0);
        rp.depthAttachment.texture = depTex; rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.loadAction = clearCol ? MTLLoadActionClear : MTLLoadActionLoad;
        if (clearCol) rp.depthAttachment.clearDepth = 1.0;
        return rp;
    };

    auto run_shadow = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = shdTex; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoTrunkShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:3]; [re setVertexBuffer:trunkVBuf offset:0 atIndex:4];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (shdSpans[b].count == 0 || meshes.trunk.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:shdInstBuf offset:shdSpans[b].offset * sizeof(TreeInstance) atIndex:5];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.trunk.slices[b].idx_count indexType:MTLIndexTypeUInt32 indexBuffer:trunkIBuf indexBufferOffset:meshes.trunk.slices[b].idx_offset * sizeof(uint32_t) instanceCount:shdSpans[b].count];
        }
        [re setRenderPipelineState:psoCanShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:6]; [re setVertexBuffer:canVBuf offset:0 atIndex:7];
        [re setFragmentTexture:leafTex0 atIndex:3]; [re setFragmentSamplerState:clampSamp atIndex:2];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (shdSpans[b].count == 0 || meshes.canopy.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:shdInstBuf offset:shdSpans[b].offset * sizeof(TreeInstance) atIndex:8];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.canopy.slices[b].idx_count indexType:MTLIndexTypeUInt32 indexBuffer:canIBuf indexBufferOffset:meshes.canopy.slices[b].idx_offset * sizeof(uint32_t) instanceCount:shdSpans[b].count];
        }
        [re setRenderPipelineState:psoPropShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:12]; [re setVertexBuffer:propVBuf offset:0 atIndex:13];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            if (propShdSpans[b].count == 0 || ud.prop_meshes.ranges[b].indexCount == 0) continue;
            const auto& rng = ud.prop_meshes.ranges[b];
            [re setVertexBuffer:propShdBuf offset:propShdSpans[b].offset * sizeof(ForestPropInstance) atIndex:14];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:rng.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:propIBuf indexBufferOffset:rng.indexStart * sizeof(uint32_t) instanceCount:propShdSpans[b].count baseVertex:rng.baseVertex baseInstance:0];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_ground_sky = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mkRP(true)];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff]; [re setCullMode:MTLCullModeNone];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:0]; [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn];
        [re setVertexBytes:&u length:sizeof(u) atIndex:1]; [re setFragmentBytes:&u length:sizeof(u) atIndex:2];
        [re setFragmentTexture:flrTex0 atIndex:0]; [re setFragmentTexture:flrTex1 atIndex:1]; [re setFragmentTexture:shdTex atIndex:2];
        [re setFragmentSamplerState:anisoSamp atIndex:0]; [re setFragmentSamplerState:shdSamp atIndex:1];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kGroundGridRes * kGroundGridRes * 6];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_grass = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        Frustum fr = extract_frustum(u.view_proj);
        simd::float3 eye = simd::make_float3(u.camera_pos_exp.x, u.camera_pos_exp.y, u.camera_pos_exp.z);
        simd::float3 fwd = simd::make_float3(u.camera_fwd_time.x, u.camera_fwd_time.y, u.camera_fwd_time.z);

        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoGrassClr]; [ce setBuffer:grassArgBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
        [ce setComputePipelineState:psoGrassScat];
        [ce setBytes:&u length:sizeof(u) atIndex:3];
        [ce setBuffer:exclBuf offset:0 atIndex:5]; [ce setBuffer:grassBuf offset:0 atIndex:6]; [ce setBuffer:grassArgBuf offset:0 atIndex:7];
        const float cells[2] = { 0.088f, 0.25f }, dmin[2] = { 0.35f, 13.5f }, dmax[2] = { 14.5f, 38.0f };
        const uint32_t gdim[2] = { 208u, 192u };
        for (uint32_t t = 0; t < kGrassNumTiers; ++t) {
            float half_s = 0.5f * (float)gdim[t] * cells[t];
            float cx = eye.x + fwd.x * (half_s * 0.72f), cz = eye.z + fwd.z * (half_s * 0.72f);
            GrassScatterParams sp = {};
            sp.base_cell_dims = simd::make_int4((int)std::floor((cx - half_s) / cells[t]), (int)std::floor((cz - half_s) / cells[t]), (int)gdim[t], (int)gdim[t]);
            sp.cell_dist_tier = simd::make_float4(cells[t], dmin[t], dmax[t], (float)t);
            sp.cfg_excl_seed  = simd::make_uint4(kMaxGrassPerTier, (uint32_t)ud.exclusions.size(), seed, 0u);
            for (int p = 0; p < 6; ++p) sp.frustum_planes[p] = fr.planes[p];
            [ce setBytes:&sp length:sizeof(sp) atIndex:4];
            [ce dispatchThreads:MTLSizeMake(gdim[t], gdim[t], 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding];

        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mkRP(false)];
        [re setRenderPipelineState:psoGrass]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:8]; [re setVertexBuffer:grassBuf offset:0 atIndex:10];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:11];
        [re setFragmentTexture:shdTex atIndex:0]; [re setFragmentSamplerState:shdSamp atIndex:0];
        for (uint32_t t = 0; t < kGrassNumTiers; ++t) {
            simd::uint4 tcfg = simd::make_uint4(t, kMaxGrassPerTier, 0u, 0u);
            [re setVertexBytes:&tcfg length:sizeof(tcfg) atIndex:9];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:grassArgBuf indirectBufferOffset:t * sizeof(GrassIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_props_and_leaves = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mkRP(false)];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoProp];
        [re setVertexBytes:&u length:sizeof(u) atIndex:15]; [re setVertexBuffer:propVBuf offset:0 atIndex:16];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:18];
        [re setFragmentTexture:shdTex atIndex:1]; [re setFragmentSamplerState:shdSamp atIndex:1];
        [re setFragmentTexture:pBarkT0 atIndex:2]; [re setFragmentTexture:pBarkT1 atIndex:3];
        [re setFragmentTexture:pGranT0 atIndex:4]; [re setFragmentTexture:pGranT1 atIndex:5];
        [re setFragmentTexture:pMossT0 atIndex:6]; [re setFragmentTexture:pMossT1 atIndex:7];
        [re setFragmentSamplerState:anisoSamp atIndex:2];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            if (propVisSpans[b].count == 0 || ud.prop_meshes.ranges[b].indexCount == 0) continue;
            const auto& rng = ud.prop_meshes.ranges[b];
            [re setVertexBuffer:propInstBuf offset:propVisSpans[b].offset * sizeof(ForestPropInstance) atIndex:17];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:rng.indexCount indexType:MTLIndexTypeUInt32 indexBuffer:propIBuf indexBufferOffset:rng.indexStart * sizeof(uint32_t) instanceCount:propVisSpans[b].count baseVertex:rng.baseVertex baseInstance:0];
        }
        [re setRenderPipelineState:psoLooseLeaf];
        [re setVertexBytes:&u length:sizeof(u) atIndex:19]; [re setVertexBuffer:looseLeafBuf offset:0 atIndex:20];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:21];
        [re setFragmentTexture:shdTex atIndex:8]; [re setFragmentSamplerState:shdSamp atIndex:3];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:18 instanceCount:ud.loose_leaves.size()];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_trunks = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mkRP(false)];
        [re setRenderPipelineState:psoTrunk]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:9]; [re setVertexBuffer:trunkVBuf offset:0 atIndex:10];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:12];
        [re setFragmentTexture:barkTex0 atIndex:4]; [re setFragmentTexture:barkTex1 atIndex:5]; [re setFragmentTexture:shdTex atIndex:6];
        [re setFragmentSamplerState:anisoSamp atIndex:3]; [re setFragmentSamplerState:shdSamp atIndex:4];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (visSpans[b].count == 0 || meshes.trunk.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:instBuf offset:visSpans[b].offset * sizeof(TreeInstance) atIndex:11];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.trunk.slices[b].idx_count indexType:MTLIndexTypeUInt32 indexBuffer:trunkIBuf indexBufferOffset:meshes.trunk.slices[b].idx_offset * sizeof(uint32_t) instanceCount:visSpans[b].count];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_canopy = [&](const ForestUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:mkRP(false)];
        [re setRenderPipelineState:psoCanopy]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:9]; [re setVertexBuffer:canVBuf offset:0 atIndex:10];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:13];
        [re setFragmentTexture:leafTex0 atIndex:7]; [re setFragmentTexture:leafTex1 atIndex:8]; [re setFragmentTexture:shdTex atIndex:9];
        [re setFragmentSamplerState:clampSamp atIndex:5]; [re setFragmentSamplerState:shdSamp atIndex:6];
        for (uint32_t b = 0; b < kNumBuckets; ++b) {
            if (visSpans[b].count == 0 || meshes.canopy.slices[b].idx_count == 0) continue;
            [re setVertexBuffer:instBuf offset:visSpans[b].offset * sizeof(TreeInstance) atIndex:11];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:meshes.canopy.slices[b].idx_count indexType:MTLIndexTypeUInt32 indexBuffer:canIBuf indexBufferOffset:meshes.canopy.slices[b].idx_offset * sizeof(uint32_t) instanceCount:visSpans[b].count];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto prepare_view = [&](simd::float3 eye, const simd::float4x4& vp) {
        uint32_t d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        cull_and_bucket_trees(all_trees, meshes.trunk.slices, meshes.canopy.slices, eye, vp, false, (TreeInstance*)instBuf.contents, visSpans,
                              last_vis_trees, last_lod0, last_lod1, last_lod2, last_trunk_tris, last_canopy_tris, last_tree_dc);
        cull_and_bucket_trees(all_trees, meshes.trunk.slices, meshes.canopy.slices, eye, vp, true, (TreeInstance*)shdInstBuf.contents, shdSpans,
                              d1, d2, d3, d4, d5, d6, d7);
        cull_and_bucket_props(ud, eye, vp, false, (ForestPropInstance*)propInstBuf.contents, propVisSpans, last_vis_props, last_prop_tris, last_prop_dc);
        cull_and_bucket_props(ud, eye, vp, true,  (ForestPropInstance*)propShdBuf.contents, propShdSpans, d1, d2, d3);
    };
    auto render_frame = [&](const ForestUniforms& u) {
        run_shadow(u); run_ground_sky(u); run_grass(u); run_props_and_leaves(u); run_trunks(u); run_canopy(u);
    };

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4), rgba_t0((size_t)kWidth * kHeight * 4);
    auto readback_and_save = [&](const std::string& png_name, std::vector<uint8_t>& dst) {
        [colTex getBytes:dst.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        if (!png_name.empty()) save_rgba_png(outDir + "/" + png_name, dst.data(), kWidth, kHeight);
    };

    // Shot 1: Unified Forest Interior (backlit golden-hour glade + GPU grass + 8 prop species + loose leaves + 286 trees)
    float y_int = forest_terrain_y(0.35f, 2.2f);
    simd::float3 int_eye = simd::make_float3(0.35f, y_int + 1.65f, 2.20f);
    ForestUniforms u_int = make_forest_uniforms(all_trees, int_eye, simd::make_float3(-0.20f, y_int + 2.20f, -18.0f), 44.0f, 0.0f, 0.0085f, 26.0f, simd::make_float3(0.48f, 0.58f, -0.66f), 27.5f, 2.52f);
    prepare_view(int_eye, u_int.view_proj);
    render_frame(u_int);
    readback_and_save("forest_interior.png", rgba_t0);

    // Readback exact GPU-scattered visible grass blades from indirect args
    auto* gargs = (const GrassIndirectArgs*)grassArgBuf.contents;
    uint32_t vis_grass_t0 = std::min(gargs[0].instanceCount, kMaxGrassPerTier);
    uint32_t vis_grass_t1 = std::min(gargs[1].instanceCount, kMaxGrassPerTier);
    uint32_t vis_grass_total = vis_grass_t0 + vis_grass_t1;
    uint32_t vis_grass_tris  = vis_grass_t0 * 5u + vis_grass_t1 * 3u;

    // GPU Wind Validation at t=1.2s + exact root_lock == 0.0 proof
    u_int.camera_fwd_time.w = 1.2f;
    render_frame(u_int); readback_and_save("", rgba);
    uint64_t diff_px = 0;
    for (size_t i = 0; i < rgba.size(); i += 4)
        if (std::abs((int)rgba[i] - (int)rgba_t0[i]) + std::abs((int)rgba[i+1] - (int)rgba_t0[i+1]) + std::abs((int)rgba[i+2] - (int)rgba_t0[i+2]) > 12) ++diff_px;
    float wind_diff_pct = 100.0f * (float)diff_px / (float)(kWidth * kHeight);

    simd::float3 wp0 = simd::make_float3(all_trees[0].pos_scale.x, all_trees[0].pos_scale.y, all_trees[0].pos_scale.z);
    float s0 = all_trees[0].yaw_lean_seed_sp.z;
    float root_disp  = simd::length(eval_wind_cpu(simd::make_float3(0.4f, 0.1f, 0.0f), simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f), wp0, s0, 1.2f)
                                  - eval_wind_cpu(simd::make_float3(0.4f, 0.1f, 0.0f), simd::make_float4(0.0f, 0.0f, 0.0f, 0.0f), wp0, s0, 0.0f));
    float crown_disp = simd::length(eval_wind_cpu(simd::make_float3(1.2f, 10.5f, 0.8f), simd::make_float4(0.92f, 0.85f, 0.4f, 0.0f), wp0, s0, 1.2f)
                                  - eval_wind_cpu(simd::make_float3(1.2f, 10.5f, 0.8f), simd::make_float4(0.92f, 0.85f, 0.4f, 0.0f), wp0, s0, 0.0f));

    // Benchmark 60 frames @ 100% 1080p on unified forest_interior (10 warmup + 60 timed)
    for (int w = 0; w < 10; ++w) { u_int.camera_fwd_time.w = 0.0167f * w; render_frame(u_int); }
    ForestMetrics fm = {};
    fm.gpu_name = dev.name.UTF8String;
    fm.bake_bark_ms = bake_bark_ms; fm.bake_floor_ms = bake_floor_ms; fm.bake_leaf_ms = bake_leaf_ms; fm.bake_prop_mats_ms = bake_prop_mats_ms;
    fm.total_trees = (uint32_t)all_trees.size(); fm.visible_trees = last_vis_trees;
    fm.lod0_count = last_lod0; fm.lod1_count = last_lod1; fm.lod2_count = last_lod2;
    fm.visible_grass_blades = vis_grass_total; fm.total_props = (uint32_t)ud.all_props.size();
    fm.visible_props = last_vis_props; fm.loose_leaves_count = (uint32_t)ud.loose_leaves.size();
    fm.visible_trunk_tris = last_trunk_tris; fm.visible_canopy_tris = last_canopy_tris;
    fm.visible_grass_tris = vis_grass_tris; fm.visible_props_tris = last_prop_tris;
    fm.visible_leaves_tris = (uint32_t)ud.loose_leaves.size() * 6u;
    fm.instanced_draw_calls = last_tree_dc + last_prop_dc + 5u; // +sky +ground +2grass +1loose_leaves
    fm.vram_bark_bytes       = (uint64_t)kBarkAtlasSize * kBarkAtlasSize * 12 * 4 / 3;
    fm.vram_floor_bytes      = (uint64_t)kFloorAtlasSize * kFloorAtlasSize * 12 * 4 / 3;
    fm.vram_leaf_bytes       = (uint64_t)kLeafAtlasSize * kLeafAtlasSize * 12 * 4 / 3;
    fm.vram_prop_mats_bytes  = (uint64_t)kPropMatSize * kPropMatSize * 8 * 3 * 4 / 3;
    fm.vram_mesh_bytes       = trunkVBuf.length + trunkIBuf.length + canVBuf.length + canIBuf.length + instBuf.length;
    fm.vram_understory_bytes = propVBuf.length + propIBuf.length + propInstBuf.length + grassBuf.length + looseLeafBuf.length + exclBuf.length;
    fm.wind_root_disp_m = root_disp; fm.wind_crown_disp_m = crown_disp; fm.wind_pixel_diff_pct = wind_diff_pct;

    for (int f = 0; f < 60; ++f) {
        u_int.camera_fwd_time.w = 0.25f + 0.0167f * (float)f;
        double ms_s = run_shadow(u_int), ms_g = run_ground_sky(u_int), ms_gr = run_grass(u_int);
        double ms_p = run_props_and_leaves(u_int), ms_t = run_trunks(u_int), ms_c = run_canopy(u_int);
        fm.shadow_ms.push_back(ms_s); fm.ground_ms.push_back(ms_g); fm.grass_ms.push_back(ms_gr);
        fm.props_ms.push_back(ms_p);  fm.trunk_ms.push_back(ms_t);  fm.canopy_ms.push_back(ms_c);
        fm.total_ms.push_back(ms_s + ms_g + ms_gr + ms_p + ms_t + ms_c);
    }

    // Shot 2: Tight Macro Closeup of Hero Oak #0 smooth root flare + mushrooms + mossy fallen log + ferns + clover + grass + loose leaves
    float y_hero = all_trees[0].pos_scale.y;
    simd::float3 cu_eye = simd::make_float3(0.55f, y_hero + 0.88f, -2.55f);
    simd::float3 cu_tgt = simd::make_float3(-1.85f, y_hero + 0.54f, -5.35f);
    ForestUniforms u_cu = make_forest_uniforms(all_trees, cu_eye, cu_tgt, 42.0f, 0.45f, 0.0070f, 18.0f, simd::make_float3(0.76f, 0.36f, 0.54f), 30.0f, 2.65f);
    prepare_view(cu_eye, u_cu.view_proj);
    render_frame(u_cu); readback_and_save("forest_closeup.png", rgba);

    // Shot 3: Elevated 3/4 Overview filling 100% of frame with undulating closed canopy (286 oaks + conical pines)
    float y_ov = forest_terrain_y(11.5f, 13.5f);
    simd::float3 ov_eye = simd::make_float3(11.5f, y_ov + 24.5f, 13.5f);
    simd::float3 ov_tgt = simd::make_float3(-2.0f, -0.5f, -24.0f);
    ForestUniforms u_ov = make_forest_uniforms(all_trees, ov_eye, ov_tgt, 42.0f, 0.65f, 0.0068f, 48.0f, simd::make_float3(0.62f, 0.46f, -0.64f), 28.0f, 2.55f);
    prepare_view(ov_eye, u_ov.view_proj);
    render_frame(u_ov); readback_and_save("forest_overview.png", rgba);

    write_forest_metrics_json(outDir + "/forest_metrics.json", fm);
}
return 0;
}
