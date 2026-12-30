// Bob Procedural Biome Generation — Metal Host Onda 3C (Natural Props + AAA Botanical Polish)
// Compiles once into ~/.cache/bob-biome-bench/biome_host. MIT/Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
#include "biome_host_math.hpp"
#include "biome_props_mesh.hpp"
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
    std::string fieldLibPath, grassLibPath, propsLibPath, leavesLibPath, propMatLibPath, outDir;
    uint32_t seed = 42u;
    float wetness = 0.62f, puddle = 0.42f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--field-lib") fieldLibPath = argv[i + 1];
        else if (a == "--grass-lib") grassLibPath = argv[i + 1];
        else if (a == "--props-lib") propsLibPath = argv[i + 1];
        else if (a == "--leaves-lib") leavesLibPath = argv[i + 1];
        else if (a == "--prop-mat-lib") propMatLibPath = argv[i + 1];
        else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--wetness") wetness = std::stof(argv[i + 1]);
        else if (a == "--puddle") puddle = std::stof(argv[i + 1]);
    }
    if (fieldLibPath.empty() || grassLibPath.empty() || propsLibPath.empty() || leavesLibPath.empty() || propMatLibPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
        if (!l) { std::cerr << "Failed to load " << p << "\n"; std::exit(1); }
        return l;
    };
    id<MTLLibrary> fieldLib = loadLib(fieldLibPath), grassLib = loadLib(grassLibPath);
    id<MTLLibrary> propsLib = loadLib(propsLibPath), leavesLib = loadLib(leavesLibPath), propMatLib = loadLib(propMatLibPath);

    auto mkC = [&](id<MTLLibrary> lib, NSString* n) {
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing kernel " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "PSO fail " << n.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    auto mkR = [&](id<MTLLibrary> lib, NSString* vs, NSString* fs, bool hasCol) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs]; if (fs) d.fragmentFunction = [lib newFunctionWithName:fs];
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    id<MTLComputePipelineState> psoBake = mkC(fieldLib, @"cs_bake_surface_clipmap"), psoBakeMat = mkC(propMatLib, @"cs_bake_prop_materials");
    id<MTLComputePipelineState> psoClear = mkC(grassLib, @"cs_clear_indirect"), psoScatter = mkC(grassLib, @"cs_scatter_grass");
    id<MTLComputePipelineState> psoPropClear = mkC(propsLib, @"cs_clear_props_indirect"), psoPropScatter = mkC(propsLib, @"cs_scatter_props");
    id<MTLComputePipelineState> psoLeafClear = mkC(leavesLib, @"cs_clear_leaf_indirect"), psoLeafInit = mkC(leavesLib, @"cs_init_loose_leaves");
    id<MTLComputePipelineState> psoLeafUpdate = mkC(leavesLib, @"cs_update_loose_leaves");
    id<MTLRenderPipelineState> psoGndShd = mkR(grassLib, @"vs_ground_shadow", nil, false), psoGrsShd = mkR(grassLib, @"vs_grass_shadow", nil, false);
    id<MTLRenderPipelineState> psoPropShd = mkR(propsLib, @"vs_prop_shadow", nil, false), psoLeafShd = mkR(leavesLib, @"vs_loose_leaf_shadow", nil, false);
    id<MTLRenderPipelineState> psoGround = mkR(grassLib, @"vs_ground", @"fs_ground", true), psoGrass = mkR(grassLib, @"vs_grass_blade", @"fs_grass_blade", true);
    id<MTLRenderPipelineState> psoProps = mkR(propsLib, @"vs_prop", @"fs_prop", true), psoLeaves = mkR(leavesLib, @"vs_loose_leaf", @"fs_loose_leaf", true);
    id<MTLRenderPipelineState> psoSky = mkR(grassLib, @"vs_sky", @"fs_sky", true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO; id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];
    MTLSamplerDescriptor* lsd = [MTLSamplerDescriptor new];
    lsd.minFilter = lsd.magFilter = MTLSamplerMinMagFilterLinear; lsd.mipFilter = MTLSamplerMipFilterLinear;
    lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:lsd];
    lsd.maxAnisotropy = 8; id<MTLSamplerState> anisoSamp = [dev newSamplerStateWithDescriptor:lsd];
    lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeMirrorRepeat;
    id<MTLSamplerState> repSamp = [dev newSamplerStateWithDescriptor:lsd];
    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest; ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> shdSamp = [dev newSamplerStateWithDescriptor:ssd];

    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip];
        td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td];
    };
    MTLTextureUsage rw = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> colTex = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> depTex = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> shdTex = mkT(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> clipTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> clipTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> nearTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> nearTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> farTex0  = mkT(MTLPixelFormatRGBA8Unorm, kFarClipSize, kFarClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> farTex1  = mkT(MTLPixelFormatRGBA16Float, kFarClipSize, kFarClipSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> barkT0 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> barkT1 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> granT0 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> granT1 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> mossT0 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);
    id<MTLTexture> mossT1 = mkT(MTLPixelFormatRGBA8Unorm, kPropMatSize, kPropMatSize, YES, rw, MTLStorageModePrivate);

    id<MTLBuffer> instBuf = [dev newBufferWithLength:(size_t)kMaxPerTier * 3 * 64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> argsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) * 3 options:MTLResourceStorageModeShared];
    id<MTLBuffer> impBuf = [dev newBufferWithLength:sizeof(InteractionImpulse) * kMaxImpulses options:MTLResourceStorageModeShared];
    id<MTLBuffer> leafBuf = [dev newBufferWithLength:(size_t)kLeafCount * 64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> leafVisBuf = [dev newBufferWithLength:(size_t)kLeafCount * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> leafArgsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) options:MTLResourceStorageModeShared];
    PropMeshLibrary pmesh = build_procedural_prop_library();
    id<MTLBuffer> propVertBuf = [dev newBufferWithBytes:pmesh.vertices.data() length:pmesh.vertices.size() * sizeof(PropVertex) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propIdxBuf = [dev newBufferWithBytes:pmesh.indices.data() length:pmesh.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propRangeBuf = [dev newBufferWithBytes:pmesh.ranges length:sizeof(pmesh.ranges) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propInstBuf = [dev newBufferWithLength:(size_t)kNumPropBuckets * kMaxPerPropBucket * 64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> propArgsBuf = [dev newBufferWithLength:sizeof(DrawIndexedIndirectArgs) * kNumPropBuckets options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    simd::float2 clipOrig = simd::make_float2(-18.0f, -32.0f), nearOrig = simd::make_float2(-4.0f, -6.5f), farOrig = simd::make_float2(-120.0f, -215.0f);
    float clipSpan = 36.0f, nearSpan = 8.0f, farSpan = 240.0f;

    // 1. Bake 3-Cascade Surface Clipmap + 3 Procedural Prop Material LUTs (tree_bark, granite, moss) ONCE at startup
    double bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoBake];
        auto bakeOne = [&](simd::float2 org, float sp, uint32_t sz, id<MTLTexture> t0, id<MTLTexture> t1) {
            ClipmapBakeParams bp = { org, sp, sz, seed, wetness, puddle, 0.0f };
            [ce setBytes:&bp length:sizeof(bp) atIndex:2]; [ce setTexture:t0 atIndex:0]; [ce setTexture:t1 atIndex:1];
            [ce dispatchThreads:MTLSizeMake(sz, sz, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        };
        bakeOne(clipOrig, clipSpan, kClipSize, clipTex0, clipTex1);
        bakeOne(nearOrig, nearSpan, kClipSize, nearTex0, nearTex1);
        bakeOne(farOrig,  farSpan,  kFarClipSize, farTex0, farTex1);
        [ce setComputePipelineState:psoBakeMat];
        auto bakeMat = [&](uint32_t mid, id<MTLTexture> t0, id<MTLTexture> t1) {
            PropMatBakeParams mp = { kPropMatSize, seed, mid, 0u };
            [ce setBytes:&mp length:sizeof(mp) atIndex:2]; [ce setTexture:t0 atIndex:0]; [ce setTexture:t1 atIndex:1];
            [ce dispatchThreads:MTLSizeMake(kPropMatSize, kPropMatSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        };
        bakeMat(0u, barkT0, barkT1); bakeMat(1u, granT0, granT1); bakeMat(2u, mossT0, mossT1);
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        for (id<MTLTexture> t in @[clipTex0, clipTex1, nearTex0, nearTex1, farTex0, farTex1, barkT0, barkT1, granT0, granT1, mossT0, mossT1])
            [be generateMipmapsForTexture:t];
        [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    auto init_leaves = [&](const LeafFrameUniforms& lu) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoLeafInit]; [ce setBytes:&lu length:sizeof(lu) atIndex:3];
        [ce setBuffer:leafBuf offset:0 atIndex:4]; [ce setTexture:clipTex1 atIndex:0]; [ce setTexture:farTex1 atIndex:1]; [ce setSamplerState:linSamp atIndex:0];
        [ce dispatchThreads:MTLSizeMake(kLeafCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };

    auto run_grass_compute = [&](const GrassFrameUniforms& u) -> double {
        simd::float3 eye = u.camera_pos_exp.xyz, fwd = u.camera_fwd_time.xyz;
        GrassCascadeParams c0 = make_grass_cascade(eye, fwd, 352, 352, 0.060f, 0.25f, 18.0f, 0u);
        GrassCascadeParams c1 = make_grass_cascade(eye, fwd, 264, 264, 0.168f, 16.0f, 55.0f, 1u);
        GrassCascadeParams c2 = make_grass_cascade(eye, fwd, 240, 240, 0.490f, 48.0f, 170.0f, 2u);
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoClear]; [ce setBuffer:argsBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
        [ce setComputePipelineState:psoScatter]; [ce setBytes:&u length:sizeof(u) atIndex:3];
        [ce setBuffer:instBuf offset:0 atIndex:5]; [ce setBuffer:argsBuf offset:0 atIndex:6];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setTexture:farTex0 atIndex:2]; [ce setTexture:farTex1 atIndex:3];
        [ce setSamplerState:linSamp atIndex:0];
        for (const GrassCascadeParams& cc : { c0, c1, c2 }) {
            [ce setBytes:&cc length:sizeof(cc) atIndex:4];
            [ce dispatchThreads:MTLSizeMake(cc.base_cell_dims.z, cc.base_cell_dims.w, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto make_prop_cfg = [&](const GrassFrameUniforms& u, float cell_m, float dmin, float dmax, bool is_far) -> PropScatterConfig {
        float span = (float)kPropGridW * cell_m;
        simd::float2 f_xz = simd::make_float2(u.camera_fwd_time.x, u.camera_fwd_time.z);
        float fl = simd::length(f_xz); f_xz = (fl > 1e-4f) ? (f_xz / fl) : simd::make_float2(0.0f, -1.0f);
        simd::float2 ctr = simd::make_float2(u.camera_pos_exp.x, u.camera_pos_exp.z) + f_xz * (span * 0.42f);
        return { simd::make_float4(ctr.x - span * 0.5f, ctr.y - span * 0.5f, cell_m, dmax),
                 simd::make_uint4(kPropGridW, kPropGridH, kMaxPerPropBucket, seed),
                 simd::make_float4(dmin, is_far ? 1.0f : 0.0f, 0.0f, 0.0f) };
    };

    PropScatterConfig lastPropCfg = {};
    auto run_props_compute = [&](const GrassFrameUniforms& u) -> double {
        PropScatterConfig pcNear = make_prop_cfg(u, 0.14f, 0.35f, 28.0f, false);
        PropScatterConfig pcFar  = make_prop_cfg(u, 0.65f, 26.0f, 102.0f, true);
        lastPropCfg = pcNear;
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoPropClear]; [ce setBuffer:propRangeBuf offset:0 atIndex:2]; [ce setBuffer:propArgsBuf offset:0 atIndex:3];
        [ce dispatchThreads:MTLSizeMake(kNumPropBuckets, 1, 1) threadsPerThreadgroup:MTLSizeMake(kNumPropBuckets, 1, 1)];
        [ce setComputePipelineState:psoPropScatter]; [ce setBytes:&u length:sizeof(u) atIndex:4];
        [ce setBuffer:propInstBuf offset:0 atIndex:6]; [ce setBuffer:propArgsBuf offset:0 atIndex:7];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setTexture:farTex0 atIndex:2]; [ce setTexture:farTex1 atIndex:3];
        [ce setSamplerState:linSamp atIndex:0];
        for (const PropScatterConfig& pc : { pcNear, pcFar }) {
            [ce setBytes:&pc length:sizeof(pc) atIndex:5];
            [ce dispatchThreads:MTLSizeMake(kPropGridW, kPropGridH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_leaves_physics = [&](const LeafFrameUniforms& lu) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoLeafClear]; [ce setBuffer:leafArgsBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce setComputePipelineState:psoLeafUpdate]; [ce setBytes:&lu length:sizeof(lu) atIndex:5];
        [ce setBuffer:impBuf offset:0 atIndex:6]; [ce setBuffer:leafBuf offset:0 atIndex:7];
        [ce setBuffer:leafVisBuf offset:0 atIndex:8]; [ce setBuffer:leafArgsBuf offset:0 atIndex:9];
        [ce setTexture:clipTex1 atIndex:2]; [ce setTexture:farTex1 atIndex:3]; [ce setSamplerState:linSamp atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kLeafCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_shadow = [&](const GrassFrameUniforms& u, const LeafFrameUniforms& lu) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shdTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:sp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoGndShd]; uint32_t mres = kMeshResNear;
        [re setVertexBytes:&mres length:sizeof(mres) atIndex:16]; [re setVertexBytes:&u length:sizeof(u) atIndex:17];
        [re setVertexTexture:clipTex1 atIndex:5]; [re setVertexSamplerState:linSamp atIndex:2];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResNear * kMeshResNear * 6];
        [re setRenderPipelineState:psoGrsShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:8];
        [re setVertexBuffer:instBuf offset:0 atIndex:9]; [re setVertexBuffer:impBuf offset:0 atIndex:10];
        for (uint32_t t = 0; t < 2; ++t) {
            [re setVertexBytes:&t length:sizeof(t) atIndex:7];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
        }
        [re setRenderPipelineState:psoPropShd]; [re setVertexBytes:&u length:sizeof(u) atIndex:9];
        [re setVertexBytes:&lastPropCfg length:sizeof(lastPropCfg) atIndex:10];
        [re setVertexBuffer:propVertBuf offset:0 atIndex:11]; [re setVertexBuffer:propInstBuf offset:0 atIndex:12];
        [re setVertexBuffer:impBuf offset:0 atIndex:13];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            [re setVertexBytes:&b length:sizeof(b) atIndex:8];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                          indexBuffer:propIdxBuf indexBufferOffset:0
                       indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
        }
        [re setRenderPipelineState:psoLeafShd]; [re setVertexBytes:&lu length:sizeof(lu) atIndex:10];
        [re setVertexBuffer:leafBuf offset:0 atIndex:11]; [re setVertexBuffer:leafVisBuf offset:0 atIndex:12];
        [re drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:leafArgsBuf indirectBufferOffset:0];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_ground = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore; rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.25, 0.3, 1.0);
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore; rp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGround]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:19]; [re setVertexSamplerState:linSamp atIndex:3];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:20];
        [re setFragmentTexture:clipTex0 atIndex:7]; [re setFragmentTexture:clipTex1 atIndex:8];
        [re setFragmentTexture:nearTex0 atIndex:9]; [re setFragmentTexture:nearTex1 atIndex:10];
        [re setFragmentTexture:farTex0 atIndex:11]; [re setFragmentTexture:farTex1 atIndex:12]; [re setFragmentTexture:shdTex atIndex:13];
        [re setFragmentSamplerState:anisoSamp atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:5];
        GroundEntryParams epN = { kMeshResNear, 0u }, epF = { kMeshResFar, 1u };
        [re setVertexBytes:&epN length:sizeof(epN) atIndex:18]; [re setVertexTexture:clipTex1 atIndex:6];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResNear * kMeshResNear * 6];
        [re setVertexBytes:&epF length:sizeof(epF) atIndex:18]; [re setVertexTexture:farTex1 atIndex:6];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshResFar * kMeshResFar * 6];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:21];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_grass_draw = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGrass]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:12]; [re setVertexBuffer:instBuf offset:0 atIndex:13]; [re setVertexBuffer:impBuf offset:0 atIndex:14];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:15]; [re setFragmentTexture:shdTex atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t t = 0; t < 3; ++t) {
            [re setVertexBytes:&t length:sizeof(t) atIndex:11];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_props_and_leaves_draw = [&](const GrassFrameUniforms& u, const LeafFrameUniforms& lu, double& out_leaf_draw_ms) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad; rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoProps]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:15]; [re setVertexBytes:&lastPropCfg length:sizeof(lastPropCfg) atIndex:16];
        [re setVertexBuffer:propVertBuf offset:0 atIndex:17]; [re setVertexBuffer:propInstBuf offset:0 atIndex:18]; [re setVertexBuffer:impBuf offset:0 atIndex:19];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:20];
        [re setFragmentTexture:shdTex atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:1];
        [re setFragmentTexture:barkT0 atIndex:5]; [re setFragmentTexture:barkT1 atIndex:6];
        [re setFragmentTexture:granT0 atIndex:7]; [re setFragmentTexture:granT1 atIndex:8];
        [re setFragmentTexture:mossT0 atIndex:9]; [re setFragmentTexture:mossT1 atIndex:10];
        [re setFragmentSamplerState:repSamp atIndex:2];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            [re setVertexBytes:&b length:sizeof(b) atIndex:14];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                          indexBuffer:propIdxBuf indexBufferOffset:0
                       indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double props_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        MTLRenderPassDescriptor* rp2 = [MTLRenderPassDescriptor renderPassDescriptor];
        rp2.colorAttachments[0].texture = colTex; rp2.colorAttachments[0].loadAction = MTLLoadActionLoad; rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp2.depthAttachment.texture = depTex; rp2.depthAttachment.loadAction = MTLLoadActionLoad; rp2.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> re2 = [cb2 renderCommandEncoderWithDescriptor:rp2];
        [re2 setRenderPipelineState:psoLeaves]; [re2 setDepthStencilState:dsOn]; [re2 setCullMode:MTLCullModeNone];
        [re2 setVertexBytes:&lu length:sizeof(lu) atIndex:13]; [re2 setVertexBuffer:leafBuf offset:0 atIndex:14]; [re2 setVertexBuffer:leafVisBuf offset:0 atIndex:15];
        [re2 setFragmentBytes:&lu length:sizeof(lu) atIndex:16]; [re2 setFragmentTexture:shdTex atIndex:4]; [re2 setFragmentSamplerState:shdSamp atIndex:2];
        [re2 drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:leafArgsBuf indirectBufferOffset:0];
        [re2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
        out_leaf_draw_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
        return props_ms;
    };

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4);
    auto render_scene = [&](simd::float3 eye, simd::float3 target, float fov, float wind_t,
                            simd::float3 player_pos, float imp_side, float fog_d, int leaf_steps,
                            const std::string& png_name, GrassFrameUniforms* out_u = nullptr, LeafFrameUniforms* out_lu = nullptr) {
        uint32_t n_imp = build_walk_impulses(player_pos, imp_side, (InteractionImpulse*)impBuf.contents);
        GrassFrameUniforms u = make_frame_uniforms(eye, target, fov, wind_t, seed, clipOrig, clipSpan, nearOrig, nearSpan, farOrig, farSpan, player_pos, n_imp, fog_d);
        LeafFrameUniforms lu = make_leaf_uniforms(u, player_pos, 0.022f, n_imp, seed);
        init_leaves(lu);
        for (int s = 0; s < leaf_steps; ++s) { lu.camera_fwd_time.w = wind_t + (float)s * 0.022f; run_leaves_physics(lu); }
        run_grass_compute(u); run_props_compute(u); run_shadow(u, lu); run_ground(u); run_grass_draw(u);
        double ld = 0.0; run_props_and_leaves_draw(u, lu, ld);
        [colTex getBytes:rgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        save_rgba_png(outDir + "/" + png_name, rgba.data(), kWidth, kHeight);
        if (out_u) *out_u = u;
        if (out_lu) *out_lu = lu;
    };

    // Shot 1: Complete Biome Oblique Trail (rich forest floor + valley ridge, zero bare-sky horizon band)
    GrassFrameUniforms u_bench = {}; LeafFrameUniforms lu_bench = {};
    render_scene(simd::make_float3(-0.52f, 1.92f, 3.25f), simd::make_float3(0.35f, -1.05f, -6.50f),
                 42.0f, 1.35f, simd::make_float3(0.45f, 0.25f, -0.5f), 0.75f, 0.0068f, 16,
                 "pass_f_biome_complete_oblique.png", &u_bench, &lu_bench);

    auto* ga = (DrawIndirectArgs*)argsBuf.contents;
    uint32_t blades_lod0 = ga[0].instanceCount, blades_lod1 = ga[1].instanceCount, blades_lod2 = ga[2].instanceCount;
    auto* pa = (DrawIndexedIndirectArgs*)propArgsBuf.contents;
    uint32_t total_props = 0u, bucket_counts[kNumPropBuckets] = {}, props_by_arch[8] = {};
    for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
        bucket_counts[b] = pa[b].instanceCount; total_props += pa[b].instanceCount; props_by_arch[b / kNumPropLods] += pa[b].instanceCount;
    }
    uint32_t vis_leaves = ((DrawIndirectArgs*)leafArgsBuf.contents)[0].instanceCount;

    // Locate sunlit left-bank hero fallen log & hero boulder for crisp golden-hour close-ups
    auto* pinst = (simd::float4*)propInstBuf.contents;
    simd::float3 log_p = simd::make_float3(-1.8f, 0.45f, -2.8f), bld_p = simd::make_float3(-1.6f, 0.45f, -1.6f);
    float log_sc = 1.0f, log_yaw = 0.4f, bld_sc = 1.0f, bld_yaw = 0.0f;
    find_hero_prop(pinst, bucket_counts, 6u, simd::make_float3(-1.8f, 0.45f, -3.2f), log_p, log_sc, log_yaw);
    find_hero_prop(pinst, bucket_counts, 7u, simd::make_float3(-1.6f, 0.45f, -1.6f), bld_p, bld_sc, bld_yaw);

    // Shot 2: Extreme Close-Up on Fallen Log + Top Moss + Base Mushrooms + Ferns + V-Clovers + 3-Profile Grass
    simd::float3 log_dir = simd::normalize(simd::make_float3(approx_trail_x(log_p.z) - log_p.x + 0.35f, 0.0f, 0.92f));
    render_scene(log_p + log_dir * 1.42f + simd::make_float3(0.0f, 0.58f, 0.0f), log_p + simd::make_float3(0.0f, 0.08f, 0.0f),
                 38.0f, 1.40f, log_p + simd::make_float3(0.0f, 0.0f, 2.5f), 0.2f, 0.0082f, 14, "pass_f_closeup_log_mushrooms.png");

    // Shot 3: Close-Up on Sunlit Cleaved Granite Boulder + Lichen/Moss + Wildflowers + Flagstone Edge
    simd::float3 bld_dir = simd::normalize(simd::make_float3(approx_trail_x(bld_p.z) - bld_p.x + 0.55f, 0.0f, 0.95f));
    render_scene(bld_p + bld_dir * 1.45f + simd::make_float3(0.0f, 0.62f, 0.0f), bld_p + simd::make_float3(0.18f, 0.06f, 0.0f),
                 40.0f, 1.45f, bld_p + simd::make_float3(0.0f, 0.0f, 2.5f), 0.2f, 0.0082f, 14, "pass_f_closeup_boulder_flowers.png");

    // Shot 4: Panorama 0 -> 200m+ proving Anti-Pop-In 0-170m remains 100% intact (0 bald ring)
    render_scene(simd::make_float3(1.55f, 4.95f, 5.20f), simd::make_float3(-0.25f, -3.45f, -18.0f),
                 44.0f, 1.35f, simd::make_float3(0.45f, 0.25f, -0.5f), 0.75f, 0.0052f, 16, "pass_f_panorama_200m.png");

    uint32_t near_phys_props = 0u;
    for (uint32_t a = 4; a <= 5; ++a)
        for (uint32_t l = 0; l < kNumPropLods; ++l) {
            uint32_t b = a * kNumPropLods + l, cnt = std::min(pa[b].instanceCount, kMaxPerPropBucket);
            for (uint32_t k = 0; k < cnt; ++k)
                if ((uint32_t)(pinst[(b * kMaxPerPropBucket + k) * 4 + 3].x + 0.5f) >= 16u) ++near_phys_props;
        }

    // Benchmark 60 frames @ 100% 1080p (10 warmup + 60 timed, full Onda 3C oblique biome)
    build_walk_impulses(simd::make_float3(0.45f, 0.25f, -0.5f), 0.75f, (InteractionImpulse*)impBuf.contents);
    init_leaves(lu_bench);
    for (int w = 0; w < 10; ++w) {
        double ld = 0.0;
        run_grass_compute(u_bench); run_props_compute(u_bench); run_leaves_physics(lu_bench);
        run_shadow(u_bench, lu_bench); run_ground(u_bench); run_grass_draw(u_bench);
        run_props_and_leaves_draw(u_bench, lu_bench, ld);
    }
    BiomeBenchResult br = { dev.name.UTF8String, bake_ms, {}, {}, {}, {}, {}, {}, {}, {},
                            blades_lod0, blades_lod1, blades_lod2, total_props, near_phys_props, vis_leaves, {} };
    for (int i = 0; i < 8; ++i) br.props_by_arch[i] = props_by_arch[i];
    for (int f = 0; f < 60; ++f) {
        float t = 1.35f + (float)f * 0.0167f; u_bench.camera_fwd_time.w = t; lu_bench.camera_fwd_time.w = t;
        double mgc = run_grass_compute(u_bench), mpc = run_props_compute(u_bench), mlp = run_leaves_physics(lu_bench);
        double ms = run_shadow(u_bench, lu_bench), mg = run_ground(u_bench), mgd = run_grass_draw(u_bench);
        double mld = 0.0, mpd = run_props_and_leaves_draw(u_bench, lu_bench, mld);
        double mleaf = mlp + mld;
        br.gnd.push_back(mg); br.shd.push_back(ms); br.gcs.push_back(mgc); br.gdrw.push_back(mgd);
        br.pcs.push_back(mpc); br.pdrw.push_back(mpd); br.lphys.push_back(mleaf);
        br.tot.push_back(mg + ms + mgc + mgd + mpc + mpd + mleaf);
    }
    write_biome_metrics_json(outDir + "/biome_metrics.json", br);
}
return 0;
}
