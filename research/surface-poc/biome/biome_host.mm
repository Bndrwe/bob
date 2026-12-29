// Bob Procedural Biome Generation — Metal Host R3 (Layers 1 + 2 + 3 + Unified Shadow Map)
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <simd/simd.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string fieldLibPath, grassLibPath, propsLibPath, outDir;
    uint32_t seed = 42u;
    float wetness = 0.58f, puddle = 0.36f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--field-lib") fieldLibPath = argv[i + 1];
        else if (a == "--grass-lib") grassLibPath = argv[i + 1];
        else if (a == "--props-lib") propsLibPath = argv[i + 1];
        else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--wetness") wetness = std::stof(argv[i + 1]);
        else if (a == "--puddle") puddle = std::stof(argv[i + 1]);
    }
    if (fieldLibPath.empty() || grassLibPath.empty() || propsLibPath.empty() || outDir.empty()) return 2;
    fs::create_directories(outDir);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    auto loadLib = [&](const std::string& p) {
        id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
        if (!l) { std::cerr << "Failed to load " << p << "\n"; std::exit(1); }
        return l;
    };
    id<MTLLibrary> fieldLib = loadLib(fieldLibPath), grassLib = loadLib(grassLibPath), propsLib = loadLib(propsLibPath);

    auto mkC = [&](id<MTLLibrary> lib, NSString* n) {
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing kernel " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "PSO fail " << n.UTF8String << "\n"; std::exit(1); }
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

    id<MTLComputePipelineState> psoBake        = mkC(fieldLib, @"cs_bake_surface_clipmap");
    id<MTLComputePipelineState> psoClear       = mkC(grassLib, @"cs_clear_indirect");
    id<MTLComputePipelineState> psoScatter     = mkC(grassLib, @"cs_scatter_grass");
    id<MTLComputePipelineState> psoPropClear   = mkC(propsLib, @"cs_clear_props_indirect");
    id<MTLComputePipelineState> psoPropScatter = mkC(propsLib, @"cs_scatter_props");
    id<MTLRenderPipelineState>  psoGndShd      = mkR(grassLib, @"vs_ground_shadow", nil, false);
    id<MTLRenderPipelineState>  psoGrsShd      = mkR(grassLib, @"vs_grass_shadow", nil, false);
    id<MTLRenderPipelineState>  psoPropShd     = mkR(propsLib, @"vs_prop_shadow", nil, false);
    id<MTLRenderPipelineState>  psoGround      = mkR(grassLib, @"vs_ground", @"fs_ground", true);
    id<MTLRenderPipelineState>  psoGrass       = mkR(grassLib, @"vs_grass_blade", @"fs_grass_blade", true);
    id<MTLRenderPipelineState>  psoProps       = mkR(propsLib, @"vs_prop", @"fs_prop", true);
    id<MTLRenderPipelineState>  psoSky         = mkR(grassLib, @"vs_sky", @"fs_sky", true);

    MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionLessEqual; ds.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dsOn = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    id<MTLDepthStencilState> dsOff = [dev newDepthStencilStateWithDescriptor:ds];

    MTLSamplerDescriptor* lsd = [MTLSamplerDescriptor new];
    lsd.minFilter = lsd.magFilter = MTLSamplerMinMagFilterLinear; lsd.mipFilter = MTLSamplerMipFilterLinear;
    lsd.sAddressMode = lsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> linSamp = [dev newSamplerStateWithDescriptor:lsd];
    lsd.maxAnisotropy = 8;
    id<MTLSamplerState> anisoSamp = [dev newSamplerStateWithDescriptor:lsd];
    MTLSamplerDescriptor* ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> shdSamp = [dev newSamplerStateWithDescriptor:ssd];

    auto mkT = [&](MTLPixelFormat f, uint32_t w, uint32_t h, bool mip, MTLTextureUsage u, MTLStorageMode s) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mip];
        td.usage = u; td.storageMode = s; return [dev newTextureWithDescriptor:td];
    };
    id<MTLTexture> colTex   = mkT(MTLPixelFormatRGBA8Unorm, kWidth, kHeight, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> depTex   = mkT(MTLPixelFormatDepth32Float, kWidth, kHeight, NO, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    id<MTLTexture> shdTex   = mkT(MTLPixelFormatDepth32Float, kShadowSize, kShadowSize, NO, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, MTLStorageModePrivate);
    id<MTLTexture> clipTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> clipTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> nearTex0 = mkT(MTLPixelFormatRGBA8Unorm, kClipSize, kClipSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
    id<MTLTexture> nearTex1 = mkT(MTLPixelFormatRGBA16Float, kClipSize, kClipSize, YES, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);

    id<MTLBuffer> instBuf = [dev newBufferWithLength:(size_t)kMaxPerTier * 3 * 64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> argsBuf = [dev newBufferWithLength:sizeof(DrawIndirectArgs) * 3 options:MTLResourceStorageModeShared];

    // Startup procedural 3D groundcover mesh library (0 files on disk)
    PropMeshLibrary pmesh = build_procedural_prop_library();
    id<MTLBuffer> propVertBuf  = [dev newBufferWithBytes:pmesh.vertices.data() length:pmesh.vertices.size() * sizeof(PropVertex) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propIdxBuf   = [dev newBufferWithBytes:pmesh.indices.data() length:pmesh.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propRangeBuf = [dev newBufferWithBytes:pmesh.ranges length:sizeof(pmesh.ranges) options:MTLResourceStorageModeShared];
    id<MTLBuffer> propInstBuf  = [dev newBufferWithLength:(size_t)kNumPropBuckets * kMaxPerPropBucket * 64 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> propArgsBuf  = [dev newBufferWithLength:sizeof(DrawIndexedIndirectArgs) * kNumPropBuckets options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    simd::float2 clipOrig = simd::make_float2(-8.0f, -12.0f), nearOrig = simd::make_float2(-2.0f, -2.6f);
    float clipSpan = 16.0f, nearSpan = 4.6f;
    PropScatterConfig propCfg = {
        simd::make_float4(clipOrig.x, clipOrig.y, clipSpan / (float)kPropGridW, 15.5f),
        simd::make_uint4(kPropGridW, kPropGridH, kMaxPerPropBucket, seed)
    };

    // 1. Bake Dual-Cascade Surface Clipmap ONCE at startup
    double bake_ms = 0.0;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoBake];
        ClipmapBakeParams bpFar = { clipOrig, clipSpan, kClipSize, seed, wetness, puddle, 0.0f };
        [ce setBytes:&bpFar length:sizeof(bpFar) atIndex:2];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kClipSize, kClipSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        ClipmapBakeParams bpNear = { nearOrig, nearSpan, kClipSize, seed, wetness, puddle, 0.0f };
        [ce setBytes:&bpNear length:sizeof(bpNear) atIndex:2];
        [ce setTexture:nearTex0 atIndex:0]; [ce setTexture:nearTex1 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(kClipSize, kClipSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:clipTex0]; [be generateMipmapsForTexture:clipTex1];
        [be generateMipmapsForTexture:nearTex0]; [be generateMipmapsForTexture:nearTex1];
        [be endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }

    auto run_grass_compute = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoClear]; [ce setBuffer:argsBuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
        [ce setComputePipelineState:psoScatter];
        [ce setBytes:&u length:sizeof(u) atIndex:3];
        [ce setBuffer:instBuf offset:0 atIndex:4]; [ce setBuffer:argsBuf offset:0 atIndex:5];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setSamplerState:linSamp atIndex:0];
        [ce dispatchThreads:MTLSizeMake(kGridW, kGridH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_props_compute = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:psoPropClear];
        [ce setBuffer:propRangeBuf offset:0 atIndex:2]; [ce setBuffer:propArgsBuf offset:0 atIndex:3];
        [ce dispatchThreads:MTLSizeMake(kNumPropBuckets, 1, 1) threadsPerThreadgroup:MTLSizeMake(kNumPropBuckets, 1, 1)];
        [ce setComputePipelineState:psoPropScatter];
        [ce setBytes:&u length:sizeof(u) atIndex:4]; [ce setBytes:&propCfg length:sizeof(propCfg) atIndex:5];
        [ce setBuffer:propInstBuf offset:0 atIndex:6]; [ce setBuffer:propArgsBuf offset:0 atIndex:7];
        [ce setTexture:clipTex0 atIndex:0]; [ce setTexture:clipTex1 atIndex:1]; [ce setSamplerState:linSamp atIndex:0];
        [ce dispatchThreads:MTLSizeMake(kPropGridW, kPropGridH, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_shadow = [&](const GrassFrameUniforms& u, bool withGrass, bool withProps) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
        sp.depthAttachment.texture = shdTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
        sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:sp];
        [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setRenderPipelineState:psoGndShd];
        uint32_t mres = kMeshRes;
        [re setVertexBytes:&mres length:sizeof(mres) atIndex:13];
        [re setVertexBytes:&u length:sizeof(u) atIndex:14];
        [re setVertexTexture:clipTex1 atIndex:3]; [re setVertexSamplerState:linSamp atIndex:2];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshRes * kMeshRes * 6];
        if (withGrass) {
            [re setRenderPipelineState:psoGrsShd];
            [re setVertexBytes:&u length:sizeof(u) atIndex:7];
            [re setVertexBuffer:instBuf offset:0 atIndex:8];
            for (uint32_t t = 0; t < 2; ++t) {
                [re setVertexBytes:&t length:sizeof(t) atIndex:6];
                [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
            }
        }
        if (withProps) {
            [re setRenderPipelineState:psoPropShd];
            [re setVertexBytes:&u length:sizeof(u) atIndex:9];
            [re setVertexBytes:&propCfg length:sizeof(propCfg) atIndex:10];
            [re setVertexBuffer:propVertBuf offset:0 atIndex:11];
            [re setVertexBuffer:propInstBuf offset:0 atIndex:12];
            for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
                [re setVertexBytes:&b length:sizeof(b) atIndex:8];
                [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                              indexBuffer:propIdxBuf indexBufferOffset:0
                           indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
            }
        }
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
        uint32_t mres = kMeshRes;
        [re setVertexBytes:&mres length:sizeof(mres) atIndex:15];
        [re setVertexBytes:&u length:sizeof(u) atIndex:16];
        [re setVertexTexture:clipTex1 atIndex:4]; [re setVertexSamplerState:linSamp atIndex:3];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:17];
        [re setFragmentTexture:clipTex0 atIndex:5]; [re setFragmentTexture:clipTex1 atIndex:6];
        [re setFragmentTexture:nearTex0 atIndex:7]; [re setFragmentTexture:nearTex1 atIndex:8];
        [re setFragmentTexture:shdTex atIndex:9];
        [re setFragmentSamplerState:anisoSamp atIndex:4]; [re setFragmentSamplerState:shdSamp atIndex:5];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:kMeshRes * kMeshRes * 6];
        [re setRenderPipelineState:psoSky]; [re setDepthStencilState:dsOff];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:18];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_grass_draw = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoGrass]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:10];
        [re setVertexBuffer:instBuf offset:0 atIndex:11];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:12];
        [re setFragmentTexture:shdTex atIndex:2]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t t = 0; t < 3; ++t) {
            [re setVertexBytes:&t length:sizeof(t) atIndex:9];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip indirectBuffer:argsBuf indirectBufferOffset:t * sizeof(DrawIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    auto run_props_draw = [&](const GrassFrameUniforms& u) -> double {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = colTex; rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depTex; rp.depthAttachment.loadAction = MTLLoadActionLoad;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:psoProps]; [re setDepthStencilState:dsOn]; [re setCullMode:MTLCullModeNone];
        [re setVertexBytes:&u length:sizeof(u) atIndex:14];
        [re setVertexBytes:&propCfg length:sizeof(propCfg) atIndex:15];
        [re setVertexBuffer:propVertBuf offset:0 atIndex:16];
        [re setVertexBuffer:propInstBuf offset:0 atIndex:17];
        [re setFragmentBytes:&u length:sizeof(u) atIndex:18];
        [re setFragmentTexture:shdTex atIndex:2]; [re setFragmentSamplerState:shdSamp atIndex:1];
        for (uint32_t b = 0; b < kNumPropBuckets; ++b) {
            [re setVertexBytes:&b length:sizeof(b) atIndex:13];
            [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                          indexBuffer:propIdxBuf indexBufferOffset:0
                       indirectBuffer:propArgsBuf indirectBufferOffset:b * sizeof(DrawIndexedIndirectArgs)];
        }
        [re endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4);
    auto save_shot = [&](const std::string& name) {
        [colTex getBytes:rgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        save_rgba_png(outDir + "/" + name, rgba.data(), kWidth, kHeight);
    };

    GrassFrameUniforms u_oblique = make_frame_uniforms(
        simd::make_float3(0.96f, 1.12f, 2.95f), simd::make_float3(-0.20f, -1.08f, -2.85f), 39.0f, 1.25f, seed, clipOrig, clipSpan, nearOrig, nearSpan);

    // Pass C: Layer 1 + Layer 3 props (silhouettes & ground shadows)
    run_props_compute(u_oblique);
    run_shadow(u_oblique, false, true);
    run_ground(u_oblique);
    run_props_draw(u_oblique);
    save_shot("pass_c_layer3_props.png");

    // Pass D: Complete Biome (Layers 1 + 2 + 3) Oblique
    run_grass_compute(u_oblique);
    run_props_compute(u_oblique);
    run_shadow(u_oblique, true, true);
    run_ground(u_oblique);
    run_grass_draw(u_oblique);
    run_props_draw(u_oblique);
    save_shot("pass_d_biome_complete_oblique.png");

    auto* ga = (DrawIndirectArgs*)argsBuf.contents;
    uint32_t blades_near = ga[0].instanceCount, blades_mid = ga[1].instanceCount, blades_far = ga[2].instanceCount;
    auto* pa = (DrawIndexedIndirectArgs*)propArgsBuf.contents;
    uint32_t sp_cnt[kNumPropArchetypes] = {};
    for (uint32_t a = 0; a < kNumPropArchetypes; ++a)
        for (uint32_t l = 0; l < kNumPropLods; ++l) sp_cnt[a] += pa[a * kNumPropLods + l].instanceCount;
    uint32_t total_props = sp_cnt[0] + sp_cnt[1] + sp_cnt[2] + sp_cnt[3] + sp_cnt[4] + sp_cnt[5];

    // Pass D Closeup: Grazing angle showing fern + clover + mushrooms + twig + grass + flagstones + shadows
    GrassFrameUniforms u_close = make_frame_uniforms(
        simd::make_float3(0.68f, 0.52f, 1.95f), simd::make_float3(-0.52f, -0.24f, -1.05f), 40.0f, 1.25f, seed, clipOrig, clipSpan, nearOrig, nearSpan);
    run_grass_compute(u_close);
    run_props_compute(u_close);
    run_shadow(u_close, true, true);
    run_ground(u_close);
    run_grass_draw(u_close);
    run_props_draw(u_close);
    save_shot("pass_d_biome_complete_closeup.png");

    // Benchmark 60 frames @ 100% 1080p (10 warmup + 60 timed, ALL layers)
    for (int w = 0; w < 10; ++w) {
        run_grass_compute(u_oblique); run_props_compute(u_oblique);
        run_shadow(u_oblique, true, true); run_ground(u_oblique);
        run_grass_draw(u_oblique); run_props_draw(u_oblique);
    }
    std::vector<double> t_gnd, t_shd, t_gcs, t_gdrw, t_pcs, t_pdrw, t_tot;
    for (int f = 0; f < 60; ++f) {
        u_oblique.camera_fwd_time.w = 1.25f + (float)f * 0.0167f;
        double mgc = run_grass_compute(u_oblique), mpc = run_props_compute(u_oblique);
        double ms  = run_shadow(u_oblique, true, true), mg = run_ground(u_oblique);
        double mgd = run_grass_draw(u_oblique), mpd = run_props_draw(u_oblique);
        t_gnd.push_back(mg); t_shd.push_back(ms); t_gcs.push_back(mgc);
        t_gdrw.push_back(mgd); t_pcs.push_back(mpc); t_pdrw.push_back(mpd);
        t_tot.push_back(mg + ms + mgc + mgd + mpc + mpd);
    }
    auto avg = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size(); };

    std::ofstream(outDir + "/biome_metrics.json") << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"gpu_device\": \"" << dev.name.UTF8String << "\",\n"
        << "  \"resolution\": \"1920x1080\",\n"
        << "  \"clipmap_bake_ms\": " << bake_ms << ",\n"
        << "  \"ground_avg_ms\": " << avg(t_gnd) << ", \"ground_p95_ms\": " << percentile(t_gnd, 95.0) << ",\n"
        << "  \"shadow_avg_ms\": " << avg(t_shd) << ", \"shadow_p95_ms\": " << percentile(t_shd, 95.0) << ",\n"
        << "  \"grass_compute_avg_ms\": " << avg(t_gcs) << ", \"grass_draw_avg_ms\": " << avg(t_gdrw) << ",\n"
        << "  \"props_compute_avg_ms\": " << avg(t_pcs) << ", \"props_compute_p95_ms\": " << percentile(t_pcs, 95.0) << ",\n"
        << "  \"props_draw_avg_ms\": " << avg(t_pdrw) << ", \"props_draw_p95_ms\": " << percentile(t_pdrw, 95.0) << ",\n"
        << "  \"total_avg_ms\": " << avg(t_tot) << ", \"total_p95_ms\": " << percentile(t_tot, 95.0) << ",\n"
        << "  \"visible_blades\": " << (blades_near + blades_mid + blades_far) << ",\n"
        << "  \"props_total\": " << total_props << ",\n"
        << "  \"props_fern\": " << sp_cnt[0] << ", \"props_clover\": " << sp_cnt[1] << ",\n"
        << "  \"props_mushroom\": " << sp_cnt[2] << ", \"props_wildflower\": " << sp_cnt[3] << ",\n"
        << "  \"props_twig\": " << sp_cnt[4] << ", \"props_pebble\": " << sp_cnt[5] << ",\n"
        << "  \"props_mushroom_flower\": " << (sp_cnt[2] + sp_cnt[3]) << ", \"props_twig_pebble\": " << (sp_cnt[4] + sp_cnt[5]) << "\n"
        << "}\n";
}
return 0;
}
