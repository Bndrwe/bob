// Bob Procedural Biome Generation — Metal Host R2 (Dual-Cascade Clipmap + Shadow Map + 11v Bezier Grass)
// Compiles once into ~/.cache/bob-biome-bench/biome_host. MIT/Apache-2.0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "arena_image.hpp"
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

static constexpr uint32_t kWidth = 1920, kHeight = 1080;
static constexpr uint32_t kClipSize = 2048, kShadowSize = 2048, kMeshRes = 224;
static constexpr uint32_t kGridW = 544, kGridH = 544, kMaxPerTier = 131072;

struct ClipmapBakeParams {
    simd::float2 origin_xz;
    float span_m;
    uint32_t tex_size, seed;
    float wetness, puddle_level, _pad0;
};

struct GrassFrameUniforms {
    simd::float4x4 view_proj, light_view_proj;
    simd::float4 camera_pos_exp, camera_fwd_time, light_dir_sun, light_col_amb;
    simd::float4 clip_origin_span, near_origin_span, grid_origin_cell;
    simd::float4 sky_right_aspect, sky_up_tanfov;
    simd::uint4  grid_cfg;
    simd::float4 wind_fog_cfg;
    simd::float4 frustum_planes[4];
};

struct DrawIndirectArgs { uint32_t vertexCount, instanceCount, vertexStart, baseInstance; };

static simd::float4x4 make_look_at(simd::float3 eye, simd::float3 target, simd::float3 up,
                                   simd::float3& out_r, simd::float3& out_u, simd::float3& out_f) {
    out_f = simd::normalize(target - eye);
    out_r = simd::normalize(simd::cross(out_f, up));
    out_u = simd::cross(out_r, out_f);
    simd::float4x4 m = matrix_identity_float4x4;
    m.columns[0] = simd::make_float4(out_r.x, out_u.x, -out_f.x, 0.0f);
    m.columns[1] = simd::make_float4(out_r.y, out_u.y, -out_f.y, 0.0f);
    m.columns[2] = simd::make_float4(out_r.z, out_u.z, -out_f.z, 0.0f);
    m.columns[3] = simd::make_float4(-simd::dot(out_r, eye), -simd::dot(out_u, eye), simd::dot(out_f, eye), 1.0f);
    return m;
}

static simd::float4x4 make_persp(float fov_deg, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f);
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(f / aspect, 0, 0, 0);
    m.columns[1] = simd::make_float4(0, f, 0, 0);
    m.columns[2] = simd::make_float4(0, 0, zf / (zn - zf), -1.0f);
    m.columns[3] = simd::make_float4(0, 0, (zn * zf) / (zn - zf), 0);
    return m;
}

static simd::float4x4 make_ortho(float l, float r, float b, float t, float zn, float zf) {
    simd::float4x4 m = {};
    m.columns[0] = simd::make_float4(2.0f / (r - l), 0, 0, 0);
    m.columns[1] = simd::make_float4(0, 2.0f / (t - b), 0, 0);
    m.columns[2] = simd::make_float4(0, 0, 1.0f / (zn - zf), 0);
    m.columns[3] = simd::make_float4(-(r + l) / (r - l), -(t + b) / (t - b), zn / (zn - zf), 1.0f);
    return m;
}

static simd::float4 norm_plane(simd::float4 p) {
    float len = simd::length(simd::make_float3(p.x, p.y, p.z));
    return (len > 1e-6f) ? (p / len) : p;
}

static GrassFrameUniforms make_frame_uniforms(simd::float3 eye, simd::float3 target, float fov_deg,
                                              float wind_t, uint32_t seed,
                                              simd::float2 clip_orig, float clip_span,
                                              simd::float2 near_orig, float near_span) {
    simd::float3 r, u, f;
    float aspect = (float)kWidth / (float)kHeight;
    simd::float4x4 V = make_look_at(eye, target, simd::make_float3(0, 1, 0), r, u, f);
    simd::float4x4 P = make_persp(fov_deg, aspect, 0.08f, 120.0f);
    simd::float4x4 VP = simd_mul(P, V);

    auto row = [&](int i) {
        return simd::make_float4(VP.columns[0][i], VP.columns[1][i], VP.columns[2][i], VP.columns[3][i]);
    };
    simd::float4 r0 = row(0), r1 = row(1), r3 = row(3);

    // Low golden-hour sun casting long dramatic shadows across flagstones
    simd::float3 sun_d = simd::normalize(simd::make_float3(0.56f, 0.28f, -0.78f));
    simd::float3 shd_ctr = simd::make_float3(0.0f, 0.35f, -2.0f);
    simd::float3 lr, lu, lf;
    simd::float4x4 LV = make_look_at(shd_ctr + sun_d * 14.0f, shd_ctr, simd::make_float3(0, 1, 0), lr, lu, lf);
    simd::float4x4 LP = make_ortho(-6.2f, 6.2f, -6.2f, 6.2f, 1.0f, 30.0f);

    GrassFrameUniforms g = {};
    g.view_proj        = VP;
    g.light_view_proj  = simd_mul(LP, LV);
    g.camera_pos_exp   = simd::make_float4(eye.x, eye.y, eye.z, 1.34f);
    g.camera_fwd_time  = simd::make_float4(f.x, f.y, f.z, wind_t);
    g.light_dir_sun    = simd::make_float4(sun_d.x, sun_d.y, sun_d.z, 7.8f);
    g.light_col_amb    = simd::make_float4(1.00f, 0.70f, 0.36f, 0.44f);
    g.clip_origin_span = simd::make_float4(clip_orig.x, clip_orig.y, clip_span, 1.0f / clip_span);
    g.near_origin_span = simd::make_float4(near_orig.x, near_orig.y, near_span, 1.0f / near_span);
    float grid_span    = 15.0f;
    float cell_m       = grid_span / (float)kGridW;
    g.grid_origin_cell = simd::make_float4(eye.x - grid_span * 0.5f, eye.z - grid_span * 0.86f, cell_m, 16.5f);
    g.sky_right_aspect = simd::make_float4(r.x, r.y, r.z, aspect);
    g.sky_up_tanfov    = simd::make_float4(u.x, u.y, u.z, std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f));
    g.grid_cfg         = simd::make_uint4(kGridW, kGridH, kMaxPerTier, seed);
    g.wind_fog_cfg     = simd::make_float4(0.85f, 0.52f, 0.20f, 0.024f); // Crisp warm horizon haze
    g.frustum_planes[0] = norm_plane(r3 + r0);
    g.frustum_planes[1] = norm_plane(r3 - r0);
    g.frustum_planes[2] = norm_plane(r3 + r1);
    g.frustum_planes[3] = norm_plane(r3 - r1);
    return g;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - (double)lo);
}

int main(int argc, const char** argv) {
@autoreleasepool {
    std::string fieldLibPath, grassLibPath, outDir;
    uint32_t seed = 42u;
    float wetness = 0.58f, puddle = 0.36f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--field-lib") fieldLibPath = argv[i + 1];
        else if (a == "--grass-lib") grassLibPath = argv[i + 1];
        else if (a == "--out") outDir = argv[i + 1];
        else if (a == "--seed") seed = (uint32_t)std::stoul(argv[i + 1]);
        else if (a == "--wetness") wetness = std::stof(argv[i + 1]);
        else if (a == "--puddle") puddle = std::stof(argv[i + 1]);
    }
    if (fieldLibPath.empty() || grassLibPath.empty() || outDir.empty()) return 2;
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

    auto mkC = [&](id<MTLLibrary> lib, NSString* n) {
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) { std::cerr << "Missing kernel " << n.UTF8String << "\n"; std::exit(1); }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) { std::cerr << "PSO fail " << n.UTF8String << "\n"; std::exit(1); }
        return p;
    };
    auto mkR = [&](NSString* vs, NSString* fs, bool hasCol) {
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [grassLib newFunctionWithName:vs];
        if (fs) d.fragmentFunction = [grassLib newFunctionWithName:fs];
        if (hasCol) d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
        if (!p) { std::cerr << "Render PSO fail " << vs.UTF8String << "\n"; std::exit(1); }
        return p;
    };

    id<MTLComputePipelineState> psoBake    = mkC(fieldLib, @"cs_bake_surface_clipmap");
    id<MTLComputePipelineState> psoClear   = mkC(grassLib, @"cs_clear_indirect");
    id<MTLComputePipelineState> psoScatter = mkC(grassLib, @"cs_scatter_grass");
    id<MTLRenderPipelineState>  psoGndShd  = mkR(@"vs_ground_shadow", nil, false);
    id<MTLRenderPipelineState>  psoGrsShd  = mkR(@"vs_grass_shadow", nil, false);
    id<MTLRenderPipelineState>  psoGround  = mkR(@"vs_ground", @"fs_ground", true);
    id<MTLRenderPipelineState>  psoGrass   = mkR(@"vs_grass_blade", @"fs_grass_blade", true);
    id<MTLRenderPipelineState>  psoSky     = mkR(@"vs_sky", @"fs_sky", true);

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

    id<MTLCommandQueue> q = [dev newCommandQueue];
    simd::float2 clipOrig = simd::make_float2(-8.0f, -12.0f), nearOrig = simd::make_float2(-2.0f, -2.6f);
    float clipSpan = 16.0f, nearSpan = 4.6f;

    // 1. Bake Dual-Cascade Surface Clipmap ONCE at startup (Far 7.8mm/tx + Near 2.2mm/tx)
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

    auto run_shadow = [&](const GrassFrameUniforms& u, bool withGrass) -> double {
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
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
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

    std::vector<uint8_t> rgba((size_t)kWidth * kHeight * 4);
    auto save_shot = [&](const std::string& name) {
        [colTex getBytes:rgba.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
        save_rgba_png(outDir + "/" + name, rgba.data(), kWidth, kHeight);
    };

    GrassFrameUniforms u_oblique = make_frame_uniforms(
        simd::make_float3(1.02f, 1.32f, 3.25f), simd::make_float3(-0.24f, -0.68f, -2.85f), 42.0f, 1.25f, seed, clipOrig, clipSpan, nearOrig, nearSpan);
    run_shadow(u_oblique, false);
    run_ground(u_oblique);
    save_shot("pass_a_layer1.png");

    run_grass_compute(u_oblique);
    run_shadow(u_oblique, true);
    run_ground(u_oblique);
    run_grass_draw(u_oblique);
    save_shot("pass_b_layer2_oblique.png");

    auto* a_ptr = (DrawIndirectArgs*)argsBuf.contents;
    uint32_t blades_near = a_ptr[0].instanceCount, blades_mid = a_ptr[1].instanceCount, blades_far = a_ptr[2].instanceCount;
    uint32_t blades_total = blades_near + blades_mid + blades_far;

    GrassFrameUniforms u_close = make_frame_uniforms(
        simd::make_float3(0.58f, 0.50f, 1.85f), simd::make_float3(0.02f, -0.24f, -0.75f), 38.0f, 1.25f, seed, clipOrig, clipSpan, nearOrig, nearSpan);
    run_grass_compute(u_close);
    run_shadow(u_close, true);
    run_ground(u_close);
    run_grass_draw(u_close);
    save_shot("pass_b_layer2_closeup.png");

    // Benchmark 60 frames @ 100% 1080p (10 warmup + 60 timed)
    for (int w = 0; w < 10; ++w) { run_grass_compute(u_oblique); run_shadow(u_oblique, true); run_ground(u_oblique); run_grass_draw(u_oblique); }
    std::vector<double> t_gnd, t_shd, t_cs, t_drw, t_tot;
    t_gnd.reserve(60); t_shd.reserve(60); t_cs.reserve(60); t_drw.reserve(60); t_tot.reserve(60);
    for (int f = 0; f < 60; ++f) {
        u_oblique.camera_fwd_time.w = 1.25f + (float)f * 0.0167f;
        double mc = run_grass_compute(u_oblique), ms = run_shadow(u_oblique, true), mg = run_ground(u_oblique), md = run_grass_draw(u_oblique);
        t_gnd.push_back(mg); t_shd.push_back(ms); t_cs.push_back(mc); t_drw.push_back(md); t_tot.push_back(mg + ms + mc + md);
    }
    auto avg_of = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size(); };

    std::ofstream(outDir + "/biome_metrics.json") << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"gpu_device\": \"" << dev.name.UTF8String << "\",\n"
        << "  \"resolution\": \"1920x1080\",\n"
        << "  \"clipmap_bake_ms\": " << bake_ms << ",\n"
        << "  \"ground_avg_ms\": " << avg_of(t_gnd) << ", \"ground_p95_ms\": " << percentile(t_gnd, 95.0) << ",\n"
        << "  \"shadow_avg_ms\": " << avg_of(t_shd) << ", \"shadow_p95_ms\": " << percentile(t_shd, 95.0) << ",\n"
        << "  \"grass_compute_avg_ms\": " << avg_of(t_cs) << ", \"grass_compute_p95_ms\": " << percentile(t_cs, 95.0) << ",\n"
        << "  \"grass_draw_avg_ms\": " << avg_of(t_drw) << ", \"grass_draw_p95_ms\": " << percentile(t_drw, 95.0) << ",\n"
        << "  \"total_avg_ms\": " << avg_of(t_tot) << ", \"total_p95_ms\": " << percentile(t_tot, 95.0) << ",\n"
        << "  \"visible_blades\": " << blades_total << ",\n"
        << "  \"blades_near_11v\": " << blades_near << ", \"blades_mid_5v\": " << blades_mid << ", \"blades_far_3v\": " << blades_far << "\n"
        << "}\n";
}
return 0;
}
