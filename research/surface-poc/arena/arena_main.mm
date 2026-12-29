// =============================================================================
// Aethera Procedural Material Surface Research — Worker F (Iteration 2)
// Standalone Apple M4 Pro Metal Material Arena & 1024px GPU-Baked Cache Benchmark
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "arena_geom.hpp"
#include "arena_image.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct GpuMesh {
    id<MTLBuffer> src_verts = nil;
    id<MTLBuffer> dst_verts = nil;
    id<MTLBuffer> indices   = nil;
    uint32_t      vertex_count = 0;
    uint32_t      index_count  = 0;
    size_t        allocated_bytes = 0;
};

struct MaterialCache1024 {
    id<MTLTexture> albedo_rough = nil;
    id<MTLTexture> sg_cavity    = nil;
    id<MTLTexture> height       = nil;
    size_t         allocated_bytes = 0;
    double         bake_ms = 0.0;
};

static GpuMesh upload_mesh(id<MTLDevice> dev, const CpuMesh& cpu) {
    GpuMesh gm;
    gm.vertex_count = (uint32_t)cpu.vertices.size();
    gm.index_count  = (uint32_t)cpu.indices.size();
    gm.src_verts = [dev newBufferWithBytes:cpu.vertices.data() length:cpu.vertices.size() * sizeof(VertexIn) options:MTLResourceStorageModeShared];
    gm.dst_verts = [dev newBufferWithLength:cpu.vertices.size() * sizeof(DisplacedVertex) options:MTLResourceStorageModePrivate];
    gm.indices   = [dev newBufferWithBytes:cpu.indices.data() length:cpu.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    gm.allocated_bytes = gm.src_verts.allocatedSize + gm.dst_verts.allocatedSize + gm.indices.allocatedSize;
    return gm;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        std::string metallib_path = "/tmp/bob-runs/surface-arena/arena.metallib";
        std::string out_dir       = "/tmp/bob-runs/surface-arena";
        bool run_renders = true, run_bench = true;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--metallib" && i + 1 < argc) metallib_path = argv[++i];
            else if (arg == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (arg == "--bench-only") run_renders = false;
            else if (arg == "--renders-only") run_bench = false;
        }

        fs::create_directories(out_dir + "/renders");
        fs::create_directories(out_dir + "/seq_light");
        fs::create_directories(out_dir + "/seq_cam60");

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { std::cerr << "ERROR: No Metal GPU device found.\n"; return 1; }
        std::cout << "[Arena R2] GPU: " << device.name.UTF8String
                  << " | UnifiedMem: " << (device.hasUnifiedMemory ? "YES" : "NO")
                  << " | MaxWorkingSet: " << (device.recommendedMaxWorkingSetSize / (1024 * 1024)) << " MB\n";

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
        id<MTLLibrary> library = [device newLibraryWithURL:libURL error:&err];
        if (!library) { std::cerr << "ERROR loading metallib\n"; return 1; }

        auto makeCompute = [&](NSString* name) -> id<MTLComputePipelineState> {
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&e];
            if (!pso) { std::cerr << "PSO error: " << name.UTF8String << "\n"; std::exit(1); }
            return pso;
        };

        id<MTLComputePipelineState> psoBake1024 = makeCompute(@"cs_bake_material_1024");
        id<MTLComputePipelineState> psoDisplace = makeCompute(@"cs_displace_mesh");

        MTLRenderPipelineDescriptor* shadowDesc = [MTLRenderPipelineDescriptor new];
        shadowDesc.vertexFunction = [library newFunctionWithName:@"vs_shadow"];
        shadowDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> psoShadow = [device newRenderPipelineStateWithDescriptor:shadowDesc error:&err];

        MTLRenderPipelineDescriptor* arenaDesc = [MTLRenderPipelineDescriptor new];
        arenaDesc.vertexFunction   = [library newFunctionWithName:@"vs_arena"];
        arenaDesc.fragmentFunction = [library newFunctionWithName:@"fs_arena"];
        arenaDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        arenaDesc.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> psoArena = [device newRenderPipelineStateWithDescriptor:arenaDesc error:&err];

        MTLRenderPipelineDescriptor* skyDesc = [MTLRenderPipelineDescriptor new];
        skyDesc.vertexFunction   = [library newFunctionWithName:@"vs_sky"];
        skyDesc.fragmentFunction = [library newFunctionWithName:@"fs_sky"];
        skyDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        skyDesc.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> psoSky = [device newRenderPipelineStateWithDescriptor:skyDesc error:&err];
        if (!psoShadow || !psoArena || !psoSky) { std::cerr << "Render PSO error\n"; return 1; }

        MTLDepthStencilDescriptor* dsDesc = [MTLDepthStencilDescriptor new];
        dsDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsDesc.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthState = [device newDepthStencilStateWithDescriptor:dsDesc];

        MTLDepthStencilDescriptor* dsSkyDesc = [MTLDepthStencilDescriptor new];
        dsSkyDesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsSkyDesc.depthWriteEnabled = NO;
        id<MTLDepthStencilState> depthStateSky = [device newDepthStencilStateWithDescriptor:dsSkyDesc];

        MTLSamplerDescriptor* anisoSD = [MTLSamplerDescriptor new];
        anisoSD.minFilter = MTLSamplerMinMagFilterLinear;
        anisoSD.magFilter = MTLSamplerMinMagFilterLinear;
        anisoSD.mipFilter = MTLSamplerMipFilterLinear;
        anisoSD.maxAnisotropy = 8;
        anisoSD.sAddressMode = MTLSamplerAddressModeRepeat;
        anisoSD.tAddressMode = MTLSamplerAddressModeRepeat;
        id<MTLSamplerState> anisoSampler = [device newSamplerStateWithDescriptor:anisoSD];

        MTLSamplerDescriptor* shadowSD = [MTLSamplerDescriptor new];
        shadowSD.minFilter = MTLSamplerMinMagFilterNearest;
        shadowSD.magFilter = MTLSamplerMinMagFilterNearest;
        shadowSD.sAddressMode = MTLSamplerAddressModeClampToEdge;
        shadowSD.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> shadowSampler = [device newSamplerStateWithDescriptor:shadowSD];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        MTLTextureDescriptor* colorTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kWidth height:kHeight mipmapped:NO];
        colorTD.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        colorTD.storageMode = MTLStorageModeShared;
        id<MTLTexture> colorTex = [device newTextureWithDescriptor:colorTD];

        MTLTextureDescriptor* depthTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kWidth height:kHeight mipmapped:NO];
        depthTD.usage = MTLTextureUsageRenderTarget; depthTD.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depthTex = [device newTextureWithDescriptor:depthTD];

        MTLTextureDescriptor* shadowTD = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kShadowSize height:kShadowSize mipmapped:NO];
        shadowTD.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; shadowTD.storageMode = MTLStorageModePrivate;
        id<MTLTexture> shadowTex = [device newTextureWithDescriptor:shadowTD];
        size_t rt_base_vram = colorTex.allocatedSize + depthTex.allocatedSize + shadowTex.allocatedSize;

        // Isolated studio floor + 3 LOD tiers of Hero Scene + 3 LOD tiers of Benchmark Plane
        GpuMesh floorMesh = upload_mesh(device, build_arena_floor());
        std::array<GpuMesh, 3> sceneMeshes = { upload_mesh(device, build_arena_scene(0)), upload_mesh(device, build_arena_scene(1)), upload_mesh(device, build_arena_scene(2)) };
        std::array<GpuMesh, 3> benchMeshes = {
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 8, 8, false)),
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 64, 36, false)),
            upload_mesh(device, make_grid_plane(1.60f, 0.90f, 192, 108, false)),
        };

        // Startup 1x GPU Bake of 2048x2048 Material Caches (11 mips, zero disk textures!)
        const float h_mins[3]  = { -0.0110f, -0.0042f, -0.0155f };
        const float h_spans[3] = {  0.0180f,  0.0062f,  0.0185f };
        std::array<MaterialCache1024, 3> caches;

        auto makeMipTex = [&](MTLPixelFormat fmt) -> id<MTLTexture> {
            MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:kCacheTexSize height:kCacheTexSize mipmapped:YES];
            td.mipmapLevelCount = kCacheMipCount;
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            td.storageMode = MTLStorageModePrivate;
            return [device newTextureWithDescriptor:td];
        };

        for (uint32_t mat = 0; mat < 3; ++mat) {
            caches[mat].albedo_rough = makeMipTex(MTLPixelFormatRGBA16Float);
            caches[mat].sg_cavity    = makeMipTex(MTLPixelFormatRGBA16Float);
            caches[mat].height       = makeMipTex(MTLPixelFormatR16Float);
            caches[mat].allocated_bytes = caches[mat].albedo_rough.allocatedSize + caches[mat].sg_cavity.allocatedSize + caches[mat].height.allocatedSize;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            BakeParams bp = { mat, kSeed, kCacheTexSize, 0, kCacheTileM, h_mins[mat], 1.0f / h_spans[mat], 0.0f };
            [cenc setComputePipelineState:psoBake1024];
            [cenc setBytes:&bp length:sizeof(BakeParams) atIndex:7];
            [cenc setTexture:caches[mat].albedo_rough atIndex:0];
            [cenc setTexture:caches[mat].sg_cavity atIndex:1];
            [cenc setTexture:caches[mat].height atIndex:2];
            [cenc dispatchThreads:MTLSizeMake(kCacheTexSize, kCacheTexSize, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [cenc endEncoding];

            id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
            [benc generateMipmapsForTexture:caches[mat].albedo_rough];
            [benc generateMipmapsForTexture:caches[mat].sg_cavity];
            [benc generateMipmapsForTexture:caches[mat].height];
            [benc endEncoding];

            [cb commit]; [cb waitUntilCompleted];
            caches[mat].bake_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        std::cout << "[Arena R3] Baked 3x " << kCacheTexSize << "x" << kCacheTexSize << " Material Caches (" << kCacheMipCount << " mips, "
                  << std::fixed << std::setprecision(2) << (caches[0].allocated_bytes / (1024.0 * 1024.0)) << " MB each): "
                  << "Granite=" << caches[0].bake_ms << "ms Wood=" << caches[1].bake_ms << "ms Brick=" << caches[2].bake_ms << "ms\n";

        id<MTLBuffer> telemetryBuf = [device newBufferWithLength:sizeof(uint32_t) * 4 options:MTLResourceStorageModeShared];

        auto dispatchDisplace = [&](id<MTLCommandBuffer> cb, const GpuMesh& gm, uint32_t mat_id, uint32_t tech_id, float scale_override = -1.0f) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            float dscale = (scale_override >= 0.0f) ? scale_override : ((tech_id == 4u || tech_id == 5u) ? 1.0f : 0.0f);
            DisplaceParams dp = { gm.vertex_count, mat_id, kSeed, (tech_id == 5u) ? 1u : 0u, dscale, kCacheTileM, h_mins[mat_id], h_spans[mat_id] };
            [enc setComputePipelineState:psoDisplace];
            [enc setBytes:&dp length:sizeof(DisplaceParams) atIndex:8];
            [enc setBuffer:gm.src_verts offset:0 atIndex:9];
            [enc setBuffer:gm.dst_verts offset:0 atIndex:10];
            [enc setTexture:caches[mat_id].height atIndex:3];
            [enc setSamplerState:anisoSampler atIndex:0];
            [enc dispatchThreads:MTLSizeMake(gm.vertex_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        };

        // Copy neutral floor vertices into dst_verts once (0 displacement)
        { id<MTLCommandBuffer> cb = [queue commandBuffer]; dispatchDisplace(cb, floorMesh, 0u, 0u, 0.0f); [cb commit]; [cb waitUntilCompleted]; }

        auto renderFrame = [&](const GpuMesh& gm, const ArenaUniforms& uni, uint32_t mat_id, bool do_shadow, bool draw_floor, const ArenaUniforms* sky_uni = nullptr) -> double {
            if (uni.flags.x != 0u) std::memset(telemetryBuf.contents, 0, sizeof(uint32_t) * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (do_shadow) {
                MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
                sp.depthAttachment.texture = shadowTex; sp.depthAttachment.loadAction = MTLLoadActionClear;
                sp.depthAttachment.storeAction = MTLStoreActionStore; sp.depthAttachment.clearDepth = 1.0;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:sp];
                [enc setRenderPipelineState:psoShadow]; [enc setDepthStencilState:depthState];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise]; [enc setCullMode:MTLCullModeBack];
                [enc setVertexBytes:&uni length:sizeof(ArenaUniforms) atIndex:12];
                [enc setVertexBuffer:gm.dst_verts offset:0 atIndex:13];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.index_count indexType:MTLIndexTypeUInt32 indexBuffer:gm.indices indexBufferOffset:0];
                [enc endEncoding];
            }
            {
                MTLRenderPassDescriptor* mp = [MTLRenderPassDescriptor renderPassDescriptor];
                mp.colorAttachments[0].texture = colorTex; mp.colorAttachments[0].loadAction = MTLLoadActionClear;
                mp.colorAttachments[0].storeAction = MTLStoreActionStore; mp.colorAttachments[0].clearColor = MTLClearColorMake(0.18, 0.28, 0.44, 1.0);
                mp.depthAttachment.texture = depthTex; mp.depthAttachment.loadAction = MTLLoadActionClear;
                mp.depthAttachment.storeAction = MTLStoreActionDontCare; mp.depthAttachment.clearDepth = 1.0;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:mp];
                [enc setRenderPipelineState:psoArena]; [enc setDepthStencilState:depthState];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise]; [enc setCullMode:MTLCullModeBack];
                [enc setFragmentTexture:caches[mat_id].albedo_rough atIndex:4];
                [enc setFragmentTexture:caches[mat_id].sg_cavity atIndex:5];
                [enc setFragmentTexture:caches[mat_id].height atIndex:6];
                [enc setFragmentSamplerState:anisoSampler atIndex:1];
                [enc setFragmentTexture:shadowTex atIndex:7];
                [enc setFragmentSamplerState:shadowSampler atIndex:2];
                [enc setFragmentBuffer:telemetryBuf offset:0 atIndex:17];

                // Draw hero material geometry
                [enc setVertexBytes:&uni length:sizeof(ArenaUniforms) atIndex:14];
                [enc setVertexBuffer:gm.dst_verts offset:0 atIndex:15];
                [enc setFragmentBytes:&uni length:sizeof(ArenaUniforms) atIndex:16];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:gm.index_count indexType:MTLIndexTypeUInt32 indexBuffer:gm.indices indexBufferOffset:0];

                // Draw isolated neutral studio floor (NEVER samples material caches!)
                if (draw_floor) {
                    ArenaUniforms u_fl = uni;
                    u_fl.flags.x = 0u;
                    u_fl.flags.z = 1u;
                    [enc setVertexBytes:&u_fl length:sizeof(ArenaUniforms) atIndex:14];
                    [enc setVertexBuffer:floorMesh.dst_verts offset:0 atIndex:15];
                    [enc setFragmentBytes:&u_fl length:sizeof(ArenaUniforms) atIndex:16];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:floorMesh.index_count indexType:MTLIndexTypeUInt32 indexBuffer:floorMesh.indices indexBufferOffset:0];
                }

                // Draw Physical Rayleigh/Mie Sky background at far plane z=1.0
                if (sky_uni != nullptr) {
                    [enc setRenderPipelineState:psoSky];
                    [enc setDepthStencilState:depthStateSky];
                    [enc setCullMode:MTLCullModeNone];
                    [enc setFragmentBytes:sky_uni length:sizeof(ArenaUniforms) atIndex:11];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [enc endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        };

        auto readbackColor = [&]() -> std::vector<uint8_t> {
            std::vector<uint8_t> buf((size_t)kWidth * kHeight * 4);
            [colorTex getBytes:buf.data() bytesPerRow:kWidth * 4 fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight) mipmapLevel:0];
            return buf;
        };

        auto meshForTech = [&](const std::array<GpuMesh, 3>& arr, uint32_t tech) -> const GpuMesh& {
            return (tech == 4u) ? arr[2] : ((tech == 5u) ? arr[1] : arr[0]);
        };

        const std::array<std::string, 3> matNames  = { "granite", "wood", "brick" };
        const std::array<std::string, 6> techCodes = { "A", "B", "C", "D", "E", "F" };
        const std::array<std::string, 6> techLabels = {
            "A: BASELINE BUMP", "B: MIKKELSEN SG", "C: ADAPTIVE POM",
            "D: POM + SHADOW", "E: GEOM DISP", "F: HYBRID 2048 CACHE"
        };
        const std::vector<CameraPreset> cameras = {
            { "frontal",         f3( 0.00f, 0.62f, 1.82f), f3( 0.00f, 0.36f, -0.05f), 42.0f },
            { "oblique_45",      f3( 1.28f, 0.78f, 1.32f), f3( 0.00f, 0.34f, -0.02f), 42.0f },
            { "grazing_15",      f3( 1.48f, 0.24f, 0.62f), f3(-0.15f, 0.24f,  0.05f), 38.0f },
            { "closeup",         f3( 0.08f, 0.38f, 0.88f), f3(-0.02f, 0.25f,  0.44f), 34.0f },
            { "gameplay_dist",   f3( 0.65f, 1.35f, 3.05f), f3( 0.00f, 0.36f, -0.10f), 45.0f },
            { "silhouette_edge", f3(-1.08f, 0.40f, 0.65f), f3(-0.62f, 0.30f, -0.04f), 34.0f },
        };
        simd::float3 defaultLight = simd::normalize(f3(0.62f, 0.56f, 0.54f));
        double seq60_avg_ms = 0.0, seq60_p95_ms = 0.0, seq60_max_ms = 0.0;

        if (run_renders) {
            std::cout << "[Arena R2] Rendering all comparison grids, clay, silhouette & 6 camera angles...\n";
            for (uint32_t mat = 0; mat < 3; ++mat) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                dispatchDisplace(cb, sceneMeshes[0], mat, 0u);
                dispatchDisplace(cb, sceneMeshes[1], mat, 5u);
                dispatchDisplace(cb, sceneMeshes[2], mat, 4u);
                [cb commit]; [cb waitUntilCompleted];

                std::array<std::vector<uint8_t>, 6> pbr_oblique, clay_oblique, pbr_sil;
                for (uint32_t tech = 0; tech < 6; ++tech) {
                    const GpuMesh& gm = meshForTech(sceneMeshes, tech);
                    for (size_t ci = 0; ci < cameras.size(); ++ci) {
                        const auto& cam = cameras[ci];
                        auto sky_u = makeSkyUniforms(cam.eye, cam.target, cam.fov_deg, defaultLight);
                        renderFrame(gm, makeUniforms(cam.eye, cam.target, cam.fov_deg, defaultLight, mat, tech, false, false, true), mat, true, true, &sky_u);
                        auto img = readbackColor();
                        save_rgba_png(out_dir + "/renders/" + matNames[mat] + "_" + techCodes[tech] + "_" + cam.name + "_pbr.png", img.data(), kWidth, kHeight);
                        if (ci == 1) pbr_oblique[tech] = std::move(img);
                        else if (ci == 5) pbr_sil[tech] = std::move(img);

                        if (ci == 1 || ci == 3 || ci == 5 || mat == 2) {
                            renderFrame(gm, makeUniforms(cam.eye, cam.target, cam.fov_deg, defaultLight, mat, tech, true, false, true), mat, true, true, &sky_u);
                            auto cimg = readbackColor();
                            save_rgba_png(out_dir + "/renders/" + matNames[mat] + "_" + techCodes[tech] + "_" + cam.name + "_clay.png", cimg.data(), kWidth, kHeight);
                            if (ci == 1) clay_oblique[tech] = std::move(cimg);
                        }
                    }
                }
                compose_3x2_grid(out_dir + "/grid_" + matNames[mat] + "_A_to_F.png", kWidth, kHeight, pbr_oblique, techLabels);
                compose_3x2_grid(out_dir + "/grid_" + matNames[mat] + "_clay_A_to_F.png", kWidth, kHeight, clay_oblique, techLabels);
                if (mat == 2) compose_3x2_grid(out_dir + "/grid_brick_silhouette_A_to_F.png", kWidth, kHeight, pbr_sil, techLabels);
                std::cout << "  -> Saved grid_" << matNames[mat] << "_A_to_F.png (+ clay & 6 angles)\n";
            }

            { // Moving-light sequence (36 frames, Brick Tech F_v2)
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                dispatchDisplace(cb, sceneMeshes[1], 2u, 5u);
                [cb commit]; [cb waitUntilCompleted];
                std::array<std::vector<uint8_t>, 6> kf_imgs;
                std::array<std::string, 6> kf_labels;
                for (int f = 0; f < 36; ++f) {
                    float t = (float)f / 35.0f;
                    float az = (-72.0f + 144.0f * t) * (float)M_PI / 180.0f;
                    float el = (18.0f + 38.0f * std::sin(t * (float)M_PI)) * (float)M_PI / 180.0f;
                    simd::float3 L = f3(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
                    auto sky_u = makeSkyUniforms(cameras[1].eye, cameras[1].target, cameras[1].fov_deg, L);
                    renderFrame(sceneMeshes[1], makeUniforms(cameras[1].eye, cameras[1].target, cameras[1].fov_deg, L, 2u, 5u, false, false, true), 2u, true, true, &sky_u);
                    auto img = readbackColor();
                    char fn[64]; std::snprintf(fn, sizeof(fn), "/seq_light/frame_%03d.png", f);
                    save_rgba_png(out_dir + fn, img.data(), kWidth, kHeight);
                    if (f % 6 == 0 && (f / 6) < 6) {
                        kf_imgs[f / 6] = std::move(img);
                        char lbl[64]; std::snprintf(lbl, sizeof(lbl), "LIGHT KF %d AZ %d DEG", f / 6 + 1, (int)std::round(-72.0f + 144.0f * t));
                        kf_labels[f / 6] = lbl;
                    }
                }
                compose_3x2_grid(out_dir + "/seq_moving_light_keyframes.png", kWidth, kHeight, kf_imgs, kf_labels);
            }

            { // 60-second camera sequence (600 frames @ 10Hz, Brick Tech F_v2)
                std::vector<double> cam_times; cam_times.reserve(600);
                std::array<std::vector<uint8_t>, 6> kf_imgs;
                std::array<std::string, 6> kf_labels;
                for (int f = 0; f < 600; ++f) {
                    float sec = (float)f * 0.1f, fov = 42.0f;
                    simd::float3 eye, tgt = f3(0.0f, 0.34f, -0.02f);
                    if (sec < 15.0f) { float a = -0.8f + (sec / 15.0f) * 1.6f; eye = f3(1.75f * std::sin(a), 0.72f + 0.15f * std::sin(a * 2.0f), 1.75f * std::cos(a)); }
                    else if (sec < 30.0f) { float u = (sec - 15.0f) / 15.0f; eye = lerp3(f3(1.25f, 0.75f, 1.30f), f3(0.08f, 0.38f, 0.88f), u); tgt = lerp3(f3(0.0f, 0.34f, -0.02f), f3(-0.02f, 0.25f, 0.44f), u); fov = 42.0f - 8.0f * u; }
                    else if (sec < 45.0f) { float u = (sec - 30.0f) / 15.0f; eye = lerp3(f3(1.48f, 0.24f, 0.62f), f3(-1.08f, 0.40f, 0.65f), u); tgt = lerp3(f3(-0.15f, 0.24f, 0.05f), f3(-0.62f, 0.30f, -0.04f), u); fov = 36.0f; }
                    else { float u = (sec - 45.0f) / 15.0f; eye = lerp3(f3(-1.08f, 0.40f, 0.65f), f3(0.65f, 1.35f, 3.05f), u); tgt = f3(0.0f, 0.36f, -0.08f); fov = 36.0f + 9.0f * u; }
                    auto sky_u = makeSkyUniforms(eye, tgt, fov, defaultLight);
                    cam_times.push_back(renderFrame(sceneMeshes[1], makeUniforms(eye, tgt, fov, defaultLight, 2u, 5u, false, false, true), 2u, true, true, &sky_u));
                    if (f % 5 == 0) {
                        auto img = readbackColor();
                        char fn[64]; std::snprintf(fn, sizeof(fn), "/seq_cam60/frame_%03d.png", f / 5);
                        save_rgba_png(out_dir + fn, img.data(), kWidth, kHeight);
                        if (f % 100 == 0 && (f / 100) < 6) {
                            kf_imgs[f / 100] = std::move(img);
                            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "CAM 60S T+%02dS", (int)sec);
                            kf_labels[f / 100] = lbl;
                        }
                    }
                }
                compose_3x2_grid(out_dir + "/seq_camera_60s_keyframes.png", kWidth, kHeight, kf_imgs, kf_labels);
                seq60_avg_ms = std::accumulate(cam_times.begin(), cam_times.end(), 0.0) / cam_times.size();
                seq60_p95_ms = percentile(cam_times, 95.0);
                seq60_max_ms = *std::max_element(cam_times.begin(), cam_times.end());
                std::cout << "  -> 60s Camera Sequence (Brick Tech F_v2): avg=" << seq60_avg_ms << "ms p95=" << seq60_p95_ms << "ms max=" << seq60_max_ms << "ms\n";
            }
        }

        if (run_bench) {
            std::cout << "[Arena R2] Running Apple M4 Pro GPU benchmark (1920x1080, A..F_v2 x 3 mats x 25/50/100%)...\n";
            const std::array<int, 3> covTargets = { 25, 50, 100 };
            const std::array<simd::float2, 3> covScales = { simd::make_float2(0.571f, 0.492f), simd::make_float2(0.808f, 0.696f), simd::make_float2(1.600f, 1.400f) };
            struct BenchRow { std::string material, technique; int target_cov; PerfStats stats; };
            std::vector<BenchRow> rows;

            for (uint32_t mat = 0; mat < 3; ++mat) {
                for (uint32_t tech = 0; tech < 6; ++tech) {
                    const GpuMesh& gm = meshForTech(benchMeshes, tech);
                    { id<MTLCommandBuffer> cb = [queue commandBuffer]; dispatchDisplace(cb, gm, mat, tech); [cb commit]; [cb waitUntilCompleted]; }
                    size_t tech_vram = rt_base_vram + gm.allocated_bytes + ((tech == 5u) ? caches[mat].allocated_bytes : 0);
                    for (size_t ci = 0; ci < 3; ++ci) {
                        simd::float4x4 model = mat_scale(f3(covScales[ci].x, covScales[ci].y, 1.0f));
                        auto uni = makeUniforms(f3(0.52f, 0.16f, 0.92f), f3(0, 0, 0), 45.0f, defaultLight, mat, tech, false, false, (tech == 4u), model);
                        for (int w = 0; w < 8; ++w) renderFrame(gm, uni, mat, (tech == 4u), false);
                        std::vector<double> times; times.reserve(35);
                        for (int f = 0; f < 35; ++f) times.push_back(renderFrame(gm, uni, mat, (tech == 4u), false));
                        auto uni_tel = uni; uni_tel.flags.x = 1u;
                        renderFrame(gm, uni_tel, mat, (tech == 4u), false);
                        uint32_t* tptr = (uint32_t*)telemetryBuf.contents;
                        uint64_t px = std::max<uint64_t>(tptr[0], 1u);
                        PerfStats st;
                        st.avg_ms = std::accumulate(times.begin(), times.end(), 0.0) / (double)times.size();
                        st.p50_ms = percentile(times, 50.0); st.p95_ms = percentile(times, 95.0);
                        st.p99_ms = percentile(times, 99.0); st.max_ms = *std::max_element(times.begin(), times.end());
                        st.min_ms = *std::min_element(times.begin(), times.end());
                        st.rendered_pixels = tptr[0];
                        st.actual_coverage_pct = 100.0 * (double)tptr[0] / (double)(kWidth * kHeight);
                        st.avg_field_evals_per_px   = (double)tptr[1] / (double)px;
                        st.avg_cache_lookups_per_px = (double)tptr[2] / (double)px;
                        st.avg_pom_steps_per_px     = (double)tptr[3] / (double)px;
                        st.vram_bytes               = tech_vram;
                        rows.push_back({ matNames[mat], techCodes[tech], covTargets[ci], st });
                        std::cout << "  " << std::setw(7) << matNames[mat] << " Tech " << techCodes[tech]
                                  << " cov=" << std::setw(3) << covTargets[ci] << "% (" << std::setprecision(1) << std::setw(4) << st.actual_coverage_pct << "%)"
                                  << " | avg=" << std::setprecision(3) << std::setw(6) << st.avg_ms << "ms p95=" << std::setw(6) << st.p95_ms << "ms max=" << std::setw(6) << st.max_ms
                                  << "ms | evals=" << std::setprecision(1) << st.avg_field_evals_per_px << " cache=" << st.avg_cache_lookups_per_px << "\n";
                    }
                }
            }

            std::ofstream jf(out_dir + "/perf_m4pro.json");
            jf << std::fixed << std::setprecision(4)
               << "{\n  \"hardware\": { \"measured_gpu\": \"" << device.name.UTF8String
               << "\", \"gpu_cores\": 16, \"unified_memory_gb\": 24, \"resolution\": \"1920x1080\", \"frame_budget_120fps_ms\": "
               << kBudget120FpsMs << ", \"ryzen_5600g_rtx_3060_ti\": \"NOT MEASURED\" },\n"
               << "  \"shader_pipeline_stats\": { \"cs_bake_material_1024_max_tg\": " << psoBake1024.maxTotalThreadsPerThreadgroup
               << ", \"cs_bake_material_1024_simd_width\": " << psoBake1024.threadExecutionWidth
               << ", \"cs_displace_mesh_max_tg\": " << psoDisplace.maxTotalThreadsPerThreadgroup
               << ", \"cs_displace_mesh_simd_width\": " << psoDisplace.threadExecutionWidth
               << ", \"cache_1024_bake_ms_granite\": " << caches[0].bake_ms << ", \"cache_1024_bake_ms_wood\": " << caches[1].bake_ms
               << ", \"cache_1024_bake_ms_brick\": " << caches[2].bake_ms << ", \"cache_1024_vram_bytes_per_material\": " << caches[0].allocated_bytes
               << ", \"rt_base_vram_bytes\": " << rt_base_vram << " },\n"
               << "  \"camera_60s_sequence_brick_tech_f\": { \"frames\": 600, \"avg_ms\": " << seq60_avg_ms
               << ", \"p95_ms\": " << seq60_p95_ms << ", \"max_ms\": " << seq60_max_ms << " },\n  \"benchmarks\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& r = rows[i];
                jf << "    { \"material\": \"" << r.material << "\", \"technique\": \"" << r.technique
                   << "\", \"target_coverage_pct\": " << r.target_cov << ", \"actual_coverage_pct\": " << r.stats.actual_coverage_pct
                   << ", \"rendered_pixels\": " << r.stats.rendered_pixels << ", \"avg_ms\": " << r.stats.avg_ms
                   << ", \"p50_ms\": " << r.stats.p50_ms << ", \"p95_ms\": " << r.stats.p95_ms
                   << ", \"p99_ms\": " << r.stats.p99_ms << ", \"max_ms\": " << r.stats.max_ms
                   << ", \"min_ms\": " << r.stats.min_ms << ", \"within_120fps_budget\": " << (r.stats.p95_ms <= kBudget120FpsMs ? "true" : "false")
                   << ", \"avg_field_evals_per_px\": " << r.stats.avg_field_evals_per_px
                   << ", \"avg_cache_lookups_per_px\": " << r.stats.avg_cache_lookups_per_px
                   << ", \"avg_pom_steps_per_px\": " << r.stats.avg_pom_steps_per_px
                   << ", \"vram_bytes\": " << r.stats.vram_bytes << ", \"vram_mb\": " << (r.stats.vram_bytes / (1024.0 * 1024.0))
                   << " }" << (i + 1 < rows.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }
        std::cout << "[Arena R2] Complete.\n";
    }
    return 0;
}
