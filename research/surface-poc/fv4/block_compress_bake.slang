// Bob F_v4 Salto 2: Hardware-Native GPU Block Compression (BC7 Mode 6)
// Compresses packed RGBA8 textures into 128-bit BC7 Mode 6 blocks (8 bpp =
// 1 B/texel = 4x less VRAM: 42.7 MB -> 10.67 MB @ 2048px, 2.67 MB @ 1024px).
// Hardware-decoded natively by Apple Silicon M4 Pro (MTLPixelFormatBC7_RGBAUnorm),
// Vulkan (VK_FORMAT_BC7_UNORM_BLOCK) and D3D12 (DXGI_FORMAT_BC7_UNORM) TMUs
// with zero manual decompression in shading shaders!
// BC7 Mode 6 bit layout (128 bits):
//   [0..6]    7-bit mode = 0b1000000 (0x40)
//   [7..62]   8 x 7-bit endpoints: R0,R1,G0,G1,B0,B1,A0,A1
//   [63..64]  2 x 1-bit P-bits: P0, P1 (effective 8-bit RGBA endpoints!)
//   [65..67]  3-bit anchor index[0] (MSB=0 guaranteed by endpoint swap)
//   [68..127] 15 x 4-bit indices[1..15] (16 interpolation levels/pixel)
// License: 100% MIT clean-room.

module block_compress_bake;

public struct Bc7MipParams {
    public uint src_width;
    public uint src_height;
    public uint blocks_x;
    public uint blocks_y;
    public uint mip_level;
    public uint _pad0;
    public uint _pad1;
    public uint _pad2;
};

// Appends `nbits` (<= 16) from `val` into 128-bit block `blk` at bit `pos`.
static void bc7_put_bits(inout uint4 blk, inout uint pos, uint val, uint nbits) {
    uint word = pos >> 5u;
    uint off  = pos & 31u;
    uint mask = (1u << nbits) - 1u;
    uint v    = val & mask;
    if (word == 0u)      blk.x |= (v << off);
    else if (word == 1u) blk.y |= (v << off);
    else if (word == 2u) blk.z |= (v << off);
    else                 blk.w |= (v << off);
    if (off + nbits > 32u) {
        uint rem = v >> (32u - off);
        if (word == 0u)      blk.y |= rem;
        else if (word == 1u) blk.z |= rem;
        else if (word == 2u) blk.w |= rem;
    }
    pos += nbits;
}

// Quantizes a normalized RGBA endpoint to 7-bit + optimal shared 1-bit P-bit.
static void bc7_quantize_ep_pbit(float4 ep, out uint4 ep7, out uint pbit) {
    float4 c255 = clamp(ep, 0.0f, 1.0f) * 255.0f;
    // Evaluate both P=0 and P=1 candidates and pick minimum squared error
    uint4 q0 = uint4(clamp(floor(c255 * 0.5f + 0.5f), 0.0f, 127.0f));
    uint4 q1 = uint4(clamp(floor((c255 - 1.0f) * 0.5f + 0.5f), 0.0f, 127.0f));
    float4 r0 = float4(q0 * 2u);
    float4 r1 = float4(q1 * 2u + 1u);
    float4 d0 = c255 - r0;
    float4 d1 = c255 - r1;
    if (dot(d1, d1) < dot(d0, d0)) {
        ep7 = q1;
        pbit = 1u;
    } else {
        ep7 = q0;
        pbit = 0u;
    }
}

// Encodes a 4x4 block of RGBA [0,1] texels into 128-bit BC7 Mode 6 (`uint4`).
public uint4 bc7_encode_mode6_block(float4 p[16]) {
    float4 mean = float4(0.0f);
    float4 cmin = p[0];
    float4 cmax = p[0];
    for (uint i = 0u; i < 16u; ++i) {
        mean += p[i];
        cmin = min(cmin, p[i]);
        cmax = max(cmax, p[i]);
    }
    mean *= (1.0f / 16.0f);

    // 2-step power-iteration principal axis in 4D RGBA space
    float4 span = cmax - cmin;
    float4 axis = (dot(span, span) > 1e-8f) ? normalize(span) : float4(0.5f, 0.5f, 0.5f, 0.5f);
    for (uint it = 0u; it < 2u; ++it) {
        float4 acc = float4(0.0f);
        for (uint i = 0u; i < 16u; ++i) {
            float4 d = p[i] - mean;
            acc += d * dot(d, axis);
        }
        float len2 = dot(acc, acc);
        if (len2 > 1e-10f) axis = acc * rsqrt(len2);
    }

    // Project all 16 texels onto principal axis to find tight endpoints
    float tmin =  1e9f;
    float tmax = -1e9f;
    for (uint i = 0u; i < 16u; ++i) {
        float t = dot(p[i] - mean, axis);
        tmin = min(tmin, t);
        tmax = max(tmax, t);
    }
    float4 ep0 = saturate(mean + axis * tmin);
    float4 ep1 = saturate(mean + axis * tmax);

    // Quantize to 7-bit endpoints + optimal shared P-bits
    uint4 ep0_7, ep1_7;
    uint p0, p1;
    bc7_quantize_ep_pbit(ep0, ep0_7, p0);
    bc7_quantize_ep_pbit(ep1, ep1_7, p1);

    // Reconstruct exact hardware-decoded 8-bit endpoints for index projection
    float4 q0 = float4((ep0_7 << 1u) | p0) * (1.0f / 255.0f);
    float4 q1 = float4((ep1_7 << 1u) | p1) * (1.0f / 255.0f);
    float4 seg = q1 - q0;
    float  seg_len2 = dot(seg, seg);
    float  inv_seg  = (seg_len2 > 1e-10f) ? (15.0f / seg_len2) : 0.0f;

    uint idx[16];
    for (uint i = 0u; i < 16u; ++i) {
        float f = dot(p[i] - q0, seg) * inv_seg;
        idx[i] = uint(clamp(floor(f + 0.5f), 0.0f, 15.0f));
    }

    // BC7 Mode 6 anchor rule: idx[0] is stored in 3 bits (MSB must be 0).
    // If idx[0] >= 8, swap endpoints + P-bits and invert all 16 indices.
    if (idx[0] >= 8u) {
        uint4 tmp_ep = ep0_7; ep0_7 = ep1_7; ep1_7 = tmp_ep;
        uint  tmp_p  = p0;    p0 = p1;       p1 = tmp_p;
        for (uint i = 0u; i < 16u; ++i) {
            idx[i] = 15u - idx[i];
        }
    }

    // Pack 128-bit BC7 Mode 6 block
    uint4 blk = uint4(0u, 0u, 0u, 0u);
    uint  pos = 0u;
    bc7_put_bits(blk, pos, 0x40u, 7u); // Mode 6 = 0b1000000
    bc7_put_bits(blk, pos, ep0_7.x, 7u);
    bc7_put_bits(blk, pos, ep1_7.x, 7u);
    bc7_put_bits(blk, pos, ep0_7.y, 7u);
    bc7_put_bits(blk, pos, ep1_7.y, 7u);
    bc7_put_bits(blk, pos, ep0_7.z, 7u);
    bc7_put_bits(blk, pos, ep1_7.z, 7u);
    bc7_put_bits(blk, pos, ep0_7.w, 7u);
    bc7_put_bits(blk, pos, ep1_7.w, 7u);
    bc7_put_bits(blk, pos, p0, 1u);
    bc7_put_bits(blk, pos, p1, 1u);
    bc7_put_bits(blk, pos, idx[0], 3u);
    for (uint i = 1u; i < 16u; ++i) {
        bc7_put_bits(blk, pos, idx[i], 4u);
    }
    return blk;
}

// Compute kernel: encodes 1 mip level of RGBA8 Texture2D into BC7 Mode 6 buffer.
[shader("compute")]
[numthreads(8, 8, 1)]
public void cs_bc7_compress_mip(
    uint3 tid : SV_DispatchThreadID,
    uniform Bc7MipParams params,
    Texture2D<float4> srcTex,
    RWStructuredBuffer<uint4> outBlocks
) {
    if (tid.x >= params.blocks_x || tid.y >= params.blocks_y) return;

    uint base_x = tid.x * 4u;
    uint base_y = tid.y * 4u;
    uint max_x  = max(params.src_width,  1u) - 1u;
    uint max_y  = max(params.src_height, 1u) - 1u;

    float4 block_px[16];
    for (uint dy = 0u; dy < 4u; ++dy) {
        uint py = min(base_y + dy, max_y);
        for (uint dx = 0u; dx < 4u; ++dx) {
            uint px = min(base_x + dx, max_x);
            block_px[dy * 4u + dx] = srcTex.Load(int3(int(px), int(py), int(params.mip_level)));
        }
    }

    uint out_idx = tid.y * params.blocks_x + tid.x;
    outBlocks[out_idx] = bc7_encode_mode6_block(block_px);
}
