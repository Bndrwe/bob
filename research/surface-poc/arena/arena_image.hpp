#pragma once
// =============================================================================
// Aethera Procedural Material Surface Research — Worker F
// Native macOS PNG Writer, 5x7 Bitmap Font & 3x2 Comparison Grid Composer
// =============================================================================

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static inline bool save_rgba_png(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        (void*)rgba, w, h, 8, w * 4, cs,
        (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big
    );
    if (!ctx) { CGColorSpaceRelease(cs); return false; }
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = false;
    if (dst && img) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
    }
    if (dst) CFRelease(dst);
    if (img) CGImageRelease(img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    return ok;
}

static inline const uint8_t* get_glyph_5x7(char c) {
    static const uint8_t kSpace[7] = {0,0,0,0,0,0,0};
    static const uint8_t kColon[7] = {0,0x04,0x04,0,0x04,0x04,0};
    static const uint8_t kPlus[7]  = {0,0x04,0x04,0x1F,0x04,0x04,0};
    static const uint8_t kDash[7]  = {0,0,0,0x1F,0,0,0};
    static const uint8_t kDot[7]   = {0,0,0,0,0,0x0C,0x0C};
    static const uint8_t kDigits[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}, {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    static const uint8_t kAlpha[26][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, {0x07,0x02,0x02,0x02,0x02,0x12,0x0C},
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, {0x11,0x19,0x15,0x13,0x11,0x11,0x11},
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
        {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
    };
    if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    if (c >= 'A' && c <= 'Z') return kAlpha[c - 'A'];
    if (c >= '0' && c <= '9') return kDigits[c - '0'];
    if (c == ':') return kColon;
    if (c == '+') return kPlus;
    if (c == '-') return kDash;
    if (c == '.') return kDot;
    return kSpace;
}

static inline void draw_label_badge(std::vector<uint8_t>& img, uint32_t w, uint32_t h,
                                    uint32_t x0, uint32_t y0, const std::string& text, uint32_t scale = 3) {
    uint32_t pad = 8;
    uint32_t bw = (uint32_t)text.size() * 6 * scale + pad * 2;
    uint32_t bh = 7 * scale + pad * 2;
    for (uint32_t y = y0; y < std::min(h, y0 + bh); ++y) {
        for (uint32_t x = x0; x < std::min(w, x0 + bw); ++x) {
            size_t idx = ((size_t)y * w + x) * 4;
            img[idx + 0] = (uint8_t)(img[idx + 0] * 0.25f + 12.0f);
            img[idx + 1] = (uint8_t)(img[idx + 1] * 0.25f + 14.0f);
            img[idx + 2] = (uint8_t)(img[idx + 2] * 0.25f + 18.0f);
            img[idx + 3] = 255;
        }
    }
    uint32_t cx = x0 + pad, cy = y0 + pad;
    for (char ch : text) {
        const uint8_t* g = get_glyph_5x7(ch);
        for (uint32_t gy = 0; gy < 7; ++gy) {
            for (uint32_t gx = 0; gx < 5; ++gx) {
                if ((g[gy] >> (4 - gx)) & 1u) {
                    for (uint32_t sy = 0; sy < scale; ++sy) {
                        for (uint32_t sx = 0; sx < scale; ++sx) {
                            uint32_t px = cx + gx * scale + sx, py = cy + gy * scale + sy;
                            if (px < w && py < h) {
                                size_t idx = ((size_t)py * w + px) * 4;
                                img[idx + 0] = 245; img[idx + 1] = 247; img[idx + 2] = 250; img[idx + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

static inline std::vector<uint8_t> downsample_2x(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh) {
    uint32_t dw = sw / 2, dh = sh / 2;
    std::vector<uint8_t> dst((size_t)dw * dh * 4);
    for (uint32_t y = 0; y < dh; ++y) {
        for (uint32_t x = 0; x < dw; ++x) {
            uint32_t r = 0, g = 0, b = 0;
            for (uint32_t dy = 0; dy < 2; ++dy) {
                for (uint32_t dx = 0; dx < 2; ++dx) {
                    size_t si = (((size_t)(y * 2 + dy) * sw) + (x * 2 + dx)) * 4;
                    r += src[si + 0]; g += src[si + 1]; b += src[si + 2];
                }
            }
            size_t di = ((size_t)y * dw + x) * 4;
            dst[di + 0] = (uint8_t)(r >> 2); dst[di + 1] = (uint8_t)(g >> 2); dst[di + 2] = (uint8_t)(b >> 2); dst[di + 3] = 255;
        }
    }
    return dst;
}

static inline void compose_3x2_grid(const std::string& out_path, uint32_t full_w, uint32_t full_h,
                                    const std::array<std::vector<uint8_t>, 6>& panels_full,
                                    const std::array<std::string, 6>& labels) {
    uint32_t pw = full_w / 2, ph = full_h / 2;
    uint32_t gw = pw * 3, gh = ph * 2;
    std::vector<uint8_t> grid((size_t)gw * gh * 4, 20);
    for (int i = 0; i < 6; ++i) {
        auto small = downsample_2x(panels_full[i], full_w, full_h);
        uint32_t ox = (i % 3) * pw, oy = (i / 3) * ph;
        for (uint32_t y = 0; y < ph; ++y) {
            std::memcpy(&grid[((size_t)(oy + y) * gw + ox) * 4], &small[(size_t)y * pw * 4], (size_t)pw * 4);
        }
        draw_label_badge(grid, gw, gh, ox + 14, oy + 14, labels[i], 3);
    }
    save_rgba_png(out_path, grid.data(), gw, gh);
}
