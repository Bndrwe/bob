#!/usr/bin/env python3
"""Public synthetic regression tests for opaque UV ink overlay (`ink_tex`).

Contract-aligned API (matching impl/CONTRACT.md):
  mat(..., ink_tex="plate.png", uv=true)
  mat(..., ink_tex="mask.png", ink_color="#rrggbb" | (r,g,b), uv=true)
  (Override via --ink-arg / --ink-color-arg / --satin-rough if needed.)

Semantics verified on straight RGBA PNG plates over curved metallic UV meshes:
  - alpha == 0 keeps the original substrate (color, metallic, roughness, etc.)
  - alpha == 1 renders opaque non-metallic satin ink using PNG sRGB -> linear color
  - 0 < alpha < 1 blends color and material by ink coverage ratio (not substrate alpha)
  - hidden RGB under alpha == 0 pixels does not bleed into edges or mipmaps
  - unused ink_tex preserves existing materials and renders unchanged
  - replacing the PNG bytes in place (A -> B -> A) updates output while preserving
    OBJ/scene file hashes and evaluated mesh geometry/export hashes

Dependencies: Python 3.9+ standard library only.
Locking: POSIX fcntl.flock on BOB_RENDER_LOCK (default /tmp/bob-render.lock).
Metal verification: dynamically reads device name from `bob devices`, checks
`render backend=metal` and `device="<gpu>"`, and rejects CPU fallback notes.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

# ---------------------------------------------------------------------------
# Locking and output parsing
# ---------------------------------------------------------------------------

_LOCK_PATH = None


class _RenderLock:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.fh = None

    def __enter__(self):
        if self.path is None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+")
        fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fh is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None
        return False


def render_lock():
    return _RenderLock(_LOCK_PATH)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def pipe_str(val):
    return json.dumps(str(val))


def parse_kv(text):
    out = {}
    for m in re.finditer(r'([a-z_]+)=("([^"]*)"|\S+)', text):
        out[m.group(1)] = m.group(3) if m.group(3) is not None else m.group(2)
    return out


def parse_render_lines(text):
    return [ln.strip() for ln in text.splitlines() if ln.strip().startswith("render ")]


def parse_metal_device(devices_stdout):
    for ln in devices_stdout.splitlines():
        s = ln.strip()
        if s.lower().startswith("metal"):
            name = s[5:].strip()
            name = re.sub(r"\s*\(ray tracing\)\s*$", "", name)
            if name:
                return name
    return ""


def srgb_to_lin_ch(u):
    if u <= 0.04045:
        return u / 12.92
    return ((u + 0.055) / 1.055) ** 2.4


def lin_to_srgb_ch(c):
    c = max(0.0, min(1.0, c))
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def blend_srgb_in_linear(sub_srgb, ink_srgb, a):
    out = []
    for cs, ci in zip(sub_srgb, ink_srgb):
        lin_mix = (1.0 - a) * srgb_to_lin_ch(cs) + a * srgb_to_lin_ch(ci)
        out.append(lin_to_srgb_ch(lin_mix))
    return tuple(out)


def fmt_pipe_rgb(rgb):
    return f"({rgb[0]:.6f},{rgb[1]:.6f},{rgb[2]:.6f})"


def rgb8_to_pipe_srgb(rgb):
    return f"({rgb[0] / 255.0:.6f},{rgb[1] / 255.0:.6f},{rgb[2] / 255.0:.6f})"


# ---------------------------------------------------------------------------
# Minimal stdlib PNG encoder and decoder (8/16-bit, non-interlaced)
# ---------------------------------------------------------------------------


def _png_chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(w, h, color_type, bit_depth, pixel_fn, *, interlace=0):
    if color_type not in (0, 2, 4, 6) or bit_depth not in (8, 16):
        raise ValueError(f"unsupported PNG format type={color_type} depth={bit_depth}")
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            px = pixel_fn(x, y)
            if color_type == 0:
                vals = (px[0],)
            elif color_type == 2:
                vals = px[:3]
            elif color_type == 4:
                vals = px[:2]
            else:
                vals = px[:4]
            if bit_depth == 8:
                raw.extend(int(v) & 0xFF for v in vals)
            else:
                for v in vals:
                    raw.extend(struct.pack(">H", int(v) & 0xFFFF))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )


def write_png_rgba8(path, w, h, fn):
    Path(path).write_bytes(encode_png(w, h, 6, 8, fn))


def write_png_rgb8(path, w, h, fn):
    Path(path).write_bytes(encode_png(w, h, 2, 8, fn))


def write_png_rgba16(path, w, h, fn):
    Path(path).write_bytes(encode_png(w, h, 6, 16, fn))


def _paeth(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png(path):
    """Return (w, h, ch, rows_bytes) where each channel sample is 0..255."""
    data = Path(path).read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"not a PNG file: {path}")
    pos = 8
    w = h = depth = ctype = interlace = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, depth, ctype, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(f"unsupported PNG flags in {path}")
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if w is None or depth not in (8, 16):
        raise ValueError(f"unsupported PNG header in {path}")
    ch_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if ctype not in ch_map:
        raise ValueError(f"unsupported PNG color type {ctype} in {path}")
    ch = ch_map[ctype]
    bpc = depth // 8
    bpp = ch * bpc
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    if len(raw) != h * (stride + 1):
        raise ValueError(f"unexpected PNG decoded length in {path}")
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        base = y * (stride + 1)
        ftype = raw[base]
        row = bytearray(raw[base + 1 : base + 1 + stride])
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"unsupported PNG filter {ftype} in {path}")
        out[y * stride : (y + 1) * stride] = row
        prev = row
    if depth == 16:
        px = bytearray()
        for i in range(0, len(out), 2):
            val16 = (out[i] << 8) | out[i + 1]
            px.append((val16 + 128) // 257)
        return w, h, ch, bytes(px)
    return w, h, ch, bytes(out)


def write_hdr_solid(path, r, g, b, w=4, h=4):
    def rgbe(cr, cg, cb):
        v = max(cr, cg, cb)
        if v < 1e-32:
            return (0, 0, 0, 0)
        m, e = math.frexp(v)
        s = m * 256.0 / v
        return (min(255, int(cr * s)), min(255, int(cg * s)), min(255, int(cb * s)), max(0, min(255, e + 128)))

    buf = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
    px = rgbe(r, g, b)
    for _ in range(h):
        for _ in range(w):
            buf.extend(px)
    Path(path).write_bytes(bytes(buf))


# ---------------------------------------------------------------------------
# Image comparison and ROI metrics
# ---------------------------------------------------------------------------


def metrics(a, b, *, rgb_only=False):
    wa, ha, ca, pa = a
    wb, hb, cb, pb = b
    if wa != wb or ha != hb:
        raise ValueError(f"image size mismatch: {wa}x{ha} vs {wb}x{hb}")
    if rgb_only:
        n = wa * ha
        total_abs = 0
        total_sq = 0.0
        max_abs = 0
        for i in range(n):
            ia = i * ca
            ib = i * cb
            for k in range(3):
                d = abs(pa[ia + k] - pb[ib + k])
                total_abs += d
                total_sq += d * d
                if d > max_abs:
                    max_abs = d
        denom = n * 3
    else:
        if ca != cb:
            raise ValueError(f"channel mismatch: {ca} vs {cb}")
        total_abs = 0
        total_sq = 0.0
        max_abs = 0
        for x, y in zip(pa, pb):
            d = abs(x - y)
            total_abs += d
            total_sq += d * d
            if d > max_abs:
                max_abs = d
        denom = len(pa)
    mae = total_abs / max(denom, 1)
    mse = total_sq / max(denom, 1)
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return {"mae": mae, "psnr": psnr, "max_abs": max_abs}


def roi_mean(img, x0f, y0f, x1f, y1f):
    w, h, ch, px = img
    x0 = max(0, min(w - 1, int(round(x0f * w))))
    x1 = max(x0 + 1, min(w, int(round(x1f * w))))
    y0 = max(0, min(h - 1, int(round(y0f * h))))
    y1 = max(y0 + 1, min(h, int(round(y1f * h))))
    sums = [0.0] * ch
    count = 0
    for y in range(y0, y1):
        row = y * w * ch
        for x in range(x0, x1):
            idx = row + x * ch
            for k in range(ch):
                sums[k] += px[idx + k]
            count += 1
    return [s / max(count, 1) for s in sums]


def roi_metrics(a, b, x0f, y0f, x1f, y1f, *, rgb_only=True):
    wa, ha, ca, pa = a
    wb, hb, cb, pb = b
    if wa != wb or ha != hb:
        raise ValueError("ROI size mismatch")
    x0 = max(0, min(wa - 1, int(round(x0f * wa))))
    x1 = max(x0 + 1, min(wa, int(round(x1f * wa))))
    y0 = max(0, min(ha - 1, int(round(y0f * ha))))
    y1 = max(y0 + 1, min(ha, int(round(y1f * ha))))
    chs = 3 if rgb_only else min(ca, cb)
    total_abs = 0
    max_abs = 0
    count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            ia = (y * wa + x) * ca
            ib = (y * wb + x) * cb
            for k in range(chs):
                d = abs(pa[ia + k] - pb[ib + k])
                total_abs += d
                if d > max_abs:
                    max_abs = d
                count += 1
    return {"mae": total_abs / max(count, 1), "max_abs": max_abs}


def roi_min_max_ch(img, ch_idx, x0f, y0f, x1f, y1f):
    w, h, ch, px = img
    x0 = max(0, min(w - 1, int(round(x0f * w))))
    x1 = max(x0 + 1, min(w, int(round(x1f * w))))
    y0 = max(0, min(h - 1, int(round(y0f * h))))
    y1 = max(y0 + 1, min(h, int(round(y1f * h))))
    lo, hi = 255, 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            v = px[(y * w + x) * ch + ch_idx]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
    return lo, hi


def luma(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def magenta_excess(rgb):
    return 0.5 * (rgb[0] + rgb[2]) - rgb[1]


def build_montage_png(out_path, tiles, *, cols=4, pad=4):
    """Build a synthetic side-by-side comparison PNG from (label, img) pairs."""
    if not tiles:
        return
    tw = max(im[0] for _, im in tiles)
    th = max(im[1] for _, im in tiles)
    rows = (len(tiles) + cols - 1) // cols
    W = cols * tw + (cols + 1) * pad
    H = rows * th + (rows + 1) * pad
    canvas = bytearray([24, 26, 30] * (W * H))
    for idx, (_, (iw, ih, ch, px)) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        ox = pad + c * (tw + pad)
        oy = pad + r * (th + pad)
        for y in range(ih):
            for x in range(iw):
                src = (y * iw + x) * ch
                dst = ((oy + y) * W + (ox + x)) * 3
                if ch == 4:
                    a = px[src + 3] / 255.0
                    bg = 210 if ((x // 8 + y // 8) % 2 == 0) else 150
                    canvas[dst] = int(round(px[src] * a + bg * (1.0 - a)))
                    canvas[dst + 1] = int(round(px[src + 1] * a + bg * (1.0 - a)))
                    canvas[dst + 2] = int(round(px[src + 2] * a + bg * (1.0 - a)))
                elif ch >= 3:
                    canvas[dst : dst + 3] = px[src : src + 3]
                else:
                    v = px[src]
                    canvas[dst] = v
                    canvas[dst + 1] = v
                    canvas[dst + 2] = v
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        raw.extend(canvas[y * W * 3 : (y + 1) * W * 3])
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )
    Path(out_path).write_bytes(data)


# ---------------------------------------------------------------------------
# Synthetic UV meshes and straight-RGBA PNG artwork
# ---------------------------------------------------------------------------


def make_uv_cylinder_obj(segs=48, radius=0.5, height=1.4, *, uv_rotate_90=False, seam_front=False):
    """Closed smooth UV cylinder with explicit seam vertices (u=0..1, v=0..1).

    With seam_front=False: u=0.5 faces -Y (front camera at (0, -dist, height/2)).
    With seam_front=True:  u=0.0/1.0 seam faces -Y directly at the camera.
    """
    lines = ["# synthetic curved UV cylinder"]
    verts = []
    vts = []
    vns = []
    # Side ring: segs + 1 columns so the UV seam duplicates vertices cleanly.
    # Angle theta = 0 at +X, -pi/2 at -Y.
    offset = -math.pi * 0.5 if seam_front else math.pi * 0.5
    z0, z1 = 0.0, height
    for row_idx, (z, v_raw) in enumerate(((z0, 0.0), (z1, 1.0))):
        for i in range(segs + 1):
            u_raw = i / segs
            theta = offset + u_raw * 2.0 * math.pi
            cx = math.cos(theta)
            sy = math.sin(theta)
            verts.append((radius * cx, radius * sy, z))
            vns.append((cx, sy, 0.0))
            if uv_rotate_90:
                vts.append((v_raw, 1.0 - u_raw))
            else:
                vts.append((u_raw, v_raw))

    # Cap centers and ring duplicates so caps live in a tiny transparent pad corner.
    bot_c = len(verts) + 1
    verts.append((0.0, 0.0, z0))
    vns.append((0.0, 0.0, -1.0))
    vts.append((0.02, 0.02))

    top_c = len(verts) + 1
    verts.append((0.0, 0.0, z1))
    vns.append((0.0, 0.0, 1.0))
    vts.append((0.02, 0.98))

    for vx, vy, vz in verts:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for u, v in vts:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in vns:
        lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    stride = segs + 1
    for i in range(segs):
        a = i + 1
        b = i + 2
        c = stride + i + 2
        d = stride + i + 1
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c} {d}/{d}/{d}")
    # Bottom cap (outward normal -Z) and top cap (outward normal +Z).
    for i in range(segs):
        a = i + 1
        b = i + 2
        lines.append(f"f {bot_c}/{bot_c}/{bot_c} {b}/{bot_c}/{bot_c} {a}/{bot_c}/{bot_c}")
    for i in range(segs):
        a = stride + i + 1
        b = stride + i + 2
        lines.append(f"f {top_c}/{top_c}/{top_c} {a}/{top_c}/{top_c} {b}/{top_c}/{top_c}")
    return "\n".join(lines) + "\n"


def make_uv_plate_obj(width=1.4, height=1.4, depth=0.08):
    """Thin flat box with exact [0,1]x[0,1] UVs on the front (-Y) face."""
    hx, hy, hz = width * 0.5, depth * 0.5, height * 0.5
    return f"""# synthetic flat UV plate (front face faces -Y)
v {-hx:.4f} {-hy:.4f} {-hz:.4f}
v {hx:.4f} {-hy:.4f} {-hz:.4f}
v {hx:.4f} {-hy:.4f} {hz:.4f}
v {-hx:.4f} {-hy:.4f} {hz:.4f}
v {-hx:.4f} {hy:.4f} {-hz:.4f}
v {hx:.4f} {hy:.4f} {-hz:.4f}
v {hx:.4f} {hy:.4f} {hz:.4f}
v {-hx:.4f} {hy:.4f} {hz:.4f}
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0.02 0.02
f 1/1 2/2 3/3 4/4
f 6/5 5/5 8/5 7/5
f 5/5 1/5 4/5 8/5
f 2/5 6/5 7/5 3/5
f 4/5 3/5 7/5 8/5
f 5/5 6/5 2/5 1/5
"""


def write_fixtures(d):
    fx = {}

    def put_text(name, content):
        p = d / name
        p.write_text(content, encoding="utf-8")
        fx[name] = name
        return p

    put_text("cyl_uv.obj", make_uv_cylinder_obj(segs=48, seam_front=False))
    put_text("cyl_uv_seam.obj", make_uv_cylinder_obj(segs=48, seam_front=True))
    put_text("cyl_uv_rot90.obj", make_uv_cylinder_obj(segs=48, uv_rotate_90=True, seam_front=False))
    put_text("plate_uv.obj", make_uv_plate_obj())

    # All-transparent PNG stuffed with loud neon magenta/green hidden RGB.
    def all_trans(x, y):
        return (255, 0, 255, 0) if ((x // 4 + y // 4) % 2 == 0) else (0, 255, 0, 0)

    write_png_rgba8(d / "all_trans_hidden.png", 64, 64, all_trans)
    fx["all_trans_hidden.png"] = "all_trans_hidden.png"

    # Solid opaque inks (straight RGBA, alpha=255).
    TEAL = (40, 145, 170)
    GRAY = (140, 140, 140)
    BLACK = (10, 10, 12)
    LIGHT = (242, 240, 232)

    write_png_rgba8(d / "opaque_teal.png", 64, 64, lambda x, y: (*TEAL, 255))
    write_png_rgba8(d / "opaque_gray.png", 64, 64, lambda x, y: (*GRAY, 255))
    write_png_rgba8(d / "opaque_black.png", 64, 64, lambda x, y: (*BLACK, 255))
    write_png_rgba8(d / "opaque_light.png", 64, 64, lambda x, y: (*LIGHT, 255))
    write_png_rgb8(d / "ctrl_teal_rgb.png", 64, 64, lambda x, y: TEAL)
    write_png_rgb8(d / "ctrl_gray_rgb.png", 64, 64, lambda x, y: GRAY)
    write_png_rgb8(d / "ctrl_light_rgb.png", 64, 64, lambda x, y: LIGHT)
    write_png_rgb8(d / "ctrl_black_rgb.png", 64, 64, lambda x, y: BLACK)

    # Partial asymmetric emblem around u=0.5 (front center of cyl_uv.obj).
    def make_partial(hidden_rgb):
        def fn(x, y):
            u = x / 127.0
            v = 1.0 - y / 127.0
            in_bar = 0.42 <= u <= 0.58 and 0.30 <= v <= 0.72
            in_foot = 0.42 <= u <= 0.62 and 0.30 <= v <= 0.40
            in_dot = (u - 0.56) ** 2 + (v - 0.66) ** 2 <= 0.045 ** 2
            if in_bar or in_foot or in_dot:
                return (38, 128, 185, 255)
            return (*hidden_rgb, 0)

        return fn

    write_png_rgba8(d / "partial_hidden_mag.png", 128, 128, make_partial((255, 0, 255)))
    write_png_rgba8(d / "partial_clean_zero.png", 128, 128, make_partial((0, 0, 0)))

    # 50% edge strip between opaque dark navy ink and alpha=0 hidden RGB.
    def make_edge50(hidden_rgb):
        def fn(x, y):
            u = x / 127.0
            if u < 0.38:
                return (28, 52, 92, 255)
            if u < 0.62:
                return (28, 52, 92, 128)
            return (*hidden_rgb, 0)

        return fn

    write_png_rgba8(d / "edge50_hidden_mag.png", 128, 128, make_edge50((255, 0, 255)))
    write_png_rgba8(d / "edge50_hidden_grn.png", 128, 128, make_edge50((0, 255, 0)))
    write_png_rgba8(d / "edge50_clean_zero.png", 128, 128, make_edge50((0, 0, 0)))

    # Continuous seam band crossing u=0 / u=1 with asymmetric markers.
    def seam_fn(x, y):
        u = x / 127.0
        v = 1.0 - y / 127.0
        in_band = (u <= 0.14 or u >= 0.86) and (0.35 <= v <= 0.65)
        # Asymmetric tick on u > 0.90 side above band.
        in_tick = (0.91 <= u <= 0.97) and (0.65 <= v <= 0.78)
        if in_band or in_tick:
            return (225, 95, 45, 255)
        return (0, 255, 255, 0) if v > 0.5 else (255, 255, 0, 0)

    write_png_rgba8(d / "seam_band.png", 128, 128, seam_fn)

    # Orientation / UV rotation marker: distinct quadrant ink colors.
    def orient_fn(x, y):
        u = x / 63.0
        v = 1.0 - y / 63.0
        if 0.36 <= u <= 0.48 and 0.52 <= v <= 0.68:
            return (220, 45, 45, 255)   # top-left red
        if 0.52 <= u <= 0.64 and 0.52 <= v <= 0.68:
            return (40, 185, 75, 255)   # top-right green
        if 0.36 <= u <= 0.48 and 0.32 <= v <= 0.48:
            return (40, 95, 225, 255)   # bottom-left blue
        return (255, 0, 255, 0)

    write_png_rgba8(d / "orient_quad.png", 64, 64, orient_fn)

    # Mipmap minification grid: 25% thin ink lines + 75% alpha=0 screaming hidden RGB.
    def make_minify(hidden_rgb):
        def fn(x, y):
            if (x % 8) < 2 or (y % 8) < 2:
                return (235, 238, 242, 255)
            return (*hidden_rgb, 0)

        return fn

    write_png_rgba8(d / "minify_hidden_mag.png", 256, 256, make_minify((255, 0, 255)))
    write_png_rgba8(d / "minify_clean_zero.png", 256, 256, make_minify((0, 0, 0)))

    # A -> B -> A same-path replacement fixtures.
    def swap_a(x, y):
        u = x / 127.0
        v = 1.0 - y / 127.0
        if (0.45 <= u <= 0.55 and 0.25 <= v <= 0.75) or (0.36 <= u <= 0.64 and 0.43 <= v <= 0.57):
            return (35, 95, 210, 255)
        return (255, 0, 0, 0)

    def swap_b(x, y):
        u = x / 127.0
        v = 1.0 - y / 127.0
        r = math.hypot(u - 0.5, v - 0.5)
        if 0.09 <= r <= 0.17:
            return (215, 85, 45, 255)
        return (0, 255, 0, 0)

    write_png_rgba8(d / "swap_a.png", 128, 128, swap_a)
    write_png_rgba8(d / "swap_b.png", 128, 128, swap_b)

    # Black-RGB alpha-only mask fixtures (RGB=(0,0,0) everywhere; artwork solely in alpha).
    IVORY = (238, 232, 218)

    def _mask_a_alpha(x, y):
        u = x / 127.0
        v = 1.0 - y / 127.0
        in_core = (0.46 <= u <= 0.54 and 0.28 <= v <= 0.72) or (0.38 <= u <= 0.62 and 0.44 <= v <= 0.56)
        in_halo = (0.43 <= u <= 0.57 and 0.25 <= v <= 0.75) or (0.35 <= u <= 0.65 and 0.41 <= v <= 0.59)
        if in_core:
            return 255
        if in_halo:
            return 128
        return 0

    def _mask_b_alpha(x, y):
        u = x / 127.0
        v = 1.0 - y / 127.0
        md = abs(u - 0.5) + abs(v - 0.5)
        if 0.11 <= md <= 0.17:
            return 255
        if 0.08 <= md <= 0.20:
            return 128
        return 0

    def _mask_edge50_alpha(x, y):
        u = x / 127.0
        if u < 0.38:
            return 255
        if u < 0.62:
            return 128
        return 0

    write_png_rgba8(d / "mask_all_trans_black.png", 64, 64, lambda x, y: (0, 0, 0, 0))
    write_png_rgba8(d / "mask_a_black.png", 128, 128, lambda x, y: (0, 0, 0, _mask_a_alpha(x, y)))
    write_png_rgba8(d / "mask_b_black.png", 128, 128, lambda x, y: (0, 0, 0, _mask_b_alpha(x, y)))
    write_png_rgba8(
        d / "mask_a_rgba_ctrl.png",
        128,
        128,
        lambda x, y: (*IVORY, _mask_a_alpha(x, y)) if _mask_a_alpha(x, y) > 0 else (0, 0, 0, 0),
    )
    write_png_rgba8(
        d / "mask_b_rgba_ctrl.png",
        128,
        128,
        lambda x, y: (*IVORY, _mask_b_alpha(x, y)) if _mask_b_alpha(x, y) > 0 else (0, 0, 0, 0),
    )
    write_png_rgba8(d / "mask_edge50_black.png", 128, 128, lambda x, y: (0, 0, 0, _mask_edge50_alpha(x, y)))
    write_png_rgba8(d / "mask_edge50_rgba_ctrl.png", 128, 128, lambda x, y: (*IVORY, _mask_edge50_alpha(x, y)))

    # 16-bit straight RGBA diagnostic probe.
    write_png_rgba16(
        d / "plate_16bit_rgba.png",
        32,
        32,
        lambda x, y: (10000, 38000, 46000, 65535) if x < 16 else (65535, 0, 65535, 0),
    )

    # Invalid/error inputs (CONTRACT §4 & §6).
    (d / "bad_corrupt.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDRtruncated")
    (d / "bad_interlaced.png").write_bytes(encode_png(8, 8, 6, 8, lambda x, y: (20, 40, 60, 255), interlace=1))
    (d / "bad_rgb_no_alpha.png").write_bytes(encode_png(8, 8, 2, 8, lambda x, y: (20, 40, 60)))
    (d / "bad_gray.png").write_bytes(encode_png(8, 8, 0, 8, lambda x, y: (128,)))
    (d / "bad_gray_alpha.png").write_bytes(encode_png(8, 8, 4, 8, lambda x, y: (128, 255)))
    # Straight RGBA PNG with forbidden tRNS chunk inserted before IDAT (8 sig + 25 IHDR = 33).
    base_rgba = encode_png(8, 8, 6, 8, lambda x, y: (20, 40, 60, 255))
    trns_chunk = _png_chunk(b"tRNS", b"\x00\x00\x00\x00\x00\x00")
    (d / "bad_trns.png").write_bytes(base_rgba[:33] + trns_chunk + base_rgba[33:])
    write_png_rgba8(d / "opaque_mask_black.png", 32, 32, lambda x, y: (0, 0, 0, 255))
    write_hdr_solid(d / "bad_hdr.hdr", 0.5, 0.5, 0.5)
    (d / "bad_not_png.txt").write_text("not an image\n", encoding="utf-8")

    # Tiny existing-material regression fixtures.
    write_hdr_solid(d / "exist_coat.hdr", 0.5, 0.5, 0.5)
    write_hdr_solid(d / "exist_rough.hdr", 0.25, 0.25, 0.25)
    write_png_rgb8(d / "exist_normal.png", 16, 16, lambda x, y: (128, 128, 255))
    write_png_rgb8(d / "exist_albedo.png", 16, 16, lambda x, y: (180, 120, 80))

    # Multi-slot index separation fixtures (CONTRACT §7: ti[3], bit 8, ti[4], ti[5] in sssColor.w).
    def write_hdr_fn(path, w, h, fn):
        def rgbe(cr, cg, cb):
            v = max(cr, cg, cb)
            if v < 1e-32:
                return (0, 0, 0, 0)
            m, e = math.frexp(v)
            s = m * 256.0 / v
            return (min(255, int(cr * s)), min(255, int(cg * s)), min(255, int(cb * s)), max(0, min(255, e + 128)))
        buf = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
        for y in range(h):
            for x in range(w):
                buf.extend(rgbe(*fn(x, y)))
        Path(path).write_bytes(bytes(buf))

    write_hdr_fn(d / "ms_coat.hdr", 32, 32, lambda x, y: (1.0, 1.0, 1.0) if x >= 16 else (0.0, 0.0, 0.0))
    write_hdr_solid(d / "ms_rough.hdr", 0.16, 0.16, 0.16)
    write_png_rgb8(d / "ms_albedo.png", 32, 32, lambda x, y: (210, 195, 175))
    write_png_rgb8(
        d / "ms_normal.png",
        32,
        32,
        lambda x, y: (215, 128, 220) if y < 16 else (40, 128, 220),
    )
    write_png_rgba8(
        d / "ms_ink_mask.png",
        64,
        64,
        lambda x, y: (0, 0, 0, 255) if (20 <= y < 44 and 12 <= x < 52) else (0, 0, 0, 0),
    )

    return {
        "teal": TEAL,
        "gray": GRAY,
        "black": BLACK,
        "light": LIGHT,
        "ivory": IVORY,
    }


# ---------------------------------------------------------------------------
# Bob invocation helpers
# ---------------------------------------------------------------------------


class Runner:
    def __init__(self, binary, work_dir, size, spp, ink_arg, detected_gpu, results):
        self.binary = Path(binary).resolve()
        self.work_dir = Path(work_dir)
        self.w, self.h = size
        self.spp = spp
        self.ink_arg = ink_arg
        self.detected_gpu = detected_gpu
        self.results = results
        self.counter = 0

    def _next_out(self, name):
        self.counter += 1
        return f"out_{self.counter:03d}_{name}.png"

    def run_cmd(self, args, *, stdin_text=None, timeout=120):
        with render_lock():
            t0 = time.monotonic()
            proc = subprocess.run(
                [str(self.binary), *args],
                cwd=self.work_dir,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            dt = time.monotonic() - t0
        return proc, dt

    def eval_json(self, script_path, *, extra_args=()):
        proc, dt = self.run_cmd(["eval", "--json", "--full", *extra_args, str(script_path)])
        if proc.returncode != 0:
            raise RuntimeError(f"eval failed rc={proc.returncode}: {proc.stderr.strip()}")
        return json.loads(proc.stdout), dt

    def render_scene(self, label, script_text, *, backend="cpu", transparent=False, script_name=None, expect_ok=True):
        """Run a Bob render and enforce backend authenticity."""
        if script_name is None:
            script_name = f"sc_{self.counter + 1:03d}_{label}.pipe"
        script_path = self.work_dir / script_name
        if script_text is not None:
            script_path.write_text(script_text, encoding="utf-8")
        out_name = self._next_out(f"{label}_{backend}")
        out_path = self.work_dir / out_name
        out_path.unlink(missing_ok=True)
        cmd = ["render", "--out", out_name]
        if backend == "cpu":
            cmd.append("--cpu")
        elif backend == "gpu":
            cmd.append("--gpu")
        elif backend == "auto":
            pass
        else:
            raise ValueError(f"unknown backend={backend}")
        cmd.append(script_name)
        proc, dt = self.run_cmd(cmd)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        fallback_note = "note: rendering on the CPU:" in combined
        rlines = parse_render_lines(combined)
        kv = parse_kv(rlines[-1]) if rlines else {}
        info = {
            "label": label,
            "requested_backend": backend,
            "rc": proc.returncode,
            "elapsed_s": round(dt, 4),
            "actual_backend": kv.get("backend", ""),
            "device": kv.get("device", ""),
            "fallback_note": fallback_note,
            "render_line": rlines[-1] if rlines else "",
            "stderr_tail": (proc.stderr or "").strip()[-400:],
            "out_path": str(out_path) if out_path.exists() else "",
        }
        if not expect_ok:
            return info, None

        if proc.returncode != 0:
            raise RuntimeError(f"{label} ({backend}) failed rc={proc.returncode}: {info['stderr_tail']}")
        if not rlines:
            raise RuntimeError(f"{label} ({backend}) missing render stats line")
        if backend == "cpu":
            if kv.get("backend") != "cpu":
                raise RuntimeError(f"{label} (cpu) unexpected backend={kv.get('backend')!r}")
        elif backend in ("gpu", "auto"):
            if fallback_note:
                raise RuntimeError(f"{label} ({backend}) fell back to CPU (NOT counted as Metal success): {combined.strip()[:300]}")
            if kv.get("backend") != "metal":
                raise RuntimeError(f"{label} ({backend}) did not use Metal: backend={kv.get('backend')!r} (NOT counted as Metal success)")
            if self.detected_gpu and kv.get("device") != self.detected_gpu:
                raise RuntimeError(f"{label} ({backend}) device mismatch: got {kv.get('device')!r}, expected {self.detected_gpu!r}")

        img = read_png(out_path)
        if transparent and img[2] != 4:
            raise RuntimeError(f"{label} ({backend}) expected RGBA PNG, got ch={img[2]}")
        return info, img


# ---------------------------------------------------------------------------
# Scene templates
# ---------------------------------------------------------------------------


def cyl_rig(w, h, spp, *, cam="(0,-2.45,0.72)", look="(0,0,0.70)", fov=38, seed=17, transparent=False, backdrop=None, ground=True):
    bg = ""
    if backdrop is not None:
        # Use a named (non-underscore) emissive box so Bob exports it reliably from both sides.
        bg = f'bg = box(8, 0.1, 8) | move(0, 1.35, 0.7) | mat(color={backdrop}, emissive={backdrop}, emission=4.0, roughness=1)\n'
    tr = "true" if transparent else "false"
    gr = "true" if ground and not transparent else "false"
    return (
        bg
        + 'world(color=(0.55,0.57,0.60),strength=0.75)\n'
        + 'light("area",at=(-1.6,-2.2,2.0),look=(0,0,0.7),size=(1.5,1.5),power=55)\n'
        + 'light("area",at=(1.7,-1.5,1.2),look=(0,0,0.7),size=(1.4,1.4),power=24)\n'
        + f'camera({cam},{look},fov={fov})\n'
        + f'render(size=({w},{h}),spp={spp},bounces=4,seed={seed},threads=1,denoise=false,exposure=0,bloom=0,transparent={tr},ground={gr})\n'
    )


def plate_rig(w, h, spp, *, cam="(0,-2.15,0)", look="(0,0,0)", fov=40, seed=23, transparent=False, ground=False):
    tr = "true" if transparent else "false"
    gr = "true" if ground else "false"
    return (
        'world(color=(0.38,0.38,0.40),strength=0.65)\n'
        + 'light("area",at=(-0.9,-2.2,1.2),look=(0,0,0),size=(1.4,1.4),power=36)\n'
        + f'camera({cam},{look},fov={fov})\n'
        + f'render(size=({w},{h}),spp={spp},bounces=3,seed={seed},threads=1,denoise=false,exposure=0,bloom=0,transparent={tr},ground={gr})\n'
    )


# ---------------------------------------------------------------------------
# Assertions helper
# ---------------------------------------------------------------------------


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Test suites
# ---------------------------------------------------------------------------


def run_baseline_audit(runner, fx, colors, args):
    """Verify unmodified baseline lacks `ink_tex` cleanly and still renders non-ink scenes."""
    out = {"mode": "baseline-audit", "ink_arg": runner.ink_arg, "probes": {}}
    print(f"[baseline-audit] Checking unmodified baseline for `{runner.ink_arg}` support...")

    # Control: bare UV cylinder renders without ink_tex.
    bare_pipe = (
        'body = load("cyl_uv.obj") | mat(color=(0.82,0.84,0.88), metallic=1, roughness=0.14)\n'
        + cyl_rig(runner.w, runner.h, min(runner.spp, 8))
    )
    for b in ("cpu", "gpu", "auto"):
        info, _ = runner.render_scene("base_bare_ctrl", bare_pipe, backend=b, expect_ok=False)
        out["probes"][f"bare_ctrl_{b}"] = info
        print(f"  bare_ctrl ({b}): rc={info['rc']} backend={info['actual_backend']} device={info['device']!r} fallback={info['fallback_note']}")

    # Probe ink_tex on CPU, --gpu, and auto.
    ink_pipe = (
        f'body = load("cyl_uv.obj") | mat(color=(0.82,0.84,0.88), metallic=1, roughness=0.14, {runner.ink_arg}="partial_hidden_mag.png", uv=true)\n'
        + cyl_rig(runner.w, runner.h, min(runner.spp, 8))
    )
    unsupported = True
    for b in ("cpu", "gpu", "auto"):
        info, _ = runner.render_scene("base_ink_probe", ink_pipe, backend=b, expect_ok=False)
        out["probes"][f"ink_probe_{b}"] = info
        print(f"  ink_probe ({b}): rc={info['rc']} backend={info['actual_backend']} fallback={info['fallback_note']} err={info['stderr_tail']!r}")
        if info["rc"] == 0 and info["actual_backend"] in ("cpu", "metal"):
            unsupported = False
    out["baseline_unsupported_confirmed"] = unsupported
    if unsupported:
        print(f"[baseline-audit] Confirmed: `{runner.ink_arg}` is rejected/unsupported on this baseline.")
    else:
        print(f"[baseline-audit] Notice: `{runner.ink_arg}` executed with rc=0 on this binary (verify if candidate binary was passed).")
    return out


def run_candidate_suite(runner, fx, colors, args, *, use_metal):
    """Run the full public regression contract in either `cpu` or `parity` mode."""
    selected = set(args.case) if args.case else None

    def want(group):
        return selected is None or group in selected

    w, h, spp = runner.w, runner.h, runner.spp
    ink = runner.ink_arg
    montage_tiles = []
    report = {
        "mode": args.mode,
        "ink_arg": ink,
        "detected_gpu": runner.detected_gpu if use_metal else "",
        "metal_status": "pending" if use_metal else "not_run",
        "mtl_debug_layer": os.environ.get("MTL_DEBUG_LAYER", ""),
        "scope_notes": {
            "swap_aba_mode": "fresh_cli_process_per_run",
            "live_preview_window_watch": "not_run_in_headless_suite",
        },
        "groups": {},
        "parity": {},
        "errors": [],
        "diagnostics": {},
    }

    def render_pair(label, pipe_text, *, transparent=False, save_tile=False, check_auto=False):
        """Render on CPU, and optionally on Metal (--gpu + optional auto with no fallback)."""
        c_info, c_img = runner.render_scene(label, pipe_text, backend="cpu", transparent=transparent)
        m_img = None
        if use_metal:
            g_info, m_img = runner.render_scene(label, pipe_text, backend="gpu", transparent=transparent)
            pm = metrics(c_img, m_img)
            report["parity"][label] = {
                "cpu_backend": c_info["actual_backend"],
                "gpu_backend": g_info["actual_backend"],
                "device": g_info["device"],
                "mae": round(pm["mae"], 5),
                "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf",
                "max_abs": pm["max_abs"],
            }
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"{label}: CPU vs Metal parity failed: {pm}")
            if check_auto:
                a_info, a_img = runner.render_scene(label, pipe_text, backend="auto", transparent=transparent)
                am = metrics(m_img, a_img)
                report["parity"][label]["auto_backend"] = a_info["actual_backend"]
                report["parity"][label]["auto_vs_gpu_mae"] = round(am["mae"], 5)
                report["parity"][label]["auto_vs_gpu_max"] = am["max_abs"]
                check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"{label}: auto vs --gpu mismatch: {am}")
        if save_tile:
            montage_tiles.append((label, m_img if m_img is not None else c_img))
        return c_img, m_img

    # --- 1. Bare metal & all-transparent with hidden RGB ---
    silver_mat = "color=(0.86,0.88,0.92), metallic=1, roughness=0.14"
    gold_mat = "color=(0.95,0.65,0.22), metallic=1, roughness=0.14"
    dark_mat = "color=(0.14,0.16,0.20), metallic=1, roughness=0.16"
    rig_c = cyl_rig(w, h, spp)

    if want("base") or want("opaque") or want("partial") or want("swap") or want("opacity"):
        bare_silver_cpu, bare_silver_gpu = render_pair(
            "bare_silver",
            f'body = load("cyl_uv.obj") | mat({silver_mat})\n{rig_c}',
            save_tile=True,
            check_auto=True,
        )

    if want("base"):
        trans_cpu, trans_gpu = render_pair(
            "all_trans_hidden",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="all_trans_hidden.png", uv=true)\n{rig_c}',
            save_tile=True,
            check_auto=True,
        )
        m_trans = metrics(bare_silver_cpu, trans_cpu)
        check(m_trans["mae"] < 0.5 and m_trans["max_abs"] <= 2, f"all_trans_hidden CPU != bare: {m_trans}")
        if use_metal:
            mg_trans = metrics(bare_silver_gpu, trans_gpu)
            check(mg_trans["mae"] < 1.0 and mg_trans["max_abs"] <= 4, f"all_trans_hidden Metal != bare: {mg_trans}")
        report["groups"]["base_all_transparent"] = {"status": "PASS", "cpu_vs_bare": m_trans}

    # --- 2. Opaque ink non-metallic satin proof (teal, gray on gold, black, light) ---
    if want("opaque"):
        teal_pipe = f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="opaque_teal.png", uv=true)\n{rig_c}'
        teal_cpu, _ = render_pair("opaque_teal", teal_pipe, save_tile=True, check_auto=True)
        metal_teal_cpu, _ = render_pair(
            "ctrl_metal_teal",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, texture="ctrl_teal_rgb.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        # Sweep dielectric satin roughness candidates unless CONTRACT.md gave an exact value.
        teal_srgb = rgb8_to_pipe_srgb(colors["teal"])
        r_candidates = [args.satin_rough] if args.satin_rough is not None else [0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.65]
        best_r, best_m, best_img = None, None, None
        for r_val in r_candidates:
            _, ref_cpu = runner.render_scene(
                f"ref_diel_teal_{int(r_val*100)}",
                f'body = load("cyl_uv.obj") | mat(color={teal_srgb}, metallic=0, roughness={r_val})\n{rig_c}',
                backend="cpu",
            )
            rm = metrics(teal_cpu, ref_cpu)
            if best_m is None or rm["mae"] < best_m["mae"]:
                best_r, best_m, best_img = r_val, rm, ref_cpu
        montage_tiles.append((f"ref_diel_r{best_r}", best_img))
        vs_bare = metrics(teal_cpu, bare_silver_cpu)
        vs_metal_ctrl = metrics(teal_cpu, metal_teal_cpu)
        check(vs_bare["mae"] > 10.0, f"opaque_teal too close to bare metal: {vs_bare}")
        check(vs_metal_ctrl["mae"] > 4.0, f"opaque_teal too close to metal-tinted texture control: {vs_metal_ctrl}")
        check(best_m["mae"] < vs_metal_ctrl["mae"] * 0.6, f"opaque_teal not closer to dielectric satin than metal control: diel={best_m}, metal={vs_metal_ctrl}")
        if args.satin_rough is not None:
            check(best_m["mae"] < 2.0, f"opaque_teal does not match contract satin roughness {args.satin_rough}: {best_m}")

        # Neutral gray ink on warm gold metal: proves NO gold metallic tint bleeds into ink.
        bare_gold_cpu, _ = render_pair("bare_gold", f'body = load("cyl_uv.obj") | mat({gold_mat})\n{rig_c}')
        gray_on_gold_cpu, _ = render_pair(
            "opaque_gray_on_gold",
            f'body = load("cyl_uv.obj") | mat({gold_mat}, {ink}="opaque_gray.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        gray_srgb = rgb8_to_pipe_srgb(colors["gray"])
        _, gray_diel_cpu = runner.render_scene(
            "ref_diel_gray",
            f'body = load("cyl_uv.obj") | mat(color={gray_srgb}, metallic=0, roughness={best_r})\n{rig_c}',
            backend="cpu",
        )
        gold_rb = abs(roi_mean(bare_gold_cpu, 0.38, 0.32, 0.62, 0.68)[0] - roi_mean(bare_gold_cpu, 0.38, 0.32, 0.62, 0.68)[2])
        ink_rb = abs(roi_mean(gray_on_gold_cpu, 0.38, 0.32, 0.62, 0.68)[0] - roi_mean(gray_on_gold_cpu, 0.38, 0.32, 0.62, 0.68)[2])
        gray_diel_m = metrics(gray_on_gold_cpu, gray_diel_cpu)
        check(gold_rb > 20.0, f"gold baseline not warm enough: |R-B|={gold_rb:.2f}")
        check(ink_rb < 8.0, f"neutral gray ink on gold kept warm metal tint: |R-B|={ink_rb:.2f}")
        check(gray_diel_m["mae"] < metrics(gray_on_gold_cpu, bare_gold_cpu)["mae"] * 0.25, f"gray ink too far from neutral dielectric ref: {gray_diel_m}")

        # Black ink on bright silver metal.
        black_cpu, _ = render_pair(
            "black_ink",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="opaque_black.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        _, black_metal_ctrl = runner.render_scene(
            "ctrl_black_metal",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, texture="ctrl_black_rgb.png", uv=true)\n{rig_c}',
            backend="cpu",
        )
        bare_luma = luma(roi_mean(bare_silver_cpu, 0.38, 0.32, 0.62, 0.68))
        black_luma = luma(roi_mean(black_cpu, 0.38, 0.32, 0.62, 0.68))
        check(black_luma < bare_luma - 50.0, f"black ink not dark enough vs silver: black={black_luma:.1f}, bare={bare_luma:.1f}")
        black_vs_mctrl = metrics(black_cpu, black_metal_ctrl)
        check(black_vs_mctrl["mae"] > 0.5 or black_luma > luma(roi_mean(black_metal_ctrl, 0.38, 0.32, 0.62, 0.68)) + 0.5,
              f"black ink indistinguishable from metallic black control: {black_vs_mctrl}")

        # Light ink on dark metal.
        bare_dark_cpu, _ = render_pair("bare_dark", f'body = load("cyl_uv.obj") | mat({dark_mat})\n{rig_c}')
        light_cpu, _ = render_pair(
            "light_ink",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="opaque_light.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        dark_luma = luma(roi_mean(bare_dark_cpu, 0.38, 0.32, 0.62, 0.68))
        light_luma = luma(roi_mean(light_cpu, 0.38, 0.32, 0.62, 0.68))
        check(light_luma > dark_luma + 50.0, f"light ink not bright enough on dark metal: light={light_luma:.1f}, dark={dark_luma:.1f}")

        report["groups"]["opaque_nonmetallic_satin"] = {
            "status": "PASS",
            "best_fit_dielectric_roughness": best_r,
            "teal_vs_best_diel_mae": round(best_m["mae"], 4),
            "teal_vs_metal_ctrl_mae": round(vs_metal_ctrl["mae"], 4),
            "gold_rb_delta": round(gold_rb, 2),
            "gray_ink_on_gold_rb_delta": round(ink_rb, 2),
            "black_luma": round(black_luma, 2),
            "bare_silver_luma": round(bare_luma, 2),
            "light_luma": round(light_luma, 2),
            "bare_dark_luma": round(dark_luma, 2),
        }

    # --- 3. Partial graphic & hidden RGB bleed on cylinder ---
    if want("partial"):
        pmag_cpu, _ = render_pair(
            "partial_hidden_mag",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="partial_hidden_mag.png", uv=true)\n{rig_c}',
            save_tile=True,
            check_auto=True,
        )
        pclean_cpu, _ = render_pair(
            "partial_clean_zero",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="partial_clean_zero.png", uv=true)\n{rig_c}',
        )
        bleed_partial = metrics(pmag_cpu, pclean_cpu)
        check(bleed_partial["mae"] < 0.8 and bleed_partial["max_abs"] <= 4, f"hidden RGB leaked in partial graphic: {bleed_partial}")
        diff_vs_bare = metrics(pmag_cpu, bare_silver_cpu)
        check(diff_vs_bare["mae"] > 1.5, f"partial graphic did not show ink: {diff_vs_bare}")
        report["groups"]["partial_and_hidden_rgb"] = {
            "status": "PASS",
            "mag_vs_clean": bleed_partial,
            "vs_bare_mae": round(diff_vs_bare["mae"], 4),
        }

    # --- 4. 50% edge blend & hidden RGB bleed on flat UV plate ---
    if want("edge50"):
        rig_p = plate_rig(w, h, spp)
        p_bare_cpu, _ = render_pair("plate_bare", f'p = load("plate_uv.obj") | mat({silver_mat})\n{rig_p}')
        p_mag_cpu, p_mag_gpu = render_pair(
            "edge50_mag",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="edge50_hidden_mag.png", uv=true)\n{rig_p}',
            save_tile=True,
            check_auto=True,
        )
        p_grn_cpu, _ = render_pair(
            "edge50_grn",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="edge50_hidden_grn.png", uv=true)\n{rig_p}',
        )
        p_cln_cpu, _ = render_pair(
            "edge50_clean",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="edge50_clean_zero.png", uv=true)\n{rig_p}',
        )
        m_mc = metrics(p_mag_cpu, p_cln_cpu)
        m_mg = metrics(p_mag_cpu, p_grn_cpu)
        check(m_mc["mae"] < 0.8 and m_mc["max_abs"] <= 4, f"50% edge magenta bleed vs clean: {m_mc}")
        check(m_mg["mae"] < 0.8 and m_mg["max_abs"] <= 4, f"50% edge magenta vs green bleed: {m_mg}")
        # Verify left (opaque), center (50% blend), right (alpha=0 bare) against exact analytic blend.
        left_l = luma(roi_mean(p_mag_cpu, 0.24, 0.35, 0.36, 0.65))
        mid_l = luma(roi_mean(p_mag_cpu, 0.44, 0.35, 0.56, 0.65))
        right_l = luma(roi_mean(p_mag_cpu, 0.66, 0.35, 0.78, 0.65))
        right_bare_m = roi_metrics(p_mag_cpu, p_bare_cpu, 0.66, 0.35, 0.78, 0.65)
        check(right_bare_m["mae"] < 0.5 and right_bare_m["max_abs"] <= 2, f"alpha=0 side of 50% edge plate altered substrate: {right_bare_m}")
        # Analytic 128/255 linear-space material blend on the exact off-axis specular rig.
        a_mid = 128.0 / 255.0
        navy_srgb = (28.0 / 255.0, 52.0 / 255.0, 92.0 / 255.0)
        mix_srgb = fmt_pipe_rgb(blend_srgb_in_linear((0.86, 0.88, 0.92), navy_srgb, a_mid))
        mix_r = (1.0 - a_mid) * 0.14 + a_mid * args.satin_rough
        mix_ior = (1.0 - a_mid) * 1.45 + a_mid * 1.5
        mid_ref_c, mid_ref_g = render_pair(
            "edge50_analytic_mid_ref",
            f'p = load("plate_uv.obj") | mat(color={mix_srgb}, metallic={1.0 - a_mid:.6f}, roughness={mix_r:.6f}, ior={mix_ior:.6f})\n{rig_p}',
        )
        mid_vs_ref = roi_metrics(p_mag_cpu, mid_ref_c, 0.44, 0.35, 0.56, 0.65)
        check(mid_vs_ref["mae"] < 0.5 and mid_vs_ref["max_abs"] <= 2, f"50% alpha band failed exact analytic blend (CPU): {mid_vs_ref}")
        if use_metal:
            gmid_vs_ref = roi_metrics(p_mag_gpu, mid_ref_g, 0.44, 0.35, 0.56, 0.65)
            check(gmid_vs_ref["mae"] < 1.0 and gmid_vs_ref["max_abs"] <= 3, f"50% alpha band failed exact analytic blend (Metal): {gmid_vs_ref}")
        # Negative control: mid must clearly differ from both opaque (left) and bare (right).
        check(abs(mid_l - left_l) > 5.0 and abs(mid_l - right_l) > 5.0, f"50% band collapsed onto endpoint: left={left_l:.1f}, mid={mid_l:.1f}, right={right_l:.1f}")
        report["groups"]["edge_50_and_bleed"] = {
            "status": "PASS",
            "mag_vs_clean": m_mc,
            "mag_vs_green": m_mg,
            "left_opaque_luma": round(left_l, 2),
            "mid_50_luma": round(mid_l, 2),
            "right_bare_luma": round(right_l, 2),
            "right_vs_bare_mae": round(right_bare_m["mae"], 4),
            "mid_vs_analytic_ref_cpu": mid_vs_ref,
        }

    # --- 5. Mipmap / UV minification with screaming hidden magenta ---
    if want("mipmap"):
        rig_far = plate_rig(48, 48, max(spp, 16), cam="(0,-8.5,0)", look="(0,0,0)", fov=35)
        min_mag_cpu, _ = render_pair(
            "minify_hidden_mag",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="minify_hidden_mag.png", uv=true)\n{rig_far}',
            save_tile=True,
        )
        min_cln_cpu, _ = render_pair(
            "minify_clean_zero",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="minify_clean_zero.png", uv=true)\n{rig_far}',
        )
        mm = metrics(min_mag_cpu, min_cln_cpu)
        mag_shift = magenta_excess(roi_mean(min_mag_cpu, 0.35, 0.35, 0.65, 0.65)) - magenta_excess(roi_mean(min_cln_cpu, 0.35, 0.35, 0.65, 0.65))
        check(mm["mae"] < 1.2 and abs(mag_shift) < 2.0, f"mipmap hidden RGB bleed detected: {mm}, magenta_shift={mag_shift:.2f}")
        report["groups"]["mipmap_minification_bleed"] = {
            "status": "PASS",
            "mag_vs_clean": mm,
            "magenta_excess_shift": round(mag_shift, 3),
        }

    # --- 6. UV seam continuity ---
    if want("seam"):
        seam_cpu, _ = render_pair(
            "uv_seam_band",
            f'body = load("cyl_uv_seam.obj") | mat({silver_mat}, {ink}="seam_band.png", uv=true)\n{rig_c}',
            save_tile=True,
            check_auto=True,
        )
        seam_bare_cpu, _ = render_pair("uv_seam_bare", f'body = load("cyl_uv_seam.obj") | mat({silver_mat})\n{rig_c}')
        # Verify center band wrapping u=0/1 is inked on both left and right sides of seam.
        s_left = roi_mean(seam_cpu, 0.43, 0.44, 0.49, 0.56)
        s_mid = roi_mean(seam_cpu, 0.48, 0.44, 0.52, 0.56)
        s_right = roi_mean(seam_cpu, 0.51, 0.44, 0.57, 0.56)
        b_mid = roi_mean(seam_bare_cpu, 0.48, 0.44, 0.52, 0.56)
        check(abs(s_mid[0] - b_mid[0]) + abs(s_mid[2] - b_mid[2]) > 25.0, f"seam band missing across u=0/1: ink={s_mid}, bare={b_mid}")
        # Seam center should stay close to its adjacent inked neighbors (no hidden-RGB gap!).
        check(abs(magenta_excess(s_mid) - magenta_excess(s_left)) < 8.0 and abs(s_mid[0] - s_left[0]) < 25.0 and abs(s_mid[0] - s_right[0]) < 25.0,
              f"seam discontinuity detected: left={s_left}, mid={s_mid}, right={s_right}")
        report["groups"]["uv_seam"] = {
            "status": "PASS",
            "left_rgb": [round(x, 1) for x in s_left[:3]],
            "mid_rgb": [round(x, 1) for x in s_mid[:3]],
            "right_rgb": [round(x, 1) for x in s_right[:3]],
        }

    # --- 7. UV rotation and part rotation ---
    if want("rotation"):
        ori0_cpu, _ = render_pair(
            "orient_0",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="orient_quad.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        ori_uv90_cpu, _ = render_pair(
            "orient_uv90",
            f'body = load("cyl_uv_rot90.obj") | mat({silver_mat}, {ink}="orient_quad.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        ori_rot90_cpu, _ = render_pair(
            "orient_part_rot90",
            f'body = load("cyl_uv.obj") | rot(0,0,90) | mat({silver_mat}, {ink}="orient_quad.png", uv=true)\n{rig_c}',
        )
        m_uv90 = metrics(ori0_cpu, ori_uv90_cpu)
        m_rot90 = metrics(ori0_cpu, ori_rot90_cpu)
        check(m_uv90["mae"] > 1.5, f"UV-rotated mesh did not rotate ink: {m_uv90}")
        check(m_rot90["mae"] > 1.5, f"Part rotation did not rotate ink: {m_rot90}")
        report["groups"]["uv_rotation"] = {
            "status": "PASS",
            "uv90_vs_0_mae": round(m_uv90["mae"], 4),
            "part_rot90_vs_0_mae": round(m_rot90["mae"], 4),
        }

    # --- 8. Distinction from substrate transparency ---
    if want("opacity"):
        rig_bg = cyl_rig(w, h, spp, backdrop="(0.0,1.0,0.0)", ground=False)
        op_ink_cpu, _ = render_pair(
            "opacity_backdrop_ink",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="edge50_hidden_mag.png", uv=true)\n{rig_bg}',
            save_tile=True,
        )
        op_bare_cpu, _ = render_pair(
            "opacity_backdrop_bare",
            f'body = load("cyl_uv.obj") | mat({silver_mat})\n{rig_bg}',
        )
        _, op_semi_ctrl = runner.render_scene(
            "opacity_ctrl_substrate_alpha",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, alpha=0.5)\n{rig_bg}',
            backend="cpu",
        )
        # On the transparent-ink region (right side of edge50), ink_tex must keep opaque metal (not leak green backdrop).
        ink_r = roi_mean(op_ink_cpu, 0.56, 0.42, 0.63, 0.58)
        bare_r = roi_mean(op_bare_cpu, 0.56, 0.42, 0.63, 0.58)
        semi_r = roi_mean(op_semi_ctrl, 0.56, 0.42, 0.63, 0.58)
        check((semi_r[1] - semi_r[0]) > (bare_r[1] - bare_r[0]) + 15.0,
              f"substrate alpha=0.5 control did not reveal green backdrop: semi={semi_r}, bare={bare_r}")
        check(abs((ink_r[1] - ink_r[0]) - (bare_r[1] - bare_r[0])) < 5.0,
              f"ink_tex alpha=0 leaked backdrop like substrate transparency: ink={ink_r}, bare={bare_r}")

        # With render(transparent=true), ALL interior cylinder pixels (alpha=0, 0.5, 1.0 ink) must keep output alpha=255.
        rig_tr = cyl_rig(w, h, spp, transparent=True, ground=False)
        tr_cpu, tr_gpu = render_pair(
            "opacity_output_alpha",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="edge50_hidden_mag.png", uv=true)\n{rig_tr}',
            transparent=True,
            save_tile=True,
            check_auto=True,
        )
        a_lo, a_hi = roi_min_max_ch(tr_cpu, 3, 0.36, 0.25, 0.64, 0.75)
        bg_lo, bg_hi = roi_min_max_ch(tr_cpu, 3, 0.02, 0.02, 0.10, 0.10)
        check(a_lo == 255 and a_hi == 255, f"CPU output alpha hole inside body ROI: min={a_lo}, max={a_hi}")
        check(bg_hi == 0, f"CPU sky corner not transparent: max={bg_hi}")
        if use_metal:
            ga_lo, ga_hi = roi_min_max_ch(tr_gpu, 3, 0.36, 0.25, 0.64, 0.75)
            check(ga_lo == 255 and ga_hi == 255, f"Metal output alpha hole inside body ROI: min={ga_lo}, max={ga_hi}")
        report["groups"]["substrate_opacity_distinction"] = {
            "status": "PASS",
            "body_alpha_range_cpu": [a_lo, a_hi],
            "sky_alpha_range_cpu": [bg_lo, bg_hi],
            "green_excess_ink": round(ink_r[1] - ink_r[0], 2),
            "green_excess_bare": round(bare_r[1] - bare_r[0], 2),
            "green_excess_semi_ctrl": round(semi_r[1] - semi_r[0], 2),
        }

    # --- 9. Same-path A -> B -> A replacement & mesh/scene hash invariance ---
    if want("swap"):
        obj_path = runner.work_dir / "cyl_uv.obj"
        plate_path = runner.work_dir / "plate.png"
        swap_pipe = f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", uv=true)\n{rig_c}'
        bare_pipe_path = runner.work_dir / "hash_bare.pipe"
        bare_pipe_path.write_text(f'body = load("cyl_uv.obj") | mat({silver_mat})\n{rig_c}', encoding="utf-8")
        swap_pipe_path = runner.work_dir / "swap_scene.pipe"
        swap_pipe_path.write_text(swap_pipe, encoding="utf-8")

        obj_hash_0 = sha256_file(obj_path)
        pipe_hash_0 = sha256_file(swap_pipe_path)
        eval_bare, _ = runner.eval_json(bare_pipe_path)

        shutil.copyfile(runner.work_dir / "swap_a.png", plate_path)
        eval_a1, _ = runner.eval_json(swap_pipe_path)
        # Keep the exact fixed scene file name on disk for all three runs.
        c_a1, a1_img = runner.render_scene("swap_A1", None, backend="cpu", script_name="swap_scene.pipe")
        g_a1 = m_a1 = None
        if use_metal:
            g_a1, m_a1 = runner.render_scene("swap_A1", None, backend="gpu", script_name="swap_scene.pipe")
            a_a1, auto_a1 = runner.render_scene("swap_A1", None, backend="auto", script_name="swap_scene.pipe")
            pm = metrics(a1_img, m_a1)
            am = metrics(m_a1, auto_a1)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"swap_A1 parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"swap_A1 auto vs --gpu mismatch: {am}")
            report["parity"]["swap_A1"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": g_a1["device"], "auto_backend": a_a1["actual_backend"]}
        montage_tiles.append(("swap_A1", m_a1 if m_a1 is not None else a1_img))

        shutil.copyfile(runner.work_dir / "swap_b.png", plate_path)
        eval_b, _ = runner.eval_json(swap_pipe_path)
        c_b, b_img = runner.render_scene("swap_B", None, backend="cpu", script_name="swap_scene.pipe")
        m_b = None
        if use_metal:
            g_b, m_b = runner.render_scene("swap_B", None, backend="gpu", script_name="swap_scene.pipe")
            a_b, auto_b = runner.render_scene("swap_B", None, backend="auto", script_name="swap_scene.pipe")
            pm = metrics(b_img, m_b)
            am = metrics(m_b, auto_b)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"swap_B parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"swap_B auto vs --gpu mismatch: {am}")
            report["parity"]["swap_B"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": g_b["device"], "auto_backend": a_b["actual_backend"]}
        montage_tiles.append(("swap_B", m_b if m_b is not None else b_img))

        shutil.copyfile(runner.work_dir / "swap_a.png", plate_path)
        eval_a2, _ = runner.eval_json(swap_pipe_path)
        c_a2, a2_img = runner.render_scene("swap_A2", None, backend="cpu", script_name="swap_scene.pipe")
        m_a2 = None
        if use_metal:
            g_a2, m_a2 = runner.render_scene("swap_A2", None, backend="gpu", script_name="swap_scene.pipe")
            a_a2, auto_a2 = runner.render_scene("swap_A2", None, backend="auto", script_name="swap_scene.pipe")
            pm = metrics(a2_img, m_a2)
            am = metrics(m_a2, auto_a2)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"swap_A2 parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"swap_A2 auto vs --gpu mismatch: {am}")
            report["parity"]["swap_A2"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": g_a2["device"], "auto_backend": a_a2["actual_backend"]}
        montage_tiles.append(("swap_A2", m_a2 if m_a2 is not None else a2_img))

        obj_hash_1 = sha256_file(obj_path)
        pipe_hash_1 = sha256_file(swap_pipe_path)
        check(obj_hash_0 == obj_hash_1, "OBJ file SHA-256 changed during A->B->A swap")
        check(pipe_hash_0 == pipe_hash_1, "scene .pipe file SHA-256 changed during A->B->A swap")
        check(eval_bare["parts"] == eval_a1["parts"] == eval_b["parts"] == eval_a2["parts"],
              f"evaluated mesh parts differed across bare/A/B/A: {eval_bare['parts']} vs {eval_b['parts']}")

        ab = metrics(a1_img, b_img)
        aa = metrics(a1_img, a2_img)
        check(ab["mae"] > 3.0, f"A->B replacement did not visibly update image: {ab}")
        check(aa["mae"] == 0.0 and aa["max_abs"] == 0, f"CPU A1 vs A2 not bit-identical after swap: {aa}")
        if use_metal:
            gab = metrics(m_a1, m_b)
            gaa = metrics(m_a1, m_a2)
            check(gab["mae"] > 3.0, f"Metal A->B replacement did not visibly update image: {gab}")
            check(gaa["mae"] < 0.5 and gaa["max_abs"] <= 2, f"Metal A1 vs A2 drifted after swap: {gaa}")

        # Exported STL mesh hash invariance check (bare vs ink_tex).
        proc_b, _ = runner.run_cmd(["eval", "-q", "--out", "mesh_bare.stl", "hash_bare.pipe"])
        proc_i, _ = runner.run_cmd(["eval", "-q", "--out", "mesh_ink.stl", "swap_scene.pipe"])
        check(proc_b.returncode == 0 and proc_i.returncode == 0, "STL export failed during hash check")
        stl_bare = sha256_file(runner.work_dir / "mesh_bare.stl")
        stl_ink = sha256_file(runner.work_dir / "mesh_ink.stl")
        check(stl_bare == stl_ink, f"Exported STL hash changed with ink_tex: {stl_bare} vs {stl_ink}")

        report["groups"]["same_path_swap_aba_and_hashes"] = {
            "status": "PASS",
            "obj_sha256": obj_hash_0,
            "pipe_sha256": pipe_hash_0,
            "stl_sha256": stl_bare,
            "parts_identical": True,
            "A_vs_B_mae_cpu": round(ab["mae"], 4),
            "A1_vs_A2_cpu": aa,
        }

    # --- 10. Black-RGB alpha-only mask with fixed solid ink-color option (A->B->A + controls) ---
    if want("black_mask"):
        ink_col = args.ink_color_arg
        ivory_srgb = rgb8_to_pipe_srgb(colors["ivory"])
        ivory_hex = "#{:02x}{:02x}{:02x}".format(*colors["ivory"])
        obj_path = runner.work_dir / "cyl_uv.obj"
        mask_path = runner.work_dir / "mask.png"
        mask_bare_path = runner.work_dir / "mask_bare.pipe"
        mask_bare_text = f'body = load("cyl_uv.obj") | mat({dark_mat})\n{rig_c}'
        mask_bare_path.write_text(mask_bare_text, encoding="utf-8")
        mask_scene_path = runner.work_dir / "mask_swap_scene.pipe"
        mask_scene_text = f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask.png", {ink_col}={ivory_srgb}, uv=true)\n{rig_c}'
        mask_scene_path.write_text(mask_scene_text, encoding="utf-8")

        m_obj_h0 = sha256_file(obj_path)
        m_pipe_h0 = sha256_file(mask_scene_path)
        m_eval_bare, _ = runner.eval_json(mask_bare_path)
        bare_dark_c, bare_dark_g = render_pair("mask_bare_dark", mask_bare_text, save_tile=False)

        # All-transparent black mask WITH solid ink color option must preserve bare metal.
        m_tr_c, m_tr_g = render_pair(
            "mask_all_trans_with_color",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask_all_trans_black.png", {ink_col}={ivory_srgb}, uv=true)\n{rig_c}',
            check_auto=True,
        )
        m_tr_vs_bare = metrics(bare_dark_c, m_tr_c)
        check(m_tr_vs_bare["mae"] < 0.5 and m_tr_vs_bare["max_abs"] <= 2, f"all-transparent mask with {ink_col} altered bare metal: {m_tr_vs_bare}")
        if use_metal:
            mg_tr_vs_bare = metrics(bare_dark_g, m_tr_g)
            check(mg_tr_vs_bare["mae"] < 1.0 and mg_tr_vs_bare["max_abs"] <= 4, f"Metal all-transparent mask with {ink_col} altered bare metal: {mg_tr_vs_bare}")

        # Fixed scene + fixed ink_color=ivory, replace ONLY mask.png: A -> B -> A.
        shutil.copyfile(runner.work_dir / "mask_a_black.png", mask_path)
        m_eval_a1, _ = runner.eval_json(mask_scene_path)
        _, ma1_c = runner.render_scene("mask_A1_ivory", None, backend="cpu", script_name="mask_swap_scene.pipe")
        ma1_g = None
        if use_metal:
            ga1_info, ma1_g = runner.render_scene("mask_A1_ivory", None, backend="gpu", script_name="mask_swap_scene.pipe")
            aa1_info, ma1_a = runner.render_scene("mask_A1_ivory", None, backend="auto", script_name="mask_swap_scene.pipe")
            pm = metrics(ma1_c, ma1_g)
            am = metrics(ma1_g, ma1_a)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"mask_A1_ivory parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"mask_A1_ivory auto vs --gpu mismatch: {am}")
            report["parity"]["mask_A1_ivory"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": ga1_info["device"], "auto_backend": aa1_info["actual_backend"]}
        montage_tiles.append(("mask_A1", ma1_g if ma1_g is not None else ma1_c))

        shutil.copyfile(runner.work_dir / "mask_b_black.png", mask_path)
        m_eval_b, _ = runner.eval_json(mask_scene_path)
        _, mb_c = runner.render_scene("mask_B_ivory", None, backend="cpu", script_name="mask_swap_scene.pipe")
        mb_g = None
        if use_metal:
            gb_info, mb_g = runner.render_scene("mask_B_ivory", None, backend="gpu", script_name="mask_swap_scene.pipe")
            ab_info, mb_a = runner.render_scene("mask_B_ivory", None, backend="auto", script_name="mask_swap_scene.pipe")
            pm = metrics(mb_c, mb_g)
            am = metrics(mb_g, mb_a)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"mask_B_ivory parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"mask_B_ivory auto vs --gpu mismatch: {am}")
            report["parity"]["mask_B_ivory"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": gb_info["device"], "auto_backend": ab_info["actual_backend"]}
        montage_tiles.append(("mask_B", mb_g if mb_g is not None else mb_c))

        shutil.copyfile(runner.work_dir / "mask_a_black.png", mask_path)
        m_eval_a2, _ = runner.eval_json(mask_scene_path)
        _, ma2_c = runner.render_scene("mask_A2_ivory", None, backend="cpu", script_name="mask_swap_scene.pipe")
        ma2_g = None
        if use_metal:
            ga2_info, ma2_g = runner.render_scene("mask_A2_ivory", None, backend="gpu", script_name="mask_swap_scene.pipe")
            aa2_info, ma2_a = runner.render_scene("mask_A2_ivory", None, backend="auto", script_name="mask_swap_scene.pipe")
            pm = metrics(ma2_c, ma2_g)
            am = metrics(ma2_g, ma2_a)
            check(pm["mae"] < 2.0 and pm["psnr"] > 33.0, f"mask_A2_ivory parity failed: {pm}")
            check(am["mae"] < 0.5 and am["max_abs"] <= 2, f"mask_A2_ivory auto vs --gpu mismatch: {am}")
            report["parity"]["mask_A2_ivory"] = {"mae": round(pm["mae"], 5), "psnr": round(pm["psnr"], 3) if math.isfinite(pm["psnr"]) else "inf", "max_abs": pm["max_abs"], "device": ga2_info["device"], "auto_backend": aa2_info["actual_backend"]}
        montage_tiles.append(("mask_A2", ma2_g if ma2_g is not None else ma2_c))

        check(m_obj_h0 == sha256_file(obj_path), "OBJ SHA-256 changed during black-mask A->B->A swap")
        check(m_pipe_h0 == sha256_file(mask_scene_path), "mask scene SHA-256 changed during A->B->A swap")
        check(m_eval_bare["parts"] == m_eval_a1["parts"] == m_eval_b["parts"] == m_eval_a2["parts"],
              "evaluated mesh parts changed during black-mask A->B->A swap")
        mab = metrics(ma1_c, mb_c)
        maa = metrics(ma1_c, ma2_c)
        check(mab["mae"] > 3.0, f"black-mask A->B swap did not change render: {mab}")
        check(maa["mae"] == 0.0 and maa["max_abs"] == 0, f"CPU black-mask A1 vs A2 drifted: {maa}")
        if use_metal:
            check(metrics(ma1_g, mb_g)["mae"] > 3.0, "Metal black-mask A->B swap did not change render")
            mgaa = metrics(ma1_g, ma2_g)
            check(mgaa["mae"] < 0.5 and mgaa["max_abs"] <= 2, f"Metal black-mask A1 vs A2 drifted: {mgaa}")

        # Compare against straight-RGBA controls carrying the exact same bright color.
        ctrl_a_c, ctrl_a_g = render_pair(
            "mask_A_rgba_ctrl",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask_a_rgba_ctrl.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        ctrl_b_c, ctrl_b_g = render_pair(
            "mask_B_rgba_ctrl",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask_b_rgba_ctrl.png", uv=true)\n{rig_c}',
        )
        ma_vs_rgba = metrics(ma1_c, ctrl_a_c)
        mb_vs_rgba = metrics(mb_c, ctrl_b_c)
        check(ma_vs_rgba["mae"] < 0.5 and ma_vs_rgba["max_abs"] <= 2, f"CPU mask A + {ink_col} != RGBA ctrl: {ma_vs_rgba}")
        check(mb_vs_rgba["mae"] < 0.5 and mb_vs_rgba["max_abs"] <= 2, f"CPU mask B + {ink_col} != RGBA ctrl: {mb_vs_rgba}")
        if use_metal:
            gma_vs_rgba = metrics(ma1_g, ctrl_a_g)
            gmb_vs_rgba = metrics(mb_g, ctrl_b_g)
            check(gma_vs_rgba["mae"] < 2.0 and gma_vs_rgba["psnr"] > 33.0, f"Metal mask A + {ink_col} != RGBA ctrl: {gma_vs_rgba}")
            check(gmb_vs_rgba["mae"] < 2.0 and gmb_vs_rgba["psnr"] > 33.0, f"Metal mask B + {ink_col} != RGBA ctrl: {gmb_vs_rgba}")

        # Without ink_color, the exact same black-RGB alpha mask MUST render as black ink!
        no_col_silver_c, no_col_silver_g = render_pair(
            "mask_A_no_color_on_silver",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="mask_a_black.png", uv=true)\n{rig_c}',
            save_tile=True,
        )
        if "bare_silver_cpu" not in locals():
            bare_silver_cpu, _ = render_pair("bare_silver_for_mask", f'body = load("cyl_uv.obj") | mat({silver_mat})\n{rig_c}')
        no_col_dark_c, _ = render_pair(
            "mask_A_no_color_on_dark",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask_a_black.png", uv=true)\n{rig_c}',
        )
        s_bare_l = luma(roi_mean(bare_silver_cpu, 0.46, 0.36, 0.54, 0.64))
        s_mask_l = luma(roi_mean(no_col_silver_c, 0.46, 0.36, 0.54, 0.64))
        d_mask_ivory_l = luma(roi_mean(ma1_c, 0.46, 0.36, 0.54, 0.64))
        d_mask_nocol_l = luma(roi_mean(no_col_dark_c, 0.46, 0.36, 0.54, 0.64))
        check(s_mask_l < s_bare_l - 25.0, f"black mask without {ink_col} did not darken silver: mask={s_mask_l:.1f}, bare={s_bare_l:.1f}")
        check(d_mask_ivory_l > d_mask_nocol_l + 30.0, f"black mask with {ink_col} not clearly brighter than without: ivory={d_mask_ivory_l:.1f}, nocol={d_mask_nocol_l:.1f}")

        # Partial-alpha boundary on flat UV plate with and without ink_color (CPU + Metal).
        rig_pm = plate_rig(w, h, spp)
        mp_bare_dark_c, _ = render_pair("mask_plate_bare_dark", f'p = load("plate_uv.obj") | mat({dark_mat})\n{rig_pm}')
        mp_ivory_c, mp_ivory_g = render_pair(
            "mask_edge50_ivory",
            f'p = load("plate_uv.obj") | mat({dark_mat}, {ink}="mask_edge50_black.png", {ink_col}={ivory_srgb}, uv=true)\n{rig_pm}',
            save_tile=True,
            check_auto=True,
        )
        mp_rgba_c, mp_rgba_g = render_pair(
            "mask_edge50_rgba_ctrl",
            f'p = load("plate_uv.obj") | mat({dark_mat}, {ink}="mask_edge50_rgba_ctrl.png", uv=true)\n{rig_pm}',
        )
        mp_m = metrics(mp_ivory_c, mp_rgba_c)
        check(mp_m["mae"] < 0.5 and mp_m["max_abs"] <= 2, f"CPU mask edge50 + {ink_col} != RGBA ctrl: {mp_m}")
        if use_metal:
            gmp_m = metrics(mp_ivory_g, mp_rgba_g)
            check(gmp_m["mae"] < 2.0 and gmp_m["psnr"] > 33.0, f"Metal mask edge50 + {ink_col} != RGBA ctrl: {gmp_m}")
        l_op = luma(roi_mean(mp_ivory_c, 0.24, 0.35, 0.36, 0.65))
        l_50 = luma(roi_mean(mp_ivory_c, 0.44, 0.35, 0.56, 0.65))
        l_00 = luma(roi_mean(mp_ivory_c, 0.66, 0.35, 0.78, 0.65))
        check(roi_metrics(mp_ivory_c, mp_bare_dark_c, 0.66, 0.35, 0.78, 0.65)["mae"] < 1.0, "mask edge50 alpha=0 altered dark plate")
        check(l_00 + 3.0 < l_50 < l_op - 3.0, f"mask edge50 ivory not blended in order: opaque={l_op:.1f}, mid={l_50:.1f}, bare={l_00:.1f}")

        # Without ink_color on silver plate: verify alpha=0 exact preservation & exact analytic 50% blend.
        mp_bare_sil_c, _ = render_pair("mask_plate_bare_silver", f'p = load("plate_uv.obj") | mat({silver_mat})\n{rig_pm}')
        mp_blk_c, mp_blk_g = render_pair(
            "mask_edge50_black_nocol",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="mask_edge50_black.png", uv=true)\n{rig_pm}',
            check_auto=True,
        )
        bl_op = luma(roi_mean(mp_blk_c, 0.24, 0.35, 0.36, 0.65))
        bl_50 = luma(roi_mean(mp_blk_c, 0.44, 0.35, 0.56, 0.65))
        bl_00 = luma(roi_mean(mp_blk_c, 0.66, 0.35, 0.78, 0.65))
        check(roi_metrics(mp_blk_c, mp_bare_sil_c, 0.66, 0.35, 0.78, 0.65)["mae"] < 0.5, "black mask edge50 alpha=0 altered silver plate")
        a_mid = 128.0 / 255.0
        blk_mix_srgb = fmt_pipe_rgb(blend_srgb_in_linear((0.86, 0.88, 0.92), (0.0, 0.0, 0.0), a_mid))
        blk_mix_r = (1.0 - a_mid) * 0.14 + a_mid * args.satin_rough
        blk_mix_ior = (1.0 - a_mid) * 1.45 + a_mid * 1.5
        blk_mid_ref_c, blk_mid_ref_g = render_pair(
            "mask_edge50_black_analytic_mid",
            f'p = load("plate_uv.obj") | mat(color={blk_mix_srgb}, metallic={1.0 - a_mid:.6f}, roughness={blk_mix_r:.6f}, ior={blk_mix_ior:.6f})\n{rig_pm}',
        )
        blk_mid_m = roi_metrics(mp_blk_c, blk_mid_ref_c, 0.44, 0.35, 0.56, 0.65)
        check(blk_mid_m["mae"] < 0.5 and blk_mid_m["max_abs"] <= 2, f"black mask edge50 mid failed exact analytic blend (CPU): {blk_mid_m}")
        if use_metal:
            gblk_mid_m = roi_metrics(mp_blk_g, blk_mid_ref_g, 0.44, 0.35, 0.56, 0.65)
            check(gblk_mid_m["mae"] < 1.0 and gblk_mid_m["max_abs"] <= 3, f"black mask edge50 mid failed exact analytic blend (Metal): {gblk_mid_m}")
        check(abs(bl_50 - bl_op) > 5.0 and abs(bl_50 - bl_00) > 5.0, f"black mask edge50 collapsed onto endpoint: op={bl_op:.1f}, mid={bl_50:.1f}, bare={bl_00:.1f}")
        # Also verify pure diffuse-world monotonic ordering (no off-axis area-light GGX spike).
        rig_diff = (
            'world(color=(0.75,0.75,0.75),strength=1.0)\n'
            + 'camera((0,-2.15,0),(0,0,0),fov=40)\n'
            + f'render(size=({w},{h}),spp={spp},bounces=3,seed=29,threads=1,denoise=false,exposure=0,bloom=0,transparent=false,ground=false)\n'
        )
        diff_blk_c, _ = render_pair(
            "mask_edge50_black_diffuse",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="mask_edge50_black.png", uv=true)\n{rig_diff}',
        )
        db_op = luma(roi_mean(diff_blk_c, 0.24, 0.35, 0.36, 0.65))
        db_50 = luma(roi_mean(diff_blk_c, 0.44, 0.35, 0.56, 0.65))
        db_00 = luma(roi_mean(diff_blk_c, 0.66, 0.35, 0.78, 0.65))
        check(db_op + 10.0 < db_50 < db_00 - 10.0, f"diffuse black mask edge50 not monotonic: op={db_op:.1f}, mid={db_50:.1f}, bare={db_00:.1f}")

        # Contract §2: hex ink_color, explicit black "#000000", chaining, and shared ink_tex path with distinct ink_color.
        hex_c, hex_g = render_pair(
            "mask_hex_ivory",
            f'body = load("cyl_uv.obj") | mat({dark_mat}, {ink}="mask_a_black.png", {ink_col}="{ivory_hex}", uv=true)\n{rig_c}',
        )
        hex_m = metrics(ma1_c, hex_c)
        check(hex_m["mae"] < 0.5 and hex_m["max_abs"] <= 2, f"hex {ink_col} differed from tuple: {hex_m}")
        if use_metal:
            check(metrics(ma1_g, hex_g)["mae"] < 0.5, f"Metal hex {ink_col} differed from tuple")

        blk_exp_c, _ = render_pair(
            "mask_explicit_black_hex",
            f'body = load("cyl_uv.obj") | mat({silver_mat}, {ink}="mask_a_black.png", {ink_col}="#000000", uv=true)\n{rig_c}',
        )
        blk_exp_m = metrics(no_col_silver_c, blk_exp_c)
        check(blk_exp_m["mae"] < 0.5 and blk_exp_m["max_abs"] <= 2, f"explicit #000000 differed from omitted ink_color on black mask: {blk_exp_m}")

        chain_c, _ = render_pair(
            "mask_chained_ink_color",
            f'body = load("cyl_uv.obj") | mat({dark_mat}) | mat({ink}="mask_a_black.png", uv=true) | mat({ink_col}="{ivory_hex}")\n{rig_c}',
        )
        chain_m = metrics(ma1_c, chain_c)
        check(chain_m["mae"] < 0.5 and chain_m["max_abs"] <= 2, f"chained {ink_col} differed from combined call: {chain_m}")

        # Two parts sharing the exact same ink_tex path (one omitted/black, one solid ivory).
        shared_pipe = (
            f'left = load("plate_uv.obj") | move(-0.9,0,0) | mat({silver_mat}, {ink}="mask_a_black.png", uv=true)\n'
            f'right = load("plate_uv.obj") | move(0.9,0,0) | mat({silver_mat}, {ink}="mask_a_black.png", {ink_col}="{ivory_hex}", uv=true)\n'
            + plate_rig(w, h, spp, cam="(0,-3.6,0)", look="(0,0,0)", fov=42)
        )
        shared_c, _ = render_pair("mask_shared_path_two_parts", shared_pipe)
        # Sample the actual glyph centers of the two plates (left=-0.9, right=+0.9 at cam y=-3.6, fov=42).
        left_part_l = luma(roi_mean(shared_c, 0.13, 0.45, 0.20, 0.55))
        right_part_l = luma(roi_mean(shared_c, 0.80, 0.45, 0.87, 0.55))
        check(right_part_l > left_part_l + 40.0, f"shared ink_tex path did not keep distinct ink_color per part: left={left_part_l:.1f}, right={right_part_l:.1f}")

        # Contract §3: opaque ink masks substrate emission & preserves clearcoat on top.
        em_bare_c, _ = render_pair("emissive_bare", f'p = load("plate_uv.obj") | mat(color=(0,0,0), emissive=(1,0.5,0), emission=3.0, roughness=0.5)\n{rig_pm}')
        em_ink_c, _ = render_pair("emissive_under_ink", f'p = load("plate_uv.obj") | mat(color=(0,0,0), emissive=(1,0.5,0), emission=3.0, roughness=0.5, {ink}="opaque_black.png", uv=true)\n{rig_pm}')
        em_bare_l = luma(roi_mean(em_bare_c, 0.35, 0.35, 0.65, 0.65))
        em_ink_l = luma(roi_mean(em_ink_c, 0.35, 0.35, 0.65, 0.65))
        check(em_ink_l < em_bare_l - 80.0, f"opaque ink failed to mask substrate emission: ink={em_ink_l:.1f}, bare={em_bare_l:.1f}")

        cc0_c, _ = render_pair("clearcoat0_over_ink", f'body = load("cyl_uv.obj") | mat({silver_mat}, clearcoat=0, {ink}="opaque_black.png", uv=true)\n{rig_c}')
        cc1_c, _ = render_pair("clearcoat1_over_ink", f'body = load("cyl_uv.obj") | mat({silver_mat}, clearcoat=1, {ink}="opaque_black.png", uv=true)\n{rig_c}')
        cc_diff = metrics(cc0_c, cc1_c)
        check(cc_diff["mae"] > 0.5, f"clearcoat varnish over ink had no visible effect: {cc_diff}")

        report["groups"]["black_mask_solid_ink_color"] = {
            "status": "PASS",
            "ink_color_arg": ink_col,
            "obj_sha256": m_obj_h0,
            "pipe_sha256": m_pipe_h0,
            "mask_A_vs_rgba_ctrl_cpu": ma_vs_rgba,
            "mask_B_vs_rgba_ctrl_cpu": mb_vs_rgba,
            "hex_vs_tuple_cpu": hex_m,
            "explicit_black_vs_omitted_cpu": blk_exp_m,
            "chained_vs_combined_cpu": chain_m,
            "shared_two_parts_luma": [round(left_part_l, 2), round(right_part_l, 2)],
            "emissive_mask_luma": [round(em_bare_l, 2), round(em_ink_l, 2)],
            "clearcoat_over_ink_mae": round(cc_diff["mae"], 4),
            "A_vs_B_mae_cpu": round(mab["mae"], 4),
            "A1_vs_A2_cpu": maa,
            "silver_bare_vs_nocol_luma": [round(s_bare_l, 2), round(s_mask_l, 2)],
            "dark_nocol_vs_ivory_luma": [round(d_mask_nocol_l, 2), round(d_mask_ivory_l, 2)],
            "edge50_ivory_luma_order": [round(l_op, 2), round(l_50, 2), round(l_00, 2)],
            "edge50_black_luma_order": [round(bl_op, 2), round(bl_50, 2), round(bl_00, 2)],
            "edge50_black_vs_analytic_cpu": blk_mid_m,
            "edge50_black_diffuse_monotonic": [round(db_op, 2), round(db_50, 2), round(db_00, 2)],
        }

    # --- 10b. Brush + packed 10-bit ink_color bit-field regression (CONTRACT §7) ---
    if want("brush_pack"):
        ink_col = args.ink_color_arg
        rig_b = (
            'world(color=(0.55,0.57,0.60),strength=0.75)\n'
            + 'light("area",at=(-1.4,-1.8,1.8),look=(0,0,0.7),size=(2.0,0.6),power=70)\n'
            + 'light("area",at=(1.5,-1.5,1.1),look=(0,0,0.7),size=(1.6,0.5),power=45)\n'
            + 'camera((0,-1.85,1.95),(0,0,0.7),fov=42)\n'
            + f'render(size=(64,64),spp={max(spp, 16)},bounces=3,seed=31,threads=1,denoise=false,exposure=0,bloom=0,transparent=false,ground=false)\n'
        )
        brush_mesh = 'load("cyl_uv.obj")'
        brush_modes = (
            ("default", ""),
            ("spun", ', brush="spun"'),
            ("sunburst", ', brush="sunburst"'),
        )
        test_colors = (
            ("black", "#000000"),
            ("white", "#ffffff"),
            ("ivory", "#eee8da"),
            ("red", "#ff0000"),
            ("green", "#00ff00"),
            ("blue", "#0000ff"),
        )
        bare_by_brush = {}
        trans_by_brush = {}
        brush_report = {"transparent_vs_bare": {}, "brush_distinct": {}, "opaque_colors": {}}
        satin_r = args.satin_rough
        for bname, bopt in brush_modes:
            bmat = f'color=(0.82,0.84,0.88), metallic=1, roughness=0.22, aniso=0.92{bopt}'
            bc, bg = render_pair(f"brush_{bname}_bare", f'p = {brush_mesh} | mat({bmat})\n{rig_b}')
            tc, tg = render_pair(
                f"brush_{bname}_trans_bright",
                f'p = {brush_mesh} | mat({bmat}, {ink}="mask_all_trans_black.png", {ink_col}="#f5f0e6", uv=true)\n{rig_b}',
                check_auto=True,
            )
            mc = metrics(bc, tc)
            check(mc["mae"] < 0.5 and mc["max_abs"] <= 2, f"brush={bname} all-trans + {ink_col} altered bare brushed metal (CPU): {mc}")
            entry = {"cpu": {"mae": round(mc["mae"], 5), "max_abs": mc["max_abs"]}}
            if use_metal:
                mg = metrics(bg, tg)
                check(mg["mae"] < 1.0 and mg["max_abs"] <= 4, f"brush={bname} all-trans + {ink_col} altered bare brushed metal (Metal): {mg}")
                entry["metal"] = {"mae": round(mg["mae"], 5), "max_abs": mg["max_abs"]}
            brush_report["transparent_vs_bare"][bname] = entry
            bare_by_brush[bname] = (bc, bg)
            trans_by_brush[bname] = (tc, tg)

        # Ensure brush modes stay distinct even when ink_tex + ink_color pack into images.w.
        for b1, b2 in (("default", "spun"), ("default", "sunburst"), ("spun", "sunburst")):
            d_cpu = metrics(trans_by_brush[b1][0], trans_by_brush[b2][0])
            check(d_cpu["mae"] > 0.25 and d_cpu["max_abs"] > 10, f"brush modes collapsed under {ink_col}: {b1} vs {b2} CPU={d_cpu}")
            d_entry = {"cpu_mae": round(d_cpu["mae"], 4), "cpu_max": d_cpu["max_abs"]}
            if use_metal:
                d_gpu = metrics(trans_by_brush[b1][1], trans_by_brush[b2][1])
                check(d_gpu["mae"] > 0.25 and d_gpu["max_abs"] > 10, f"brush modes collapsed under {ink_col}: {b1} vs {b2} Metal={d_gpu}")
                d_entry["metal_mae"] = round(d_gpu["mae"], 4)
                d_entry["metal_max"] = d_gpu["max_abs"]
            brush_report["brush_distinct"][f"{b1}_vs_{b2}"] = d_entry

        # Opaque mask across all 3 brush modes x 6 colors (black, white, ivory, R, G, B).
        # Compare against isotropic dielectric satin reference (tests asp=1 and 10-bit R/G/B packing).
        refs = {}
        for cname, chex in test_colors:
            rc, rg = render_pair(
                f"brush_ref_{cname}",
                f'p = {brush_mesh} | mat(color="{chex}", metallic=0, roughness={satin_r})\n{rig_b}',
            )
            refs[cname] = (rc, rg)
        for bname, bopt in brush_modes:
            bmat = f'color=(0.82,0.84,0.88), metallic=1, roughness=0.22, aniso=0.85{bopt}'
            brush_report["opaque_colors"][bname] = {}
            for cname, chex in test_colors:
                oc, og = render_pair(
                    f"brush_{bname}_opaque_{cname}",
                    f'p = {brush_mesh} | mat({bmat}, {ink}="opaque_mask_black.png", {ink_col}="{chex}", uv=true)\n{rig_b}',
                )
                mc = metrics(oc, refs[cname][0])
                check(mc["mae"] < 0.8 and mc["max_abs"] <= 3, f"brush={bname} opaque {cname} ({chex}) != dielectric satin ref (CPU): {mc}")
                c_entry = {"cpu_mae": round(mc["mae"], 5), "cpu_max": mc["max_abs"]}
                if use_metal:
                    mg = metrics(og, refs[cname][1])
                    check(mg["mae"] < 2.0 and mg["psnr"] > 33.0, f"brush={bname} opaque {cname} ({chex}) != dielectric satin ref (Metal): {mg}")
                    c_entry["metal_mae"] = round(mg["mae"], 5)
                    c_entry["metal_max"] = mg["max_abs"]
                brush_report["opaque_colors"][bname][cname] = c_entry

        report["groups"]["brush_ink_packing"] = {"status": "PASS", **brush_report}

    # --- 10c. Multi-slot image-index separation (clearcoat_tex + normal_tex + ink_tex + ink_color) ---
    if want("multi_slot"):
        ink_col = args.ink_color_arg
        rig_ms = plate_rig(64, 64, max(spp, 16))
        ms_full_mat = (
            f'texture="ms_albedo.png", rough_tex="ms_rough.hdr", '
            f'clearcoat_tex="ms_coat.hdr", normal_tex="ms_normal.png", bump=1.0, '
            f'{ink}="ms_ink_mask.png", {ink_col}="#28a0d2", metallic=1, uv=true'
        )
        ms_full_c, ms_full_g = render_pair("ms_all_slots", f'p = load("plate_uv.obj") | mat({ms_full_mat})\n{rig_ms}', save_tile=True, check_auto=True)
        ms_no_coat_c, _ = render_pair(
            "ms_no_coat",
            f'p = load("plate_uv.obj") | mat(texture="ms_albedo.png", rough_tex="ms_rough.hdr", clearcoat=0, normal_tex="ms_normal.png", bump=1.0, {ink}="ms_ink_mask.png", {ink_col}="#28a0d2", metallic=1, uv=true)\n{rig_ms}',
        )
        ms_no_norm_c, _ = render_pair(
            "ms_no_normal",
            f'p = load("plate_uv.obj") | mat(texture="ms_albedo.png", rough_tex="ms_rough.hdr", clearcoat_tex="ms_coat.hdr", {ink}="ms_ink_mask.png", {ink_col}="#28a0d2", metallic=1, uv=true)\n{rig_ms}',
        )
        ms_no_ink_c, _ = render_pair(
            "ms_no_ink",
            f'p = load("plate_uv.obj") | mat(texture="ms_albedo.png", rough_tex="ms_rough.hdr", clearcoat_tex="ms_coat.hdr", normal_tex="ms_normal.png", bump=1.0, metallic=1, uv=true)\n{rig_ms}',
        )
        ms_no_col_c, _ = render_pair(
            "ms_no_ink_color",
            f'p = load("plate_uv.obj") | mat(texture="ms_albedo.png", rough_tex="ms_rough.hdr", clearcoat_tex="ms_coat.hdr", normal_tex="ms_normal.png", bump=1.0, {ink}="ms_ink_mask.png", metallic=1, uv=true)\n{rig_ms}',
        )
        d_coat = metrics(ms_full_c, ms_no_coat_c)
        d_norm = metrics(ms_full_c, ms_no_norm_c)
        d_ink = metrics(ms_full_c, ms_no_ink_c)
        d_col = metrics(ms_full_c, ms_no_col_c)
        check(d_coat["mae"] > 0.25 and d_coat["max_abs"] > 5, f"multi-slot clearcoat_tex lost or corrupted: {d_coat}")
        check(d_norm["mae"] > 1.0, f"multi-slot normal_tex lost or corrupted: {d_norm}")
        check(d_ink["mae"] > 3.0, f"multi-slot ink_tex lost or corrupted: {d_ink}")
        check(d_col["mae"] > 3.0, f"multi-slot ink_color flag lost or corrupted: {d_col}")
        report["groups"]["multi_slot_packing"] = {
            "status": "PASS",
            "drop_coat_cpu": {"mae": round(d_coat["mae"], 4), "max_abs": d_coat["max_abs"]},
            "drop_normal_cpu": {"mae": round(d_norm["mae"], 4), "max_abs": d_norm["max_abs"]},
            "drop_ink_cpu": {"mae": round(d_ink["mae"], 4), "max_abs": d_ink["max_abs"]},
            "drop_ink_color_cpu": {"mae": round(d_col["mae"], 4), "max_abs": d_col["max_abs"]},
        }

    # --- 10d. Rotated object-space substrates preserve rotation frame under ink_tex ---
    if want("rotated_substrate"):
        ink_col = args.ink_color_arg
        satin_r = args.satin_rough
        rig_rp = (
            'world(color=(0.75,0.78,0.82),strength=0.9)\n'
            'light("area",at=(-1.4,-2.4,1.6),look=(0,0,0),size=(2.0,1.2),power=45)\n'
            'light("area",at=(1.6,-2.0,1.0),look=(0,0,0),size=(1.4,1.0),power=25)\n'
            'camera((0,-2.6,0.0),(0,0,0),fov=42)\n'
            f'render(size=(64,64),spp={max(spp, 16)},bounces=3,seed=19,threads=1,denoise=false,exposure=0,bloom=0,transparent=false,ground=false)\n'
        )
        rig_rb = (
            'world(color=(0.55,0.57,0.60),strength=0.75)\n'
            'light("area",at=(-1.4,-1.8,1.8),look=(0,0,0.7),size=(2.0,0.6),power=70)\n'
            'light("area",at=(1.5,-1.5,1.1),look=(0,0,0.7),size=(1.6,0.5),power=45)\n'
            'camera((0,-1.85,1.95),(0,0,0.7),fov=42)\n'
            f'render(size=(64,64),spp={max(spp, 16)},bounces=3,seed=31,threads=1,denoise=false,exposure=0,bloom=0,transparent=false,ground=false)\n'
        )
        rot_cases = [
            ("stripes_rot", 'load("plate_uv.obj") | rot(30,30,25)', 'color=(0.9,0.2,0.1),color2=(0.95,0.95,0.95),shader="stripes",scale=12,roughness=0.6', rig_rp),
            ("checker_rot", 'load("plate_uv.obj") | rot(30,30,25)', 'color=(0.1,0.2,0.8),color2=(0.95,0.92,0.85),shader="checker",scale=8,roughness=0.6', rig_rp),
            ("sunburst_rot", 'load("cyl_uv.obj") | rot(30,30,25)', 'color=(0.82,0.84,0.88),metallic=1,roughness=0.22,aniso=0.92,brush="sunburst"', rig_rb),
            ("spun_rot", 'load("cyl_uv.obj") | rot(30,30,25)', 'color=(0.82,0.84,0.88),metallic=1,roughness=0.22,aniso=0.92,brush="spun"', rig_rb),
            ("gradient_rot", 'load("plate_uv.obj") | rot(30,30,25)', 'color=(0.1,0.2,0.8),color2=(0.9,0.6,0.1),shader="gradient",roughness=0.6', rig_rp),
            ("brick_rot_tilted", 'load("plate_uv.obj") | rot(30,30,25)', 'color=(0.7,0.25,0.2),color2=(0.85,0.82,0.78),shader="brick",scale=8,roughness=0.7', rig_rp),
            ("brick_rot_z", 'load("plate_uv.obj") | rot(0,0,25)', 'color=(0.7,0.25,0.2),color2=(0.85,0.82,0.78),shader="brick",scale=8,roughness=0.7', rig_rp),
            ("albedo_tex_rot", 'load("plate_uv.obj") | rot(30,30,25)', 'texture="exist_albedo.png",roughness=0.6', rig_rp),
            ("normal_tex_rot", 'load("plate_uv.obj") | rot(30,30,25)', 'color=(0.9,0.2,0.1),color2=(0.95,0.95,0.95),shader="stripes",scale=12,normal_tex="exist_normal.png",bump=1.0,roughness=0.6', rig_rp),
        ]
        rot_report = {"transparent_vs_bare": {}, "opaque_vs_ref": {}, "partial_vs_bare": {}}
        bare_rot = {}
        for rname, mesh_expr, mat_expr, rig_r in rot_cases:
            bc, bg = render_pair(f"rot_{rname}_bare", f'p = {mesh_expr} | mat({mat_expr})\n{rig_r}')
            tc, tg = render_pair(
                f"rot_{rname}_trans",
                f'p = {mesh_expr} | mat({mat_expr}, {ink}="all_trans_hidden.png", uv=true)\n{rig_r}',
                check_auto=True,
            )
            mc = metrics(bc, tc)
            check(mc["mae"] < 0.5 and mc["max_abs"] <= 2, f"rotated {rname} all-trans ink altered bare substrate (CPU): {mc}")
            entry = {"cpu": {"mae": round(mc["mae"], 5), "max_abs": mc["max_abs"]}}
            if use_metal:
                mg = metrics(bg, tg)
                check(mg["mae"] < 1.0 and mg["max_abs"] <= 4, f"rotated {rname} all-trans ink altered bare substrate (Metal): {mg}")
                entry["metal"] = {"mae": round(mg["mae"], 5), "max_abs": mg["max_abs"]}
            rot_report["transparent_vs_bare"][rname] = entry
            bare_rot[rname] = (bc, bg)

        # Transparent ink_tex + ink_color on rotated stripes & sunburst must also match bare.
        for rname, mesh_expr, mat_expr, rig_r in rot_cases:
            if rname not in ("stripes_rot", "sunburst_rot"):
                continue
            bc, bg = bare_rot[rname]
            tcc, tcg = render_pair(
                f"rot_{rname}_trans_col",
                f'p = {mesh_expr} | mat({mat_expr}, {ink}="mask_all_trans_black.png", {ink_col}="#f5f0e6", uv=true)\n{rig_r}',
            )
            mc = metrics(bc, tcc)
            check(mc["mae"] < 0.5 and mc["max_abs"] <= 2, f"rotated {rname} all-trans + {ink_col} altered bare substrate (CPU): {mc}")
            if use_metal:
                mg = metrics(bg, tcg)
                check(mg["mae"] < 1.0 and mg["max_abs"] <= 4, f"rotated {rname} all-trans + {ink_col} altered bare substrate (Metal): {mg}")

            # Fix bevel radius on both sides because auto-bevel uses the part's AABB, which differs
            # between a substrate that turns() and a plain sk=0 dielectric reference that does not.
            oc, og = render_pair(
                f"rot_{rname}_opaque",
                f'p = {mesh_expr} | mat({mat_expr}, round=0.005, {ink}="opaque_teal.png", uv=true)\n{rig_r}',
            )
            rc, rg = render_pair(
                f"rot_{rname}_satin_ref",
                f'p = {mesh_expr} | mat(color="#2891aa", metallic=0, roughness={satin_r}, ior=1.5, round=0.005)\n{rig_r}',
            )
            omc = metrics(oc, rc)
            check(omc["mae"] < 0.8 and omc["max_abs"] <= 3, f"rotated {rname} opaque ink != dielectric satin ref (CPU): {omc}")
            o_entry = {"cpu_mae": round(omc["mae"], 5), "cpu_max": omc["max_abs"]}
            if use_metal:
                omg = metrics(og, rg)
                check(omg["mae"] < 2.0 and omg["psnr"] > 33.0, f"rotated {rname} opaque ink != dielectric satin ref (Metal): {omg}")
                o_entry["metal_mae"] = round(omg["mae"], 5)
                o_entry["metal_max"] = omg["max_abs"]
            rot_report["opaque_vs_ref"][rname] = o_entry

            pc, pg = render_pair(
                f"rot_{rname}_partial",
                f'p = {mesh_expr} | mat({mat_expr}, {ink}="partial_hidden_mag.png", uv=true)\n{rig_r}',
            )
            pmc = metrics(bc, pc)
            check(pmc["mae"] > 1.0, f"rotated {rname} partial ink had no visible effect (CPU): {pmc}")
            p_entry = {"cpu_mae": round(pmc["mae"], 5), "cpu_max": pmc["max_abs"]}
            if use_metal:
                pmg = metrics(bg, pg)
                check(pmg["mae"] > 1.0, f"rotated {rname} partial ink had no visible effect (Metal): {pmg}")
                p_entry["metal_mae"] = round(pmg["mae"], 5)
                p_entry["metal_max"] = pmg["max_abs"]
            rot_report["partial_vs_bare"][rname] = p_entry

        # Confirm non-ink normal_tex keeps its existing world-space behaviour on rotated stripes.
        non_ink_diff = metrics(bare_rot["stripes_rot"][0], bare_rot["normal_tex_rot"][0])
        check(non_ink_diff["mae"] > 1.0, f"non-ink normal_tex unexpectedly altered existing turns() behavior: {non_ink_diff}")
        rot_report["non_ink_stripes_vs_normal_tex_cpu"] = {"mae": round(non_ink_diff["mae"], 4), "max_abs": non_ink_diff["max_abs"]}
        report["groups"]["rotated_substrate"] = {"status": "PASS", **rot_report}

    # --- 11. Existing materials preserved (no ink_tex) ---
    if want("existing"):
        rig_e = plate_rig(64, 64, max(spp, 12))
        existing_cases = {
            "exist_metal": f'p = cyl(0.45, 1.1) | mat(color=(0.9,0.7,0.3), metallic=1, roughness=0.2)\n{rig_c}',
            "exist_dielectric": f'p = cyl(0.45, 1.1) | mat("plastic", color=(0.2,0.5,0.8))\n{rig_c}',
            "exist_glass": f'p = sphere(0.45, at=(0,0,0.65)) | mat("glass")\n{rig_c}',
            "exist_uv_albedo": f'p = load("plate_uv.obj") | mat(texture="exist_albedo.png", uv=true)\n{rig_e}',
            "exist_rough_tex": f'p = load("plate_uv.obj") | mat({silver_mat}, rough_tex="exist_rough.hdr", uv=true)\n{rig_e}',
            "exist_coat_tex": f'p = load("plate_uv.obj") | mat("plastic", clearcoat_tex="exist_coat.hdr", uv=true)\n{rig_e}',
            "exist_normal_tex": f'p = load("plate_uv.obj") | mat({silver_mat}, normal_tex="exist_normal.png", uv=true)\n{rig_e}',
            "exist_alpha_cutout": f'p = load("plate_uv.obj") | mat("plastic", alpha=0.5)\n{rig_e}',
        }
        for name, pipe_text in existing_cases.items():
            render_pair(name, pipe_text)
        report["groups"]["existing_materials"] = {"status": "PASS", "count": len(existing_cases)}

    # --- 12. Error input handling (CONTRACT §4 & §6) ---
    if want("errors"):
        shutil.copyfile(runner.work_dir / "swap_a.png", runner.work_dir / "plate.png")
        ink_col = args.ink_color_arg
        err_cases = [
            ("err_missing_file", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="missing_plate.png", uv=true)\n{rig_c}'),
            ("err_empty_path", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="", uv=true)\n{rig_c}'),
            ("err_space_path", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="   ", uv=true)\n{rig_c}'),
            ("err_corrupt_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_corrupt.png", uv=true)\n{rig_c}'),
            ("err_interlaced_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_interlaced.png", uv=true)\n{rig_c}'),
            ("err_rgb_no_alpha", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_rgb_no_alpha.png", uv=true)\n{rig_c}'),
            ("err_gray_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_gray.png", uv=true)\n{rig_c}'),
            ("err_gray_alpha_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_gray_alpha.png", uv=true)\n{rig_c}'),
            ("err_trns_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_trns.png", uv=true)\n{rig_c}'),
            ("err_hdr_file", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_hdr.hdr", uv=true)\n{rig_c}'),
            ("err_not_png", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="bad_not_png.txt", uv=true)\n{rig_c}'),
            ("err_no_uv_mesh", f'p = box(1,1,1) | mat({silver_mat}, {ink}="plate.png", uv=true)\n{rig_c}'),
            ("err_ground_ink", f'p = load("cyl_uv.obj")\nground({ink}="plate.png", uv=true)\n{rig_c}'),
            ("err_uv_false", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", uv=false)\n{rig_c}'),
            ("err_tscale_no_uv", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", tscale=1)\n{rig_c}'),
            ("err_shared_non_ink_role", f'p = load("cyl_uv.obj") | mat({silver_mat}, texture="plate.png", {ink}="plate.png", uv=true)\n{rig_c}'),
            ("err_ink_color_no_tex", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink_col}="#ffffff")\n{rig_c}'),
            ("err_ink_color_bad_len", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", {ink_col}=(1,1,1,1), uv=true)\n{rig_c}'),
            ("err_ink_color_oob", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", {ink_col}=(1.5,0,0), uv=true)\n{rig_c}'),
            ("err_ink_color_bad_hex", f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", {ink_col}="#12345", uv=true)\n{rig_c}'),
            ("err_transmission", f'p = load("cyl_uv.obj") | mat(color=(0.9,0.9,0.9), transmission=0.5, {ink}="plate.png", uv=true)\n{rig_c}'),
        ]
        backends = ("cpu", "gpu") if use_metal else ("cpu",)
        for name, pipe_text in err_cases:
            for b in backends:
                info, _ = runner.render_scene(name, pipe_text, backend=b, expect_ok=False)
                check(info["rc"] != 0, f"{name} ({b}) unexpectedly succeeded with rc=0")
                report["errors"].append({"case": name, "backend": b, "rc": info["rc"], "stderr": info["stderr_tail"]})

        # Contract §6: GLB export warning for ink_tex.
        glb_proc, _ = runner.run_cmd(
            ["eval", "--full", "--out", "ink_warn.glb", "-"],
            stdin_text=f'p = load("cyl_uv.obj") | mat({silver_mat}, {ink}="plate.png", uv=true)\n',
        )
        check(glb_proc.returncode == 0, f"GLB export with {ink} failed: {glb_proc.stderr}")
        glb_warns = json.loads(glb_proc.stdout).get("warnings", [])
        check(any(ink in str(w) for w in glb_warns), f"GLB export missing {ink} warning: {glb_warns}")

        # Contract §4: 16-bit straight RGBA PNG MUST be accepted (CPU + Metal parity + no hidden bleed).
        p16_c, _ = render_pair(
            "plate_16bit_rgba",
            f'p = load("plate_uv.obj") | mat({silver_mat}, {ink}="plate_16bit_rgba.png", uv=true)\n{plate_rig(48, 48, max(spp, 12))}',
        )
        p16_bare_c, _ = render_pair("plate_16bit_bare", f'p = load("plate_uv.obj") | mat({silver_mat})\n{plate_rig(48, 48, max(spp, 12))}')
        check(roi_metrics(p16_c, p16_bare_c, 0.62, 0.35, 0.78, 0.65)["mae"] < 0.5 and roi_metrics(p16_c, p16_bare_c, 0.62, 0.35, 0.78, 0.65)["max_abs"] <= 2, "16-bit RGBA alpha=0 leaked onto bare plate")
        check(roi_metrics(p16_c, p16_bare_c, 0.22, 0.35, 0.38, 0.65)["mae"] > 10.0, "16-bit RGBA alpha=1 ink did not render")

        report["groups"]["error_inputs"] = {"status": "PASS", "checked": len(report["errors"]), "glb_warnings": glb_warns, "rgba16_ok": True}

    if args.sheet and montage_tiles:
        build_montage_png(args.sheet, montage_tiles, cols=4, pad=4)

    if use_metal:
        report["metal_status"] = "verified_metal"
    return report


def main():
    global _LOCK_PATH
    ap = argparse.ArgumentParser(description="Synthetic public regression suite for opaque UV ink overlay.")
    ap.add_argument("--bin", required=True, help="Path to bob / bob-metal binary")
    ap.add_argument("--mode", choices=("parity", "cpu", "baseline-audit"), default="parity")
    ap.add_argument("--size", default="96x96", help="Render size WxH (default 96x96)")
    ap.add_argument("--spp", type=int, default=24, help="Samples per pixel (default 24)")
    ap.add_argument("--ink-arg", default="ink_tex", help="Material keyword name (default ink_tex)")
    ap.add_argument("--ink-color-arg", default="ink_color", help="Explicit solid ink-color keyword (default ink_color)")
    ap.add_argument("--satin-rough", type=float, default=0.35, help="Contract satin ink roughness (default 0.35)")
    ap.add_argument("--save-dir", default=None, help="Directory to keep rendered outputs and results.json")
    ap.add_argument("--sheet", default=None, help="Optional path to write synthetic comparison montage PNG")
    ap.add_argument("--lock", default=os.environ.get("BOB_RENDER_LOCK", "/tmp/bob-render.lock"), help="Lock file path")
    ap.add_argument("--case", action="append", help="Optional subset of groups to run")
    args = ap.parse_args()

    _LOCK_PATH = args.lock or None
    w, h = [int(x) for x in args.size.lower().split("x", 1)]
    binary = Path(args.bin).resolve()
    if not binary.is_file():
        sys.exit(f"error: binary not found: {binary}")

    detected_gpu = ""
    if args.mode in ("parity", "baseline-audit"):
        with render_lock():
            dev_proc = subprocess.run([str(binary), "devices"], capture_output=True, text=True, timeout=30)
        detected_gpu = parse_metal_device(dev_proc.stdout + "\n" + dev_proc.stderr)
        if args.mode == "parity" and not detected_gpu:
            sys.exit("error: no Metal device reported by `bob devices` (cannot claim Metal success)")

    tmp_obj = None
    if args.save_dir:
        work_dir = Path(args.save_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_obj = tempfile.TemporaryDirectory(prefix="bob_ink_tex_")
        work_dir = Path(tmp_obj.name)

    try:
        colors = write_fixtures(work_dir)
        runner = Runner(binary, work_dir, (w, h), args.spp, args.ink_arg, detected_gpu, {})
        if args.mode == "baseline-audit":
            report = run_baseline_audit(runner, None, colors, args)
        else:
            report = run_candidate_suite(runner, None, colors, args, use_metal=(args.mode == "parity"))
        report["binary_sha256"] = sha256_file(binary)
        report["size"] = f"{w}x{h}"
        report["spp"] = args.spp
        if args.save_dir:
            (work_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        if tmp_obj is not None:
            tmp_obj.cleanup()


if __name__ == "__main__":
    main()
