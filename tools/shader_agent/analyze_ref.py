#!/usr/bin/env python3
"""Lightweight ShaderAgent/VLMaterial-style reference & render analyzer (MIT).

Zero external Python dependencies (stdlib + pure-Python PNG decoder + sips/magick/ffmpeg
fallback for JPEG). Computes:
  - Linear RGB palette across luminance quantiles (p05, p25, p50, p75, p95)
  - Contrast metrics (RMS linear/sRGB, Michelson, dynamic range in stops)
  - 2D radix-2 FFT spectral energy in 3 bands (macro, meso, micro)
  - Dominant strata/edge orientation & anisotropy via 3x3 Sobel structure tensor
  - Perceptual distance & similarity score between --ref and --render

Usage:
  python3 tools/shader_agent/analyze_ref.py --ref target.jpg --render bob.png [--out report.json]
  python3 tools/shader_agent/analyze_ref.py --ref-dir /tmp/bob-runs/r02-ref-plates --out profiles.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)


def _decode_png_rgb(data: bytes) -> tuple[int, int, bytearray]:
    """Decode non-interlaced 8-bit PNG (ct 0, 2, 3, 4, 6) into flat RGB bytearray."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, w, h, bd, ct, interlace = 8, 0, 0, 0, 0, 0
    idat, plte = bytearray(), None
    while pos + 8 <= len(data):
        length, ctype = struct.unpack_from(">I4s", data, pos)
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bd, ct, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"PLTE":
            plte = chunk
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bd != 8 or interlace != 0:
        raise ValueError(f"unsupported PNG bit_depth={bd} interlace={interlace}")
    bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ct)
    if bpp is None:
        raise ValueError(f"unsupported PNG color_type={ct}")
    raw = zlib.decompress(bytes(idat))
    stride = w * bpp
    recon = bytearray(h * stride)
    src = 0
    for y in range(h):
        ftype = raw[src]
        src += 1
        row, prev = y * stride, (y - 1) * stride
        if ftype == 0:
            recon[row : row + stride] = raw[src : src + stride]
        elif ftype == 1:
            for i in range(stride):
                recon[row + i] = (raw[src + i] + (recon[row + i - bpp] if i >= bpp else 0)) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                recon[row + i] = (raw[src + i] + (recon[prev + i] if y > 0 else 0)) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = recon[row + i - bpp] if i >= bpp else 0
                b = recon[prev + i] if y > 0 else 0
                recon[row + i] = (raw[src + i] + ((a + b) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = recon[row + i - bpp] if i >= bpp else 0
                b = recon[prev + i] if y > 0 else 0
                c = recon[prev + i - bpp] if (y > 0 and i >= bpp) else 0
                recon[row + i] = (raw[src + i] + _paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"unknown PNG filter {ftype}")
        src += stride

    if ct == 2:
        return w, h, recon
    rgb = bytearray(w * h * 3)
    if ct == 6:
        for i in range(w * h):
            rgb[i * 3 : i * 3 + 3] = recon[i * 4 : i * 4 + 3]
    elif ct in (0, 4):
        step = 1 if ct == 0 else 2
        for i in range(w * h):
            v = recon[i * step]
            rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v
    elif ct == 3 and plte is not None:
        for i in range(w * h):
            idx = recon[i] * 3
            rgb[i * 3 : i * 3 + 3] = plte[idx : idx + 3]
    else:
        raise ValueError(f"cannot convert PNG color_type={ct}")
    return w, h, rgb


def _load_image_rgb_resized(path: Path, size: int) -> tuple[int, int, bytearray]:
    """Load PNG/JPEG, center-crop to square (isotropic FFT/Sobel), and resize to (size, size) RGB."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")

    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            side = min(w, h)
            x0, y0 = (w - side) // 2, (h - side) // 2
            im = im.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.Resampling.BILINEAR)
            return size, size, bytearray(im.tobytes())
    except ImportError:
        pass

    if shutil.which("sips"):
        with tempfile.TemporaryDirectory() as td:
            out_png, crop_png = Path(td) / "resized.png", Path(td) / "cropped.png"
            info = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)], capture_output=True, text=True)
            sw = sh = 0
            for ln in info.stdout.splitlines():
                if "pixelWidth:" in ln:
                    sw = int(ln.split(":")[-1].strip())
                elif "pixelHeight:" in ln:
                    sh = int(ln.split(":")[-1].strip())
            if sw > 0 and sh > 0:
                side = min(sw, sh)
                r1 = subprocess.run(["sips", "-c", str(side), str(side), "-s", "format", "png", str(path), "--out", str(crop_png)], capture_output=True, text=True)
                r = subprocess.run(["sips", "-z", str(size), str(size), str(crop_png), "--out", str(out_png)], capture_output=True, text=True) if r1.returncode == 0 and crop_png.is_file() else r1
            else:
                r = subprocess.run(["sips", "-z", str(size), str(size), "-s", "format", "png", str(path), "--out", str(out_png)], capture_output=True, text=True)
            if r.returncode == 0 and out_png.is_file():
                return _decode_png_rgb(out_png.read_bytes())

    magick = shutil.which("magick") or shutil.which("convert")
    if magick:
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "resized.png"
            r = subprocess.run([magick, str(path), "-gravity", "center", "-crop", "1:1", "+repage", "-resize", f"{size}x{size}!", "-depth", "8", "PNG24:" + str(out_png)], capture_output=True, text=True)
            if r.returncode == 0 and out_png.is_file():
                return _decode_png_rgb(out_png.read_bytes())

    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "resized.png"
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vf", f"crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size}", "-pix_fmt", "rgb24", str(out_png)], capture_output=True, text=True)
            if r.returncode == 0 and out_png.is_file():
                return _decode_png_rgb(out_png.read_bytes())

    raw = path.read_bytes()
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        w, h, rgb = _decode_png_rgb(raw)
        if w == size and h == size:
            return w, h, rgb
        side = min(w, h)
        x0, y0 = (w - side) // 2, (h - side) // 2
        out = bytearray(size * size * 3)
        for dy in range(size):
            sy = y0 + min(side - 1, int((dy + 0.5) * side / size))
            for dx in range(size):
                sx = x0 + min(side - 1, int((dx + 0.5) * side / size))
                soff, doff = (sy * w + sx) * 3, (dy * size + dx) * 3
                out[doff : doff + 3] = rgb[soff : soff + 3]
        return size, size, out

    raise RuntimeError(f"unable to decode {path}: install Pillow or ensure sips/magick/ffmpeg is on PATH")


_SRGB_TO_LIN = [
    (i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4
    for i in range(256)
]


def _lin_to_srgb_u8(v: float) -> int:
    v = max(0.0, min(1.0, v))
    s = 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
    return max(0, min(255, int(round(s * 255.0))))


def _lin_rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(_lin_to_srgb_u8(rgb[0]), _lin_to_srgb_u8(rgb[1]), _lin_to_srgb_u8(rgb[2]))


def _lin_rgb_to_lab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = rgb
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    f = lambda t: t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0
    fx, fy, fz = f(x), f(y), f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _delta_e(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    la, aa, ba = _lin_rgb_to_lab(a)
    lb, ab, bb = _lin_rgb_to_lab(b)
    return math.sqrt((la - lb) ** 2 + (aa - ab) ** 2 + (ba - bb) ** 2)


def _fft1d(x: list[complex]) -> list[complex]:
    n, out, j = len(x), list(x), 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]
    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u, v = out[start + k], out[start + k + half] * w
                out[start + k] = u + v
                out[start + k + half] = u - v
                w *= wlen
        length <<= 1
    return out


def _fft_band_energy(luma_grid: list[list[float]]) -> dict[str, float]:
    n = len(luma_grid)
    mean_v = sum(sum(row) for row in luma_grid) / (n * n)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1))) for i in range(n)]
    rows_f = [_fft1d([complex((luma_grid[y][x] - mean_v) * hann[y] * hann[x], 0.0) for x in range(n)]) for y in range(n)]
    half = n / 2.0
    e_macro = e_meso = e_micro = 0.0
    for x in range(n):
        col_f = _fft1d([rows_f[y][x] for y in range(n)])
        fx = x if x <= n // 2 else x - n
        for y in range(n):
            if x == 0 and y == 0:
                continue
            fy = y if y <= n // 2 else y - n
            r_norm = math.hypot(fx, fy) / half
            pwr = col_f[y].real * col_f[y].real + col_f[y].imag * col_f[y].imag
            if r_norm <= 0.12:
                e_macro += pwr
            elif r_norm <= 0.40:
                e_meso += pwr
            else:
                e_micro += pwr
    total = max(e_macro + e_meso + e_micro, 1e-12)
    return {
        "macro_frac": round(e_macro / total, 5),
        "meso_frac": round(e_meso / total, 5),
        "micro_frac": round(e_micro / total, 5),
        "macro_log10": round(math.log10(max(e_macro, 1e-12)), 4),
        "meso_log10": round(math.log10(max(e_meso, 1e-12)), 4),
        "micro_log10": round(math.log10(max(e_micro, 1e-12)), 4),
    }


def _sobel_orientation(luma_grid: list[list[float]]) -> dict[str, float]:
    n = len(luma_grid)
    jxx = jyy = jxy = sum_ax = sum_ay = sum_mag = 0.0
    for y in range(1, n - 1):
        r0, r1, r2 = luma_grid[y - 1], luma_grid[y], luma_grid[y + 1]
        for x in range(1, n - 1):
            gx = (-r0[x - 1] + r0[x + 1]) + 2.0 * (-r1[x - 1] + r1[x + 1]) + (-r2[x - 1] + r2[x + 1])
            gy = (-r0[x - 1] - 2.0 * r0[x] - r0[x + 1]) + (r2[x - 1] + 2.0 * r2[x] + r2[x + 1])
            jxx += gx * gx
            jyy += gy * gy
            jxy += gx * gy
            sum_ax += abs(gx)
            sum_ay += abs(gy)
            sum_mag += math.hypot(gx, gy)
    strata_deg = math.degrees(0.5 * math.atan2(2.0 * jxy, jxx - jyy)) + 90.0
    while strata_deg >= 90.0:
        strata_deg -= 180.0
    while strata_deg < -90.0:
        strata_deg += 180.0
    return {
        "dominant_strata_deg": round(strata_deg, 2),
        "coherence": round(math.hypot(jxx - jyy, 2.0 * jxy) / max(jxx + jyy, 1e-12), 4),
        "horizontal_ratio": round(sum_ay / max(sum_ax + sum_ay, 1e-12), 4),
        "mean_grad_mag": round(sum_mag / max((n - 2) * (n - 2), 1), 5),
    }


def analyze_image(path: Path, size: int = 128) -> dict[str, Any]:
    if size & (size - 1) != 0 or size < 16:
        raise ValueError(f"size must be a power of 2 >= 16, got {size}")
    w, h, rgb = _load_image_rgb_resized(path, size)
    n_pix = w * h
    pixels: list[tuple[float, float, float, float]] = []
    srgb_grid: list[list[float]] = []
    lr_s = lg_s = lb_s = ly_s = sy_s = 0.0
    for y in range(h):
        row: list[float] = []
        base = y * w * 3
        for x in range(w):
            off = base + x * 3
            r8, g8, b8 = rgb[off], rgb[off + 1], rgb[off + 2]
            lr, lg, lb = _SRGB_TO_LIN[r8], _SRGB_TO_LIN[g8], _SRGB_TO_LIN[b8]
            ly = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb
            sy = (0.2126 * r8 + 0.7152 * g8 + 0.0722 * b8) / 255.0
            pixels.append((ly, lr, lg, lb))
            row.append(sy)
            lr_s += lr
            lg_s += lg
            lb_s += lb
            ly_s += ly
            sy_s += sy
        srgb_grid.append(row)

    pixels.sort(key=lambda t: t[0])
    palette: dict[str, dict[str, Any]] = {}
    for name, q0, q1 in (("p05", 0.0, 0.10), ("p25", 0.15, 0.35), ("p50", 0.40, 0.60), ("p75", 0.65, 0.85), ("p95", 0.90, 1.0)):
        i0, i1 = int(q0 * n_pix), max(int(q0 * n_pix) + 1, int(q1 * n_pix))
        sl = pixels[i0:i1]
        cnt = len(sl)
        mr, mg, mb, my = sum(t[1] for t in sl) / cnt, sum(t[2] for t in sl) / cnt, sum(t[3] for t in sl) / cnt, sum(t[0] for t in sl) / cnt
        palette[name] = {"linear_rgb": [round(mr, 5), round(mg, 5), round(mb, 5)], "linear_luma": round(my, 5), "srgb_hex": _lin_rgb_to_hex((mr, mg, mb))}

    lin_mean, srgb_mean = ly_s / n_pix, sy_s / n_pix
    lin_std = math.sqrt(sum((t[0] - lin_mean) ** 2 for t in pixels) / n_pix)
    srgb_std = math.sqrt(sum((v - srgb_mean) ** 2 for row in srgb_grid for v in row) / n_pix)
    y05, y50, y95 = pixels[int(0.05 * (n_pix - 1))][0], pixels[int(0.50 * (n_pix - 1))][0], pixels[int(0.95 * (n_pix - 1))][0]
    mean_lin = (lr_s / n_pix, lg_s / n_pix, lb_s / n_pix)
    return {
        "file": path.name,
        "path": str(path),
        "analysis_size": size,
        "mean_linear_rgb": [round(mean_lin[0], 5), round(mean_lin[1], 5), round(mean_lin[2], 5)],
        "mean_srgb_hex": _lin_rgb_to_hex(mean_lin),
        "palette_quantiles": palette,
        "contrast": {
            "linear_luma_mean": round(lin_mean, 5),
            "linear_luma_std": round(lin_std, 5),
            "srgb_luma_mean": round(srgb_mean, 5),
            "srgb_luma_std": round(srgb_std, 5),
            "p05_luma": round(y05, 5),
            "p50_luma": round(y50, 5),
            "p95_luma": round(y95, 5),
            "michelson": round((y95 - y05) / max(y95 + y05, 1e-6), 4),
            "dynamic_range_stops": round(math.log2(max(y95, 1e-4) / max(y05, 1e-4)), 3),
        },
        "fft_bands": _fft_band_energy(srgb_grid),
        "sobel_strata": _sobel_orientation(srgb_grid),
    }


def compare_profiles(ref: dict[str, Any], ren: dict[str, Any]) -> dict[str, Any]:
    qs = ("p05", "p25", "p50", "p75", "p95")
    des = [_delta_e(tuple(ref["palette_quantiles"][q]["linear_rgb"]), tuple(ren["palette_quantiles"][q]["linear_rgb"])) for q in qs]
    mean_de = sum(des) / len(des)
    d_mich = abs(ref["contrast"]["michelson"] - ren["contrast"]["michelson"])
    d_std = abs(ref["contrast"]["srgb_luma_std"] - ren["contrast"]["srgb_luma_std"])
    f_ref, f_ren = ref["fft_bands"], ren["fft_bands"]
    fft_l1 = abs(f_ref["macro_frac"] - f_ren["macro_frac"]) + abs(f_ref["meso_frac"] - f_ren["meso_frac"]) + abs(f_ref["micro_frac"] - f_ren["micro_frac"])
    s_ref, s_ren = ref["sobel_strata"], ren["sobel_strata"]
    raw_ang = abs(s_ref["dominant_strata_deg"] - s_ren["dominant_strata_deg"]) % 180.0
    ang_diff = min(raw_ang, 180.0 - raw_ang)
    horiz_diff = abs(s_ref["horizontal_ratio"] - s_ren["horizontal_ratio"])
    dist = (
        0.38 * min(1.5, mean_de / 35.0)
        + 0.22 * min(1.5, 0.55 * d_mich + 2.2 * d_std)
        + 0.25 * min(1.5, fft_l1 / 0.80)
        + 0.15 * min(1.5, 0.60 * (ang_diff / 90.0) + 0.40 * (horiz_diff / 0.35))
    )
    return {
        "palette_delta_e_mean": round(mean_de, 3),
        "palette_delta_e_by_quantile": {q: round(d, 3) for q, d in zip(qs, des)},
        "contrast_michelson_delta": round(d_mich, 4),
        "contrast_srgb_std_delta": round(d_std, 4),
        "fft_band_l1": round(fft_l1, 5),
        "strata_angle_delta_deg": round(ang_diff, 2),
        "horizontal_ratio_delta": round(horiz_diff, 4),
        "perceptual_distance": round(dist, 4),
        "similarity_score": round(100.0 * math.exp(-1.8 * dist), 2),
    }


def format_report(payload: dict[str, Any]) -> str:
    if "comparison" in payload:
        ref, ren, cmp = payload["ref"], payload["render"], payload["comparison"]
        return "\n".join([
            f"=== analyze_ref: {ref['file']} vs {ren['file']} ===",
            f"Perceptual distance: {cmp['perceptual_distance']:.4f} | Similarity: {cmp['similarity_score']:.1f}/100",
            f"Palette mean dE: {cmp['palette_delta_e_mean']:.2f} (ref p50={ref['palette_quantiles']['p50']['srgb_hex']} vs ren p50={ren['palette_quantiles']['p50']['srgb_hex']})",
            f"Contrast: ref(mich={ref['contrast']['michelson']:.3f}, std={ref['contrast']['srgb_luma_std']:.3f}) vs ren(mich={ren['contrast']['michelson']:.3f}, std={ren['contrast']['srgb_luma_std']:.3f})",
            f"FFT macro/meso/micro: ref=({ref['fft_bands']['macro_frac']:.2f}/{ref['fft_bands']['meso_frac']:.2f}/{ref['fft_bands']['micro_frac']:.2f}) vs ren=({ren['fft_bands']['macro_frac']:.2f}/{ren['fft_bands']['meso_frac']:.2f}/{ren['fft_bands']['micro_frac']:.2f}) | L1={cmp['fft_band_l1']:.4f}",
            f"Strata orientation: ref={ref['sobel_strata']['dominant_strata_deg']:+.1f} deg (coh={ref['sobel_strata']['coherence']:.2f}, h={ref['sobel_strata']['horizontal_ratio']:.2f}) vs ren={ren['sobel_strata']['dominant_strata_deg']:+.1f} deg (coh={ren['sobel_strata']['coherence']:.2f}, h={ren['sobel_strata']['horizontal_ratio']:.2f}) | dAng={cmp['strata_angle_delta_deg']:.1f} deg",
        ])
    if "profiles" in payload:
        lines = [f"=== analyze_ref batch ({len(payload['profiles'])} plates) ==="]
        for p in payload["profiles"]:
            pal, fft, sob = p["palette_quantiles"], p["fft_bands"], p["sobel_strata"]
            lines.append(
                f"- {p['file']}: p05={pal['p05']['srgb_hex']} p50={pal['p50']['srgb_hex']} p95={pal['p95']['srgb_hex']} "
                f"| mich={p['contrast']['michelson']:.3f} std={p['contrast']['srgb_luma_std']:.3f} "
                f"| FFT={fft['macro_frac']:.2f}/{fft['meso_frac']:.2f}/{fft['micro_frac']:.2f} "
                f"| strata={sob['dominant_strata_deg']:+.1f}deg (coh={sob['coherence']:.2f}, h={sob['horizontal_ratio']:.2f})"
            )
        return "\n".join(lines)
    p = payload["ref"]
    pal, fft, sob = p["palette_quantiles"], p["fft_bands"], p["sobel_strata"]
    return "\n".join([
        f"=== analyze_ref: {p['file']} ===",
        f"Palette: p05={pal['p05']['srgb_hex']} p25={pal['p25']['srgb_hex']} p50={pal['p50']['srgb_hex']} p75={pal['p75']['srgb_hex']} p95={pal['p95']['srgb_hex']}",
        f"Contrast: mich={p['contrast']['michelson']:.3f} srgb_std={p['contrast']['srgb_luma_std']:.3f} DR={p['contrast']['dynamic_range_stops']:.2f} stops",
        f"FFT macro/meso/micro: {fft['macro_frac']:.3f} / {fft['meso_frac']:.3f} / {fft['micro_frac']:.3f}",
        f"Sobel strata: angle={sob['dominant_strata_deg']:+.1f} deg coherence={sob['coherence']:.3f} horizontal_ratio={sob['horizontal_ratio']:.3f}",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze reference/render images (linear palette, contrast, 3-band FFT, Sobel strata).")
    ap.add_argument("--ref", type=Path, help="Reference target image (PNG/JPEG)")
    ap.add_argument("--render", type=Path, help="Bob render image to compare against --ref")
    ap.add_argument("--ref-dir", type=Path, help="Directory of reference plates to profile in batch")
    ap.add_argument("--size", type=int, default=128, help="Analysis grid size (power of 2, default 128)")
    ap.add_argument("--out", type=Path, help="Write JSON output to this path")
    ap.add_argument("--json", action="store_true", help="Print JSON to stdout instead of text report")
    args = ap.parse_args(argv)
    if not args.ref and not args.ref_dir:
        ap.error("provide --ref <image> or --ref-dir <dir>")

    payload: dict[str, Any] = {}
    if args.ref_dir:
        files = sorted(p for p in args.ref_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
        if not files:
            raise SystemExit(f"no images found in {args.ref_dir}")
        profiles = [analyze_image(f, size=args.size) for f in files]
        payload = {"source_dir": str(args.ref_dir), "count": len(profiles), "profiles": profiles, "by_name": {p["file"]: p for p in profiles}}
    else:
        ref_prof = analyze_image(args.ref, size=args.size)
        payload["ref"] = ref_prof
        if args.render:
            ren_prof = analyze_image(args.render, size=args.size)
            payload["render"] = ren_prof
            payload["comparison"] = compare_profiles(ref_prof, ren_prof)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2) if args.json else format_report(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
