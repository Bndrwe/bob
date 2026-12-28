#!/usr/bin/env python3
"""Bake an 8-angle RGBA foliage billboard impostor atlas PNG + metadata JSON using Bob.

Pure Python stdlib, cross-platform (macOS + Windows).
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib


def find_bob(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("BOB")
    if env:
        return Path(env).resolve()
    root = Path(__file__).resolve().parents[2]
    for rel in ("target/bob-metal", "target/bob.exe", "target/bob", "target/release/bob.exe", "target/release/bob"):
        cand = root / rel
        if cand.is_file():
            return cand.resolve()
    which = shutil.which("bob")
    if which:
        return Path(which).resolve()
    raise FileNotFoundError("bob binary not found; pass --bob or set BOB env var")


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png_rgba(data: bytes) -> tuple[int, int, bytearray]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    pos, w, h, ct, idat = 8, 0, 0, 0, []
    while pos + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            w, h, bd, ct, comp, flt, ilace = struct.unpack(">IIBBBBB", chunk)
            if bd != 8 or ct not in (2, 6) or comp != 0 or flt != 0 or ilace != 0:
                raise ValueError(f"unsupported PNG format: bit_depth={bd} color_type={ct} interlace={ilace}")
        elif kind == b"IDAT":
            idat.append(chunk)
        elif kind == b"IEND":
            break
    bpp = 4 if ct == 6 else 3
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != (stride + 1) * h:
        raise ValueError("PNG decompressed size mismatch")
    prev = bytearray(stride)
    out = bytearray(w * h * 4)
    idx = 0
    for y in range(h):
        flt = raw[idx]
        idx += 1
        row = bytearray(raw[idx : idx + stride])
        idx += stride
        if flt == 1:
            for x in range(bpp, stride):
                row[x] = (row[x] + row[x - bpp]) & 0xFF
        elif flt == 2:
            for x in range(stride):
                row[x] = (row[x] + prev[x]) & 0xFF
        elif flt == 3:
            for x in range(stride):
                left = row[x - bpp] if x >= bpp else 0
                row[x] = (row[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif flt == 4:
            for x in range(stride):
                left = row[x - bpp] if x >= bpp else 0
                up_left = prev[x - bpp] if x >= bpp else 0
                row[x] = (row[x] + _paeth(left, prev[x], up_left)) & 0xFF
        elif flt != 0:
            raise ValueError(f"unsupported PNG filter {flt}")
        prev = row
        dst = y * w * 4
        if bpp == 4:
            out[dst : dst + stride] = row
        else:
            for px in range(w):
                s = px * 3
                d = dst + px * 4
                out[d : d + 3] = row[s : s + 3]
                out[d + 3] = 255
    return w, h, out


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def write_png_rgba(w: int, h: int, rgba: bytes | bytearray) -> bytes:
    stride = w * 4
    raw = bytearray((stride + 1) * h)
    for y in range(h):
        raw[y * (stride + 1)] = 0
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgba[y * stride : (y + 1) * stride]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def grid_dims(n: int) -> tuple[int, int]:
    rows = 1
    for r in range(int(math.isqrt(n)), 0, -1):
        if n % r == 0:
            rows = r
            break
    return n // rows, rows


def eval_bbox(bob: Path, pipe_path: Path) -> tuple[list[float], list[float]]:
    res = subprocess.run([str(bob), "eval", "--json", str(pipe_path)], capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"bob eval --json failed: {res.stderr or res.stdout}")
    doc = json.loads(res.stdout)
    parts = doc.get("parts") or {}
    if not parts:
        raise RuntimeError(f"no parts found in {pipe_path}")
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    for info in parts.values():
        bmin, bmax = info["bbox_min"], info["bbox_max"]
        for k in range(3):
            lo[k] = min(lo[k], float(bmin[k]))
            hi[k] = max(hi[k], float(bmax[k]))
    return lo, hi


def bake_impostor(
    pipe_path: Path,
    out_png: Path,
    meta_path: Path | None = None,
    bob: Path | None = None,
    frame_size: int = 256,
    angles: int = 8,
    spp: int = 8,
    elev_deg: float = 12.0,
    fov_deg: float = 35.0,
) -> dict:
    bob_bin = bob or find_bob(None)
    pipe_abs = pipe_path.resolve()
    out_abs = out_png.resolve()
    meta_abs = meta_path.resolve() if meta_path else out_abs.with_suffix(".json")
    lo, hi = eval_bbox(bob_bin, pipe_abs)
    center = [(lo[k] + hi[k]) * 0.5 for k in range(3)]
    ext = [hi[k] - lo[k] for k in range(3)]
    radius = 0.5 * math.sqrt(sum(e * e for e in ext))
    dist = max(radius / math.sin(math.radians(fov_deg * 0.5)) * 1.15, max(ext) * 1.5, 1.0)
    cols, rows = grid_dims(angles)
    atlas_w, atlas_h = cols * frame_size, rows * frame_size
    atlas = bytearray(atlas_w * atlas_h * 4)
    src_text = pipe_abs.read_text(encoding="utf-8")
    el = math.radians(elev_deg)
    frames_meta = []

    with tempfile.TemporaryDirectory(prefix="bob-impostor-") as td:
        tmp = Path(td)
        for i in range(angles):
            az_deg = i * 360.0 / angles
            az = math.radians(az_deg)
            cx = center[0] + dist * math.cos(el) * math.sin(az)
            cy = center[1] - dist * math.cos(el) * math.cos(az)
            cz = center[2] + dist * math.sin(el)
            override = (
                f"\ncamera(({cx:.6f},{cy:.6f},{cz:.6f}),({center[0]:.6f},{center[1]:.6f},{center[2]:.6f}),fov={fov_deg:.2f})\n"
                f"render(transparent=true, ground=false, size=({frame_size},{frame_size}), spp={spp})\n"
            )
            frame_png = tmp / f"frame_{i:02d}.png"
            cmd = [str(bob_bin), "eval", "--render", str(frame_png), "--size", f"{frame_size}x{frame_size}", "--spp", str(spp), "-"]
            res = subprocess.run(cmd, input=src_text + override, text=True, capture_output=True, cwd=str(pipe_abs.parent), timeout=180)
            if res.returncode != 0 or not frame_png.is_file():
                raise RuntimeError(f"render angle {i} ({az_deg:.1f} deg) failed: {res.stderr or res.stdout}")
            fw, fh, rgba = read_png_rgba(frame_png.read_bytes())
            if fw != frame_size or fh != frame_size:
                raise RuntimeError(f"frame {i} size {fw}x{fh} != {frame_size}x{frame_size}")
            col_i, row_i = i % cols, i // cols
            ox, oy = col_i * frame_size, row_i * frame_size
            for y in range(frame_size):
                s0 = y * frame_size * 4
                d0 = ((oy + y) * atlas_w + ox) * 4
                atlas[d0 : d0 + frame_size * 4] = rgba[s0 : s0 + frame_size * 4]
            frames_meta.append({
                "index": i,
                "azimuth_deg": round(az_deg, 4),
                "uv_rect": [col_i / cols, row_i / rows, (col_i + 1) / cols, (row_i + 1) / rows],
            })

    out_abs.parent.mkdir(parents=True, exist_ok=True)
    meta_abs.parent.mkdir(parents=True, exist_ok=True)
    out_abs.write_bytes(write_png_rgba(atlas_w, atlas_h, atlas))
    meta = {
        "source": str(pipe_abs),
        "atlas": str(out_abs),
        "frame_count": angles,
        "frame_size": [frame_size, frame_size],
        "grid": [cols, rows],
        "size": [atlas_w, atlas_h],
        "elevation_deg": elev_deg,
        "fov_deg": fov_deg,
        "bbox": {"min": lo, "max": hi, "center": center, "radius": round(radius, 6)},
        "frames": frames_meta,
    }
    meta_abs.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bake 8-angle RGBA foliage impostor atlas PNG + metadata JSON.")
    ap.add_argument("input", type=Path, help="Input .pipe foliage script")
    ap.add_argument("--out", "-o", type=Path, required=True, help="Output RGBA atlas PNG path")
    ap.add_argument("--meta", type=Path, default=None, help="Output metadata JSON path (default: <out>.json)")
    ap.add_argument("--bob", type=str, default=None, help="Path to bob binary")
    ap.add_argument("--frame-size", type=int, default=256, help="Single tile size in pixels (default: 256)")
    ap.add_argument("--angles", type=int, default=8, help="Azimuthal view count (default: 8)")
    ap.add_argument("--spp", type=int, default=8, help="Samples per pixel per view (default: 8)")
    ap.add_argument("--elev", type=float, default=12.0, help="Camera elevation in degrees (default: 12)")
    args = ap.parse_args(argv)
    if args.frame_size < 16 or args.angles < 1 or args.spp < 1:
        ap.error("--frame-size >= 16, --angles >= 1, --spp >= 1 required")
    bob_bin = find_bob(args.bob)
    meta = bake_impostor(args.input, args.out, args.meta, bob_bin, args.frame_size, args.angles, args.spp, args.elev)
    print(f"baked {meta['frame_count']} views -> {meta['atlas']} ({meta['size'][0]}x{meta['size'][1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
