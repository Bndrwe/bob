#!/usr/bin/env python3
"""Public regression tests for ink_tex image cache reuse and role validation.

Run with BOB=/path/to/bob python3 bench/test_ink_tex_cache.py.
"""

import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
WIDTH, HEIGHT = 48, 36


def _png_chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png_rgba8(path, w, h, pixel_fn):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(pixel_fn(x, y))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _png_chunk(b"IEND", b"")
    path.write_bytes(data)


def write_png_rgb8(path, w, h, rgb):
    raw = bytearray()
    for _ in range(h):
        raw.append(0)
        raw.extend(bytes(rgb) * w)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _png_chunk(b"IEND", b"")
    path.write_bytes(data)


def write_hdr_solid(path, r, g, b, w=4, h=4):
    import math
    top = max(r, g, b)
    if top < 1e-32:
        rgbe = bytes((0, 0, 0, 0))
    else:
        m, e = math.frexp(top)
        scale = m * 256.0 / top
        rgbe = bytes((min(255, int(r * scale)), min(255, int(g * scale)), min(255, int(b * scale)), e + 128))
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
    path.write_bytes(header + rgbe * (w * h))


def read_png_rgba8(path):
    raw = path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError(f"not a PNG: {path}")
    pos = 8
    idat = bytearray()
    w = h = depth = ctype = 0
    while pos < len(raw):
        n = struct.unpack(">I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + n]
        pos += 12 + n
        if tag == b"IHDR":
            w, h, depth, ctype, _, _, _ = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if depth != 8 or ctype not in (2, 6):
        raise AssertionError(f"unsupported PNG format depth={depth} ctype={ctype}")
    bpp = 4 if ctype == 6 else 3
    stride = w * bpp
    dec = zlib.decompress(bytes(idat))
    out = bytearray()
    prev = bytearray(stride)
    off = 0
    for _ in range(h):
        flt = dec[off]
        off += 1
        row = bytearray(dec[off : off + stride])
        off += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        elif flt != 0:
            raise AssertionError(f"unexpected PNG filter {flt}")
        prev = row
        if bpp == 4:
            out.extend(row)
        else:
            for i in range(0, stride, 3):
                out.extend((row[i], row[i + 1], row[i + 2], 255))
    return w, h, out


def write_quad_obj(path, width=2.0, height=1.5):
    hw, hh = width / 2.0, height / 2.0
    path.write_text(
        f"""v {-hw} 0 {-hh}
v {hw} 0 {-hh}
v {hw} 0 {hh}
v {-hw} 0 {hh}
v {-hw} 0.08 {-hh}
v {hw} 0.08 {-hh}
v {hw} 0.08 {hh}
v {-hw} 0.08 {hh}
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
f 5/1 8/4 7/3 6/2
f 1/1 5/2 6/3 2/4
f 2/1 6/2 7/3 3/4
f 3/1 7/2 8/3 4/4
f 4/1 8/2 5/3 1/4
""",
        encoding="utf-8",
    )


def region_mean_rgb(path, x0f, y0f, x1f, y1f):
    w, h, px = read_png_rgba8(path)
    x0, x1 = max(0, int(w * x0f)), min(w, int(w * x1f))
    y0, y1 = max(0, int(h * y0f)), min(h, int(h * y1f))
    rs = gs = bs = n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            i = (y * w + x) * 4
            rs += px[i]
            gs += px[i + 1]
            bs += px[i + 2]
            n += 1
    if n == 0:
        raise AssertionError("empty ROI")
    return (rs / n, gs / n, bs / n)


def has_gpu_flag():
    proc = subprocess.run([str(BOB), "eval", "--help"], capture_output=True, text=True)
    return "--gpu" in (proc.stdout + proc.stderr)


class InkTexCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="bob_ink_cache_")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_quad_obj(self.dir / "plate.obj")
        # Left half: bright blue opaque ink (a=255).
        # Right half: transparent yellow (255, 220, 40, a=0).
        # Under ink_tex (premultiplied), right half becomes (0, 0, 0).
        # Under ordinary texture (RGB decode), right half stays bright yellow.
        write_png_rgba8(
            self.dir / "ink_yellow_alpha0.png",
            16,
            16,
            lambda x, _y: (20, 80, 240, 255) if x < 8 else (255, 220, 40, 0),
        )
        write_png_rgb8(self.dir / "albedo.png", 8, 8, (180, 120, 90))
        write_png_rgb8(self.dir / "normal.png", 8, 8, (128, 128, 255))
        write_hdr_solid(self.dir / "rough.hdr", 0.4, 0.4, 0.4)
        write_hdr_solid(self.dir / "coat.hdr", 0.6, 0.6, 0.6)
        write_hdr_solid(self.dir / "bump.hdr", 0.5, 0.5, 0.5)

    def run_bob(self, script_text, out_name="out.png", extra_args=()):
        script = self.dir / "scene.pipe"
        script.write_text(script_text, encoding="utf-8")
        out = self.dir / out_name
        cmd = [str(BOB), "render", *extra_args, "--json", "--out", str(out), str(script)]
        proc = subprocess.run(cmd, cwd=self.dir, capture_output=True, text=True, timeout=60)
        return proc, out

    def assert_mixed_role_rejected(self, proc, label):
        combined = proc.stdout + "\n" + proc.stderr
        self.assertNotEqual(proc.returncode, 0, f"{label} unexpectedly succeeded: {combined}")
        self.assertIn("ink_tex=", combined, f"{label} failed without ink_tex role error: {combined}")
        self.assertIn("can't reuse the same picture", combined, f"{label} failed with unexpected error: {combined}")

    def test_ink_cache_initial_mixed_role_rejected(self):
        script = f"""
a = load("plate.obj") | move(-1.2, 0, 0) | mat(color=(0.7, 0.7, 0.7), ink_tex="ink_yellow_alpha0.png", uv=true)
b = load("plate.obj") | move(1.2, 0, 0) | mat(texture="ink_yellow_alpha0.png", uv=true)
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, _ = self.run_bob(script, "initial_mixed.png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assert_mixed_role_rejected(proc, "initial mixed role")

    def test_ink_cache_shutter_late_texture_rejected(self):
        script = f"""
a = load("plate.obj") | move(-1.2, 0, 0) | mat(color=(0.7, 0.7, 0.7), ink_tex="ink_yellow_alpha0.png", uv=true)
_b = load("plate.obj") | move(1.2, 0, 0)
b = (_b | mat(texture="ink_yellow_alpha0.png", uv=true)) if frame > 0.2 else (_b | mat(color=(0.5, 0.5, 0.5)))
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        modes = [("--cpu",), ("--gpu",)] if has_gpu_flag() else [()]
        for flags in modes:
            label = f"shutter late texture {flags or ('default',)}"
            proc, _ = self.run_bob(script, "late_texture.png", extra_args=flags)
            self.assert_mixed_role_rejected(proc, label)

    def test_ink_cache_shutter_late_other_roles_rejected(self):
        role_args = [
            ('rough_tex="ink_yellow_alpha0.png"', False),
            ('bump_tex="ink_yellow_alpha0.png"', False),
            ('clearcoat_tex="ink_yellow_alpha0.png"', False),
            ('normal_tex="ink_yellow_alpha0.png"', False),
            ('texture="ink_yellow_alpha0.png"', True),
        ]
        for arg, on_ground in role_args:
            with self.subTest(arg=arg, ground=on_ground):
                if on_ground:
                    tail = 'ground(texture="ink_yellow_alpha0.png") if frame > 0.2 else ground(color=(0.5, 0.5, 0.5))'
                    ground_flag = "true"
                else:
                    tail = f'_b = load("plate.obj") | move(1.2, 0, 0)\nb = (_b | mat(color=(0.6, 0.6, 0.6), {arg}, uv=true)) if frame > 0.2 else (_b | mat(color=(0.5, 0.5, 0.5)))'
                    ground_flag = "false"
                script = f"""
a = load("plate.obj") | move(-1.2, 0, 0) | mat(color=(0.7, 0.7, 0.7), ink_tex="ink_yellow_alpha0.png", uv=true)
{tail}
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground={ground_flag}, seed=7)
"""
                proc, _ = self.run_bob(script, "late_other.png", extra_args=("--cpu",) if has_gpu_flag() else ())
                self.assert_mixed_role_rejected(proc, f"late {arg} ground={on_ground}")

    def test_ink_cache_shutter_late_ink_on_texture_rejected(self):
        script = f"""
a = load("plate.obj") | move(-1.2, 0, 0) | mat(texture="ink_yellow_alpha0.png", uv=true)
_b = load("plate.obj") | move(1.2, 0, 0)
b = (_b | mat(color=(0.7, 0.7, 0.7), ink_tex="ink_yellow_alpha0.png", uv=true)) if frame > 0.2 else (_b | mat(color=(0.5, 0.5, 0.5)))
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, _ = self.run_bob(script, "late_ink.png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assert_mixed_role_rejected(proc, "late ink_tex on existing texture")

    def test_ink_cache_shutter_disjoint_role_swap_reloads_rgb(self):
        # Moment 0 (frame=0): ink_tex only. Moments with frame > 0.2: texture only (ink_tex removed).
        # Must succeed and reload normal RGB so the alpha=0 yellow region is NOT black.
        script = f"""
_p = load("plate.obj")
p = (_p | mat(texture="ink_yellow_alpha0.png", uv=true)) if frame > 0.2 else (_p | mat(color=(0.2, 0.2, 0.2), ink_tex="ink_yellow_alpha0.png", uv=true))
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -3.2, 0), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, out = self.run_bob(script, "role_swap.png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assertEqual(proc.returncode, 0, f"disjoint role swap failed: {proc.stdout}\n{proc.stderr}")
        r, g, b = region_mean_rgb(out, 0.62, 0.35, 0.82, 0.65)
        self.assertGreater(r, 80.0, f"alpha=0 region stayed dark (stale premultiplied ink cache): rgb=({r:.1f},{g:.1f},{b:.1f})")
        self.assertGreater(g, 70.0, f"alpha=0 region lost yellow green channel: rgb=({r:.1f},{g:.1f},{b:.1f})")
        self.assertGreater(r - b, 40.0, f"alpha=0 region was not yellow: rgb=({r:.1f},{g:.1f},{b:.1f})")

    def test_ink_cache_shutter_shared_ink_plate_allowed(self):
        script = f"""
a = load("plate.obj") | move(-1.15, 0.1 * frame, 0) | mat(color=(0.15, 0.15, 0.15), ink_tex="ink_yellow_alpha0.png", uv=true)
b = load("plate.obj") | move(1.15, -0.1 * frame, 0) | mat(color=(0.15, 0.15, 0.15), ink_tex="ink_yellow_alpha0.png", ink_color="#f0f0f0", uv=true)
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, out = self.run_bob(script, "shared_ink.png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assertEqual(proc.returncode, 0, f"shared ink plate failed: {proc.stdout}\n{proc.stderr}")
        left_ink = region_mean_rgb(out, 0.10, 0.35, 0.22, 0.65)
        right_ink = region_mean_rgb(out, 0.56, 0.35, 0.68, 0.65)
        self.assertGreater(left_ink[2], left_ink[0] + 20.0, f"default ink lost blue hue: {left_ink}")
        self.assertGreater(right_ink[0], left_ink[0] + 40.0, f"ink_color override lost on shared plate: left={left_ink} right={right_ink}")

    def test_ink_cache_shutter_distinct_maps_allowed(self):
        script = f"""
a = load("plate.obj") | move(-1.15, 0, 0) | rot(0, 0, 12 * frame) | mat(color=(0.7, 0.7, 0.7), rough_tex="rough.hdr", clearcoat_tex="coat.hdr", normal_tex="normal.png", ink_tex="ink_yellow_alpha0.png", uv=true)
b = load("plate.obj") | move(1.15, 0, 0) | rot(0, 0, -12 * frame) | mat(texture="albedo.png", bump_tex="bump.hdr", uv=true)
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -5.2, 0.2), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, _ = self.run_bob(script, "distinct_maps.png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assertEqual(proc.returncode, 0, f"distinct maps under shutter failed: {proc.stdout}\n{proc.stderr}")

    def test_ink_cache_multi_frame_animation_allowed(self):
        script = f"""
p = load("plate.obj") | rot(0, 0, 20 * frame) | mat(color=(0.5, 0.5, 0.5), ink_tex="ink_yellow_alpha0.png", uv=true)
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -3.5, 0), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, frames=2, shutter=0.5, fps=10, exposure=0, ground=false, seed=7)
"""
        gpu = has_gpu_flag()
        proc, _ = self.run_bob(script, "anim.png", extra_args=("--gpu",) if gpu else ())
        self.assertEqual(proc.returncode, 0, f"multi-frame animation failed: {proc.stdout}\n{proc.stderr}")
        self.assertTrue((self.dir / "anim_0000.png").is_file(), "animation did not write anim_0000.png")
        self.assertTrue((self.dir / "anim_0001.png").is_file(), "animation did not write anim_0001.png")
        if gpu:
            info = json.loads(proc.stdout)
            self.assertIn("backend=cpu", str(info.get("render", "")), f"expected CPU backend for multi-moment shutter: {info}")

    def test_ink_cache_still_uses_metal_when_available(self):
        if not has_gpu_flag():
            self.skipTest("binary built without Metal")
        script = f"""
p = load("plate.obj") | mat(color=(0.5, 0.5, 0.5), ink_tex="ink_yellow_alpha0.png", uv=true)
world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -3.5, 0), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, exposure=0, ground=false, seed=7)
"""
        proc, _ = self.run_bob(script, "still_metal.png", extra_args=("--gpu",))
        self.assertEqual(proc.returncode, 0, f"still Metal render failed: {proc.stdout}\n{proc.stderr}")
        info = json.loads(proc.stdout)
        self.assertIn("backend=metal", str(info.get("render", "")), f"expected Metal backend for still render: {info}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
