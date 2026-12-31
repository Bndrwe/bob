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
        # Under ordinary texture, the right half is a hole since Bob 1.4.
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

    def shutter_render(self, material, name, board=None):
        behind = ""
        if board:
            behind = f'b = box(9,0.1,9,at=(0,1,0)) | mat("b", color={board}, emissive={board}, emission=1)\n'
        script = f"""
_p = load("plate.obj")
p = {material}
{behind}world(color=(0.8, 0.8, 0.8), strength=0.6)
light("area", at=(0, -3, 2), look=(0, 0, 0), size=2.0, power=60)
camera((0, -3.2, 0), (0, 0, 0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, shutter=1, fps=10, exposure=0, ground=false, seed=7)
"""
        proc, out = self.run_bob(script, "render_" + name + ".png", extra_args=("--cpu",) if has_gpu_flag() else ())
        self.assertEqual(proc.returncode, 0, f"{name}: {proc.stdout}\n{proc.stderr}")
        self.assertEqual(read_png_rgba8(out)[:2], (WIDTH, HEIGHT))
        return out

    def assert_same_pixels(self, actual, reference):
        # Compare decoded RGBA, including the entire opaque side and the edge.
        a, b = read_png_rgba8(actual)[2], read_png_rgba8(reference)[2]
        self.assertEqual(len(a), WIDTH * HEIGHT * 4)
        self.assertEqual(len(b), len(a))
        different = sum(a[i:i + 4] != b[i:i + 4] for i in range(0, len(a), 4))
        self.assertEqual(different, 0, f"{actual.name} vs {reference.name}: {different} pixels differ")

    def role_swap(self, name, condition, board=None):
        # A is ink, B is ordinary colour. Only B's path changes in the control.
        ink = '(_p | mat(color=(0.2, 0.2, 0.2), ink_tex="ink_yellow_alpha0.png", uv=true))'
        (self.dir / "copy.png").write_bytes((self.dir / "ink_yellow_alpha0.png").read_bytes())

        def render(path, suffix):
            material = f'(_p | mat(texture="{path}", uv=true)) if {condition} else {ink}'
            return self.shutter_render(material, name + suffix, board)

        reference = render("copy.png", "_split")
        actual = render("ink_yellow_alpha0.png", "_shared")
        self.assert_same_pixels(actual, reference)
        return actual

    def test_ink_cache_shutter_disjoint_role_swap_reloads_rgb(self):
        # The four shutter samples see ABBB, BAAA, ABBA and BAAB respectively.
        for name, condition in (
            ("AB", "frame > 0.2"),
            ("BA", "frame < 0.2"),
            ("ABA", "(frame - 0.5) * (frame - 0.5) < 0.0625"),
            ("BAB", "(frame - 0.5) * (frame - 0.5) > 0.0625"),
        ):
            with self.subTest(order=name):
                self.role_swap(name, condition)

    def test_texture_holes_and_ink_coverage(self):
        # Since 1.4 an ordinary texture cuts holes. The hidden RGB has no effect.
        write_png_rgba8(self.dir / "hidden.png", 16, 16,
                        lambda x, _y: (20, 80, 240, 255) if x < 8 else (255, 0, 255, 0))
        original = (self.dir / "hidden.png").read_bytes()
        ordinary = '_p | mat(texture="ink_yellow_alpha0.png", uv=true)'
        hidden = '_p | mat(texture="hidden.png", uv=true)'
        self.assert_same_pixels(self.shutter_render(ordinary, "ordinary"),
                                self.shutter_render(hidden, "hidden"))
        # Two independent backdrops must show through the right half only.
        for name, board in (("yellow", "(1,0.8,0)"), ("blue", "(0,0,1)")):
            out = self.shutter_render(ordinary, name, board)
            self.assert_same_pixels(out, self.shutter_render(hidden, name + "_hidden", board))
            r, g, b = region_mean_rgb(out, 0.62, 0.35, 0.82, 0.65)
            if name == "yellow":
                self.assertGreater(min(r, g) - b, 40.0)
            else:
                self.assertGreater(b - max(r, g), 40.0)
            r, g, b = region_mean_rgb(out, 0.18, 0.35, 0.38, 0.65)
            self.assertGreater(b - max(r, g), 40.0)

        self.assertEqual((self.dir / "hidden.png").read_bytes(), original)

        # Ink coverage zero must instead preserve the substrate everywhere.
        write_png_rgba8(self.dir / "clear.png", 16, 16, lambda x, y: (255, 220, 40, 0))
        bare = '_p | mat(color=(0.2, 0.2, 0.2), uv=true)'
        clear = '_p | mat(color=(0.2, 0.2, 0.2), ink_tex="clear.png", uv=true)'
        self.assert_same_pixels(self.shutter_render(clear, "clear"), self.shutter_render(bare, "bare"))

    def test_ink_cache_shutter_visible_yellow_control(self):
        # Keep the original yellow thresholds where yellow is visible through the hole.
        out = self.role_swap("yellow_AB", "frame > 0.2", "(1,0.8,0)")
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

    def test_ink_color_only_animation_matches_stills(self):
        # These distinct linear colours used to round to the same value in the motion
        # estimate. Material reuse must still distinguish them on a fixed slot.
        write_png_rgba8(self.dir / "solid.png", 16, 16, lambda x, y: (255, 255, 255, 255))
        cpu = ("--cpu",) if has_gpu_flag() else ()

        def render(name, color, frames):
            script = f"""
p = load("plate.obj") | mat(ink_tex="solid.png", ink_color={color}, uv=true)
world(color=(0.8,0.8,0.8), strength=0.6)
camera((0,-3.2,0), (0,0,0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, frames={frames}, shutter=0, ground=false, exposure=0, seed=7)
"""
            proc, out = self.run_bob(script, name + ".png", cpu)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return out

        colors = {"a": '"#b8b8b8"', "b": '"#c3c3c3"'}
        stills = {key: render(key, color, 1) for key, color in colors.items()}
        self.assertNotEqual(read_png_rgba8(stills["a"])[2], read_png_rgba8(stills["b"])[2])
        for order in ("aba", "bab"):
            render(order, f"{colors[order[1]]} if frame == 1 else {colors[order[0]]}", 3)
            for index, key in enumerate(order):
                with self.subTest(order=order, frame=index):
                    self.assert_same_pixels(self.dir / f"{order}_{index:04d}.png", stills[key])

    def test_ink_color_only_shutter_matches_independent_paths(self):
        write_png_rgba8(self.dir / "ink.png", 16, 16, lambda x, y: (255, 255, 255, 255))
        (self.dir / "other.png").write_bytes((self.dir / "ink.png").read_bytes())
        colors = {"A": "#b8b8b8", "B": "#c3c3c3", "C": "#555555"}
        cpu = ("--cpu",) if has_gpu_flag() else ()

        def render(pair, split):
            x, y = pair
            # A different path with identical bytes independently triggers full sampling.
            plate = '("ink.png" if frame < 0.5 else "other.png")' if split else '"ink.png"'
            # Allow the initial evaluation and motion probes, then only the
            # midpoints of the expected one or four moments (spp=8).
            times = (0.125, 0.375, 0.625, 0.875) if split or x != y else (0.5,)
            guard = " or ".join(f"frame == {t}" for t in (0, 0.4, 1, *times))
            script = f"""assert {guard}
c = "{colors[x]}" if frame < 0.5 else "{colors[y]}"
p = load("plate.obj") | mat(color=(0.15,0.15,0.15), ink_tex={plate}, ink_color=c, uv=true)
world(color=(0.8,0.8,0.8), strength=0.6)
light("area", at=(0,-3,2), look=(0,0,0), size=2.0, power=60)
camera((0,-3.5,0), (0,0,0), fov=42)
render(size=({WIDTH},{HEIGHT}), spp=8, frames=1, shutter=1, fps=10, exposure=0, ground=false, seed=7, threads=1, denoise=false)
"""
            name = pair + ("_split" if split else "_shared")
            proc, out = self.run_bob(script, name + ".png", cpu)
            self.assertEqual(proc.returncode, 0, f"{name}: {proc.stdout}\n{proc.stderr}")
            return out

        constant = {}
        for key in "AB":
            render(key * 2, False)
            constant[key] = read_png_rgba8(render(key * 2, True))[2]
        for pair in ("AB", "BA", "AC", "CA"):
            with self.subTest(order=pair):
                reference = render(pair, True)
                self.assert_same_pixels(render(pair, False), reference)
                if "C" not in pair:
                    for pixels in constant.values():
                        self.assertNotEqual(read_png_rgba8(reference)[2], pixels)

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
