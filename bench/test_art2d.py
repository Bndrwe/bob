#!/usr/bin/env python3
"""End-to-end verification suite for Onda 5.1: 2D art -> 3D (heightfield + from_silhouette)."""
import json
import math
import os
import shutil
import struct
import subprocess
import time
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
WORK = Path("/tmp/bob-runs/onda-5-1/test-suite")


def make_png(w: int, h: int, color_type: int, rows: list[bytes], bit_depth: int = 8,
             plte: bytes = b"", trns: bytes = b"", interlace: int = 0, filter_byte: int = 0) -> bytes:
    raw = b"".join(bytes([filter_byte]) + r for r in rows)
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace)
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr)]
    if plte:
        parts.append(chunk(b"PLTE", plte))
    if trns:
        parts.append(chunk(b"tRNS", trns))
    parts.append(chunk(b"IDAT", zlib.compress(raw, 6)))
    parts.append(chunk(b"IEND", b""))
    return b"".join(parts)


def run_bob(script: str, *extra, cwd=WORK, expect_ok=True):
    cmd = [str(BOB), "eval", "--json", *extra, "-"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, input=script, text=True, capture_output=True, cwd=cwd, timeout=60)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if expect_ok:
        assert p.returncode == 0, f"bob failed ({p.returncode}): {p.stdout}\n{p.stderr}"
        data = json.loads(p.stdout)
        assert data.get("ok") is True, f"bob not ok: {data}"
        return data, wall_ms
    assert p.returncode != 0, f"expected failure, got ok: {p.stdout}"
    return p.stdout + p.stderr, wall_ms


class Art2DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True, exist_ok=True)
        cls.outside = WORK.parent / "outside_secret.png"
        # Copy committed fixtures into WORK/bench/fixtures
        fix_dst = WORK / "bench" / "fixtures"
        fix_dst.mkdir(parents=True, exist_ok=True)
        for name in ("art_height.png", "art_front.png", "art_side.png"):
            src = ROOT / "bench" / "fixtures" / name
            assert src.is_file(), f"missing fixture {src}"
            assert src.stat().st_size < 1024, f"fixture {name} >= 1 KB ({src.stat().st_size} B)"
            shutil.copy2(src, fix_dst / name)

        # Synthetic PNG variants for format coverage
        # 1. 16-bit grayscale ramp (type 0, 16-bit)
        rows16 = [b"".join(struct.pack(">H", int(x / 15 * 65535)) for x in range(16)) for _ in range(16)]
        (WORK / "gray16.png").write_bytes(make_png(16, 16, 0, rows16, bit_depth=16))

        # 2. RGB opaque silhouette (type 2, 8-bit): white bg, dark circle in center
        rows_rgb = []
        for y in range(32):
            row = bytearray()
            for x in range(32):
                d2 = (x - 15.5) ** 2 + (y - 15.5) ** 2
                row += bytes((30, 50, 180) if d2 <= 10.0 ** 2 else (245, 245, 245))
            rows_rgb.append(bytes(row))
        (WORK / "opaque_rgb.png").write_bytes(make_png(32, 32, 2, rows_rgb))

        # 3. Palette indexed PNG with tRNS alpha (type 3, 8-bit)
        plte = bytes([0, 0, 0, 220, 120, 60])
        trns = bytes([0, 255])
        rows_pal = []
        for y in range(24):
            row = bytearray()
            for x in range(24):
                row.append(1 if abs(x - 11.5) <= 6.5 and abs(y - 11.5) <= 8.5 else 0)
            rows_pal.append(bytes(row))
        (WORK / "pal_trns.png").write_bytes(make_png(24, 24, 3, rows_pal, plte=plte, trns=trns))

        # 4. Gray+Alpha PNG (type 4, 8-bit)
        rows_ga = []
        for y in range(24):
            row = bytearray()
            for x in range(24):
                inside = (x - 11.5) ** 2 + (y - 11.5) ** 2 <= 8.0 ** 2
                row += bytes((200, 255) if inside else (0, 0))
            rows_ga.append(bytes(row))
        (WORK / "gray_alpha.png").write_bytes(make_png(24, 24, 4, rows_ga))

        # 5. Outside PNG + symlink escape
        cls.outside.write_bytes((fix_dst / "art_height.png").read_bytes())
        cls.symlink_path = WORK / "escape.png"
        cls.symlink_path.symlink_to(cls.outside)

        # 6. Oversized dimension PNG (1025x4)
        rows_wide = [bytes([128] * 1025) for _ in range(4)]
        (WORK / "too_wide.png").write_bytes(make_png(1025, 4, 0, rows_wide))

        # 7. Oversized > 4 MB file
        (WORK / "too_big.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * (4 * 1024 * 1024 + 64))

        # 8. Corrupt PNGs (bad magic, bad adler, interlaced, bad filter)
        (WORK / "bad_magic.png").write_bytes(b"NOT_A_PNG_DATA_1234567890" * 4)
        good = bytearray((WORK / "gray16.png").read_bytes())
        # Flip last byte of IDAT payload (Adler32 checksum) before IEND (12 bytes) and IDAT CRC (4 bytes)
        good[-17] ^= 0xFF
        (WORK / "bad_adler.png").write_bytes(bytes(good))
        (WORK / "interlaced.png").write_bytes(make_png(8, 8, 0, [bytes(8)] * 8, interlace=1))
        (WORK / "bad_filter.png").write_bytes(make_png(8, 8, 0, [bytes(8)] * 8, filter_byte=7))

    @classmethod
    def tearDownClass(cls):
        if WORK.exists():
            shutil.rmtree(WORK)
        if cls.outside.exists():
            cls.outside.unlink()

    def _assert_wt(self, data, names):
        for name in names:
            p = data["parts"][name]
            self.assertTrue(p["watertight"], f"{name} not watertight: {p}")
            self.assertEqual(p.get("boundary_edges", 0), 0, f"{name} boundary_edges")
            self.assertEqual(p.get("non_manifold_edges", 0), 0, f"{name} non_manifold_edges")
            self.assertGreater(p["volume"], 0.0, f"{name} volume must be > 0")

    def test_01_heightfield_and_uvs(self):
        glb_out = WORK / "hf.glb"
        script = """
hf = heightfield("bench/fixtures/art_height.png", w=2.0, d=1.5, h=0.5, base=0.1, res=64)
"""
        data, _ = run_bob(script, "--out", str(glb_out))
        self._assert_wt(data, ["hf"])
        p = data["parts"]["hf"]
        self.assertAlmostEqual(p["bbox_min"][0], -1.0, places=3)
        self.assertAlmostEqual(p["bbox_max"][0], 1.0, places=3)
        self.assertAlmostEqual(p["bbox_min"][1], -0.75, places=3)
        self.assertAlmostEqual(p["bbox_max"][1], 0.75, places=3)
        self.assertAlmostEqual(p["bbox_min"][2], 0.0, places=4)
        self.assertGreater(p["bbox_max"][2], 0.45)
        self.assertLessEqual(p["bbox_max"][2], 0.601)
        self.assertLess(data["elapsed_ms"], 50.0, f"heightfield res=64 too slow: {data['elapsed_ms']} ms")

        # Verify exported GLB has TEXCOORD_0 UVs strictly in [0, 1] spanning full unit square
        raw = glb_out.read_bytes()
        self.assertEqual(raw[:4], b"glTF")
        jlen, jtype = struct.unpack_from("<II", raw, 12)
        self.assertEqual(jtype, 0x4E4F534A)
        gltf = json.loads(raw[20:20 + jlen].decode("utf-8"))
        boff = 20 + jlen
        blen, btype = struct.unpack_from("<II", raw, boff)
        self.assertEqual(btype, 0x004E4942)
        bin_chunk = raw[boff + 8:boff + 8 + blen]
        prim = gltf["meshes"][0]["primitives"][0]
        self.assertIn("TEXCOORD_0", prim["attributes"], "expected TEXCOORD_0 UVs in GLB export")
        acc = gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        self.assertGreater(count, 1000)
        umin, umax, vmin, vmax = 1e9, -1e9, 1e9, -1e9
        for i in range(count):
            u, v = struct.unpack_from("<ff", bin_chunk, off + i * 8)
            self.assertGreaterEqual(u, -1e-5)
            self.assertLessEqual(u, 1.0 + 1e-5)
            self.assertGreaterEqual(v, -1e-5)
            self.assertLessEqual(v, 1.0 + 1e-5)
            umin, umax = min(umin, u), max(umax, u)
            vmin, vmax = min(vmin, v), max(vmax, v)
        self.assertAlmostEqual(umin, 0.0, places=3)
        self.assertAlmostEqual(umax, 1.0, places=3)
        self.assertAlmostEqual(vmin, 0.0, places=3)
        self.assertAlmostEqual(vmax, 1.0, places=3)

    def test_02_png_color_types_and_bit_depths(self):
        script = """
g16 = heightfield("gray16.png", w=1.0, d=1.0, h=0.4, base=0.1, res=16)
rgb = from_silhouette("opaque_rgb.png", h=1.0, depth=0.4, res=24, smooth_iters=2)
pal = from_silhouette("pal_trns.png", h=1.0, depth=0.35, res=24, smooth_iters=2)
ga  = from_silhouette("gray_alpha.png", h=1.0, depth=0.35, res=24, smooth_iters=2)
"""
        data, _ = run_bob(script)
        self._assert_wt(data, ["g16", "rgb", "pal", "ga"])
        self.assertAlmostEqual(data["parts"]["g16"]["bbox_max"][2], 0.5, places=2)
        for name in ("rgb", "pal", "ga"):
            self.assertAlmostEqual(data["parts"][name]["bbox_min"][2], 0.0, places=3)
            self.assertGreater(data["parts"][name]["bbox_max"][2], 0.85)

    def test_03_from_silhouette_1v_and_2v_perf(self):
        s1 = 'm1 = from_silhouette("bench/fixtures/art_front.png", h=2.0, depth=0.6, res=64, smooth_iters=3)\n'
        d1, _ = run_bob(s1)
        self._assert_wt(d1, ["m1"])
        p1 = d1["parts"]["m1"]
        self.assertAlmostEqual(p1["bbox_min"][2], 0.0, places=3)
        self.assertGreater(p1["bbox_max"][2], 1.8)
        self.assertLess(d1["elapsed_ms"], 50.0, f"from_silhouette 1v res=64 too slow: {d1['elapsed_ms']} ms")

        s2 = 'm2 = from_silhouette("bench/fixtures/art_front.png", side="bench/fixtures/art_side.png", h=2.0, depth=0.6, res=64, smooth_iters=3)\n'
        d2, _ = run_bob(s2)
        self._assert_wt(d2, ["m2"])
        p2 = d2["parts"]["m2"]
        self.assertAlmostEqual(p2["bbox_min"][2], 0.0, places=3)
        self.assertGreater(p2["bbox_max"][2], 1.8)
        self.assertLess(d2["elapsed_ms"], 50.0, f"from_silhouette 2v res=64 too slow: {d2['elapsed_ms']} ms")
        # 2-view visual hull must differ meaningfully from 1-view elliptical inflation
        self.assertNotAlmostEqual(p1["volume"], p2["volume"], places=2)

    def test_04_composition_displace_smooth_add_retopo_drape(self):
        script = """
hf = heightfield("bench/fixtures/art_height.png", w=1.2, d=1.2, h=0.3, base=0.1, res=24)
  | displace("noise", amp=0.015, scale=4.0, seed=1, octaves=2)
  | retopo(target_tris=900, smooth_iters=2)

sil = from_silhouette("bench/fixtures/art_front.png", side="bench/fixtures/art_side.png", h=1.0, depth=0.4, res=28, smooth_iters=2)
  | smooth_add(box(0.5, 0.5, 0.12, z0=0), 0.05)

_g = [[((x - 3.5) * 0.07, (y - 3.5) * 0.07, 0.55) for x in range(8)] for y in range(8)]
cloth = sheet(rows=_g, t=0.012) | drape(hf, steps=6, gravity=9.8, stiffness=0.8, margin=0.004)
"""
        data, _ = run_bob(script)
        self._assert_wt(data, ["hf", "sil", "cloth"])

    def test_05_security_and_validation_blocks(self):
        bad_scripts = [
            # Symlink escape outside workspace
            'x = heightfield("escape.png")\n',
            'x = from_silhouette("escape.png")\n',
            # Path traversal
            'x = heightfield("../outside_secret.png")\n',
            'x = from_silhouette("bench/fixtures/art_front.png", side="../outside_secret.png")\n',
            # Absolute path
            f'x = heightfield("{self.outside}")\n',
            # Backslash, colon, non-png
            'x = heightfield("bench\\\\fixtures\\\\art_height.png")\n',
            'x = heightfield("C:art_height.png")\n',
            'x = heightfield("bench/fixtures/art_height.jpg")\n',
            # > 4 MB file
            'x = heightfield("too_big.png")\n',
            # > 1024 px dimension
            'x = heightfield("too_wide.png")\n',
            # Corrupt PNGs
            'x = heightfield("bad_magic.png")\n',
            'x = heightfield("bad_adler.png")\n',
            'x = heightfield("interlaced.png")\n',
            'x = heightfield("bad_filter.png")\n',
            # Invalid parameter bounds
            'x = heightfield("bench/fixtures/art_height.png", w=0)\n',
            'x = heightfield("bench/fixtures/art_height.png", h=-0.1)\n',
            'x = heightfield("bench/fixtures/art_height.png", base=0)\n',
            'x = heightfield("bench/fixtures/art_height.png", res=1)\n',
            'x = heightfield("bench/fixtures/art_height.png", res=257)\n',
            'x = from_silhouette("bench/fixtures/art_front.png", res=7)\n',
            'x = from_silhouette("bench/fixtures/art_front.png", res=129)\n',
            'x = from_silhouette("bench/fixtures/art_front.png", smooth_iters=21)\n',
        ]
        for sc in bad_scripts:
            err, _ = run_bob(sc, expect_ok=False)
            self.assertTrue(len(err.strip()) > 0, f"expected error message for: {sc}")


if __name__ == "__main__":
    unittest.main()
