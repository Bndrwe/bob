"""Procedural PBR texture baker tests: 5 kinds, GLB/USDZ maps, render diffs, determinism, validation & speed."""
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest
import zipfile
import zlib

from check_glb import check as check_glb

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
CASE_195 = Path(__file__).resolve().parent / "cases" / "195_pbr_texgen.pipe"
KINDS = ("scales", "fibers", "pores", "iris", "gradient")


def parse_glb(raw):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen = struct.unpack_from("<I", raw, off)[0]
    bin_ = raw[off + 8:off + 8 + blen]
    return doc, bin_


def png_dims(data):
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "not a PNG"
    w, h = struct.unpack_from(">II", data, 16)
    return w, h


def make_solid_png(w, h, rgb):
    rows = bytearray()
    row = bytes(rgb) * w
    for _ in range(h):
        rows.append(0)
        rows.extend(row)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


class TexgenTests(unittest.TestCase):
    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [BOB, *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd,
            timeout=120,
        )

    def test_five_kinds_glb_and_usdz(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out_glb = tmp / "tex.glb"
            out_usdz = tmp / "tex.usdz"
            res = self.run_bob(
                "eval", "--scene", "--json",
                "--out", str(out_glb), "--out", str(out_usdz),
                str(CASE_195),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            rep = json.loads(res.stdout)
            self.assertTrue(rep["ok"])
            self.assertEqual(len(rep["parts"]), 5)
            for pname, info in rep["parts"].items():
                self.assertTrue(info["watertight"], f"{pname} not watertight: {info}")

            # GLB validation: 0 errors + baseColor, metallicRoughness, normal PNGs for all 5 materials.
            errs, _ = check_glb(str(out_glb))
            self.assertEqual(errs, [], f"GLB errors: {errs}")
            doc, bin_ = parse_glb(out_glb.read_bytes())
            self.assertEqual(len(doc["materials"]), 5)
            self.assertGreaterEqual(len(doc.get("images", [])), 15)
            for mat in doc["materials"]:
                pbr = mat["pbrMetallicRoughness"]
                self.assertIn("baseColorTexture", pbr)
                self.assertIn("metallicRoughnessTexture", pbr)
                self.assertIn("normalTexture", mat)
            for img in doc["images"]:
                self.assertEqual(img["mimeType"], "image/png")
                bv = doc["bufferViews"][img["bufferView"]]
                png_bytes = bin_[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
                self.assertEqual(png_dims(png_bytes), (256, 256))

            # USDZ validation: valid zip, 64B alignment for every file, UsdPrimvarReader_float2 + UsdUVTexture + PNGs.
            raw = out_usdz.read_bytes()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                self.assertIsNone(zf.testzip())
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "model.usda")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                tex_files = [i for i in infos[1:] if i.filename.startswith("tex_") and i.filename.endswith(".png")]
                self.assertEqual(len(tex_files), 15)
                for info in infos:
                    self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                    payload = zf.read(info)
                    self.assertEqual(raw.index(payload) % 64, 0, f"{info.filename} not 64B aligned")
                    if info.filename.endswith(".png"):
                        self.assertEqual(png_dims(payload), (256, 256))
                usda = zf.read(infos[0]).decode("utf-8")
            self.assertTrue(usda.startswith("#usda 1.0\n"))
            self.assertEqual((usda.count("{"), usda.count("[")), (usda.count("}"), usda.count("]")))
            self.assertIn("UsdPrimvarReader_float2", usda)
            self.assertEqual(usda.count('"UsdUVTexture"'), 15)
            self.assertEqual(usda.count("inputs:diffuseColor.connect="), 5)
            self.assertEqual(usda.count("inputs:roughness.connect="), 5)
            self.assertEqual(usda.count("inputs:normal.connect="), 5)
            for tf in tex_files:
                self.assertIn(f"@{tf.filename}@", usda)

    def test_render_differs_by_kind_and_seed_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            renders = {}
            for kind in KINDS:
                script = (
                    f'p = sphere(0.8, segs=24, rings=12) | pbr_tex("{kind}", res=64, scale=6, seed=7)\n'
                    'camera((0, -2.6, 0.5), (0, 0, 0), fov=36)\n'
                    'light("area", at=(-1.5, -2, 2.5), look=(0, 0, 0), size=2, power=140)\n'
                    'render(size=(96, 72), spp=4, denoise=false)\n'
                )
                out = tmp / f"{kind}.png"
                res = self.run_bob("eval", "--render", str(out), "-", script=script)
                self.assertEqual(res.returncode, 0, res.stderr)
                renders[kind] = out.read_bytes()
            # All 5 kinds produce visually distinct renders.
            self.assertEqual(len(set(renders.values())), 5)

            # Different seed changes output; same seed is byte-identical across runs.
            def run_seed(seed, tag):
                script = (
                    f'p = sphere(0.8, segs=24, rings=12) | pbr_tex("scales", res=64, scale=6, seed={seed})\n'
                    'camera((0, -2.6, 0.5), (0, 0, 0), fov=36)\n'
                    'light("area", at=(-1.5, -2, 2.5), look=(0, 0, 0), size=2, power=140)\n'
                    'render(size=(96, 72), spp=4, denoise=false)\n'
                )
                g = tmp / f"s_{tag}.glb"
                u = tmp / f"s_{tag}.usdz"
                r = tmp / f"s_{tag}.png"
                res = self.run_bob("eval", "--out", str(g), "--out", str(u), "--render", str(r), "-", script=script)
                self.assertEqual(res.returncode, 0, res.stderr)
                return g.read_bytes(), u.read_bytes(), r.read_bytes()

            g1, u1, r1 = run_seed(11, "a")
            g2, u2, r2 = run_seed(11, "b")
            g3, u3, r3 = run_seed(99, "c")
            self.assertEqual(g1, g2)
            self.assertEqual(u1, u2)
            self.assertEqual(r1, r2)
            self.assertNotEqual(g1, g3)
            self.assertNotEqual(u1, u3)
            self.assertNotEqual(r1, r3)

    def test_iris_default_roughness_and_disk_texture_coexistence(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "disk.png").write_bytes(make_solid_png(16, 16, (210, 40, 30)))
            script = (
                'a = box(1, 1, 1, at=(-1.2, 0, 0)) | unwrap() | mat(texture="disk.png")\n'
                'b = sphere(0.5, segs=24, rings=12, at=(0, 0, 0.5)) | pbr_tex("iris", res=64)\n'
                'c = box(1, 1, 1, at=(1.2, 0, 0)) | unwrap() | mat(texture="disk.png")\n'
                'camera((0, -4, 1.5), (0, 0, 0.3), fov=36)\n'
                'render(size=(64, 48), spp=2, denoise=false)\n'
            )
            g = tmp / "mix.glb"
            u = tmp / "mix.usdz"
            r = tmp / "mix.png"
            res = self.run_bob("eval", "--scene", "--out", str(g), "--out", str(u), "--render", str(r), "-", script=script, cwd=tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            errs, _ = check_glb(str(g))
            self.assertEqual(errs, [], errs)
            self.assertTrue(r.is_file() and r.read_bytes().startswith(b"\x89PNG"))
            # Verify iris default roughness is 0.02 in USDA metadata when exported standalone to .usda.
            usda = tmp / "iris.usda"
            res2 = self.run_bob("eval", "--out", str(usda), "-", script='p = box(1) | pbr_tex("iris", res=32)\n')
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("float inputs:roughness=0.02", usda.read_text())

    def test_invalid_args_rejected(self):
        bad_scripts = [
            'p = box(1) | pbr_tex("unknown")',
            'p = box(1) | pbr_tex("scales", res=8)',
            'p = box(1) | pbr_tex("scales", res=2048)',
            'p = box(1) | pbr_tex("scales", res=64.5)',
            'p = box(1) | pbr_tex("scales", scale=0)',
            'p = box(1) | pbr_tex("scales", scale=-2)',
            'p = box(1) | pbr_tex("scales", roughness=-0.1)',
            'p = box(1) | pbr_tex("scales", roughness=1.5)',
            'p = box(1) | pbr_tex("scales", bump=-0.2)',
            'p = box(1) | pbr_tex(123)',
        ]
        for s in bad_scripts:
            res = self.run_bob("eval", "-", script=s + "\n")
            self.assertEqual(res.returncode, 1, f"expected failure for: {s}\nstdout={res.stdout}\nstderr={res.stderr}")

    def test_bake_256_performance(self):
        # Measure net bake time for 256x256 (eval_ms with pbr_tex minus plain unwrapped box baseline).
        base_s = 'p = box(1) | unwrap()\n'
        pbr_s = 'p = box(1) | unwrap() | pbr_tex("scales", res=256, scale=8, seed=1)\n'
        # Warm up binary cache once.
        self.run_bob("eval", "--full", "-", script=base_s)
        t_base = json.loads(self.run_bob("eval", "--full", "-", script=base_s).stdout)["eval_ms"]
        times = []
        for _ in range(3):
            res = self.run_bob("eval", "--full", "-", script=pbr_s)
            self.assertEqual(res.returncode, 0, res.stderr)
            times.append(json.loads(res.stdout)["eval_ms"])
        bake_ms = max(0.0, min(times) - t_base)
        self.assertLess(bake_ms, 50.0, f"256x256 bake took {bake_ms:.1f} ms (>= 50 ms)")


if __name__ == "__main__":
    unittest.main()
