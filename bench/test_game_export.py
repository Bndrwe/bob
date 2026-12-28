"""Game-ready export tests: auto box UVs, MikkTSpace tangents, and LOD0/1/2 for GLB & USDZ."""
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest
import zipfile

from check_glb import check as check_glb

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
CASE_187 = Path(__file__).resolve().parent / "cases" / "187_game_export.pipe"


def parse_glb(raw):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen = struct.unpack_from("<I", raw, off)[0]
    bin_ = raw[off + 8:off + 8 + blen]
    return doc, bin_


def read_accessor(doc, bin_, idx):
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    comp = {5121: (1, "B"), 5123: (2, "H"), 5125: (4, "I"), 5126: (4, "f")}[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    vals = struct.unpack_from(f"<{acc['count'] * ncomp}{comp[1]}", bin_, start)
    if ncomp == 1:
        return list(vals)
    return [vals[i:i + ncomp] for i in range(0, len(vals), ncomp)]


def usd_numbers(s):
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)]


def usd_rows(xs, n):
    assert len(xs) % n == 0, (len(xs), n)
    return [tuple(xs[i:i + n]) for i in range(0, len(xs), n)]


class GameExportTests(unittest.TestCase):
    def run_bob(self, *args, script=None):
        return subprocess.run(
            [BOB, *args],
            input=script,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def inspect_watertight(self, path):
        res = self.run_bob("inspect", "--json", str(path))
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = json.loads(res.stdout)
        self.assertTrue(doc["ok"])
        self.assertGreater(len(doc["parts"]), 0)
        for name, info in doc["parts"].items():
            self.assertTrue(info["watertight"], f"{path.name} part {name} not watertight: {info}")
        return doc["parts"]

    def assert_glb_game_ready(self, path, expect_uv=True, expect_tan=True, check_uv_unit=False):
        errs, _ = check_glb(str(path))
        self.assertEqual(errs, [], f"{path.name}: {errs}")
        doc, bin_ = parse_glb(path.read_bytes())
        total_tris = 0
        self.assertGreater(len(doc.get("meshes", [])), 0)
        for mi, mesh in enumerate(doc["meshes"]):
            for pr in mesh["primitives"]:
                attrs = pr["attributes"]
                pos = read_accessor(doc, bin_, attrs["POSITION"])
                nrm = read_accessor(doc, bin_, attrs["NORMAL"])
                idx = read_accessor(doc, bin_, pr["indices"])
                total_tris += len(idx) // 3
                nv = len(pos)
                self.assertEqual(len(nrm), nv)
                if expect_uv:
                    self.assertIn("TEXCOORD_0", attrs, f"mesh {mi} missing TEXCOORD_0")
                    uv_acc = doc["accessors"][attrs["TEXCOORD_0"]]
                    self.assertEqual((uv_acc["componentType"], uv_acc["type"]), (5126, "VEC2"))
                    uvs = read_accessor(doc, bin_, attrs["TEXCOORD_0"])
                    self.assertEqual(len(uvs), nv)
                    for u, v in uvs:
                        self.assertTrue(math.isfinite(u) and math.isfinite(v))
                        if check_uv_unit:
                            self.assertGreaterEqual(u, -1e-5)
                            self.assertLessEqual(u, 1.0 + 1e-5)
                            self.assertGreaterEqual(v, -1e-5)
                            self.assertLessEqual(v, 1.0 + 1e-5)
                if expect_tan:
                    self.assertIn("TANGENT", attrs, f"mesh {mi} missing TANGENT")
                    t_acc = doc["accessors"][attrs["TANGENT"]]
                    t_bv = doc["bufferViews"][t_acc["bufferView"]]
                    self.assertEqual((t_acc["componentType"], t_acc["type"], t_bv.get("target")), (5126, "VEC4", 34962))
                    tans = read_accessor(doc, bin_, attrs["TANGENT"])
                    self.assertEqual(len(tans), nv)
                    for (nx, ny, nz), (tx, ty, tz, tw) in zip(nrm, tans):
                        tlen = math.sqrt(tx * tx + ty * ty + tz * tz)
                        self.assertGreaterEqual(tlen, 0.999)
                        self.assertLessEqual(tlen, 1.001)
                        dot_nt = nx * tx + ny * ty + nz * tz
                        self.assertLess(abs(dot_nt), 1e-3, f"mesh {mi} |dot(N,T)|={abs(dot_nt)}")
                        self.assertIn(tw, (-1.0, 1.0))
                else:
                    self.assertNotIn("TANGENT", attrs)
        return total_tris, doc

    def assert_usdz_game_ready(self, path, expect_uv=True, expect_tan=True, check_uv_unit=False):
        raw = path.read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            self.assertIsNone(zf.testzip())
            info, = zf.infolist()
            self.assertEqual((info.filename, info.compress_type), ("model.usda", zipfile.ZIP_STORED))
            text_bytes = zf.read(info)
        self.assertEqual(raw.index(text_bytes) % 64, 0, f"{path.name} not 64B aligned")
        text = text_bytes.decode("utf-8")
        self.assertTrue(text.startswith("#usda 1.0\n"))
        self.assertEqual((text.count("{"), text.count("[")), (text.count("}"), text.count("]")))
        meshes = re.split(r'\ndef Mesh "', text)[1:]
        self.assertGreater(len(meshes), 0)
        total_tris = 0
        for mi, part in enumerate(meshes):
            pts = usd_rows(usd_numbers(re.search(r"point3f\[\] points=\[([^\]]*)\]", part)[1]), 3)
            nrms = usd_rows(usd_numbers(re.search(r"normal3f\[\] normals=\[([^\]]*)\]", part)[1]), 3)
            fvc = usd_numbers(re.search(r"int\[\] faceVertexCounts=\[([^\]]*)\]", part)[1])
            total_tris += len(fvc)
            nv = len(pts)
            self.assertEqual(len(nrms), nv)
            if expect_uv:
                m_st = re.search(r'texCoord2f\[\] primvars:st=\[([^\]]*)\]\(interpolation="vertex"\)', part)
                self.assertIsNotNone(m_st, f"USD mesh {mi} missing primvars:st")
                uvs = usd_rows(usd_numbers(m_st[1]), 2)
                self.assertEqual(len(uvs), nv)
                for u, v in uvs:
                    self.assertTrue(math.isfinite(u) and math.isfinite(v))
                    if check_uv_unit:
                        self.assertGreaterEqual(u, -1e-5)
                        self.assertLessEqual(u, 1.0 + 1e-5)
                        self.assertGreaterEqual(v, -1e-5)
                        self.assertLessEqual(v, 1.0 + 1e-5)
            if expect_tan:
                m_tan = re.search(r'float4\[\] primvars:tangent=\[([^\]]*)\]\(interpolation="vertex"\)', part)
                self.assertIsNotNone(m_tan, f"USD mesh {mi} missing primvars:tangent")
                tans = usd_rows(usd_numbers(m_tan[1]), 4)
                self.assertEqual(len(tans), nv)
                for (nx, ny, nz), (tx, ty, tz, tw) in zip(nrms, tans):
                    tlen = math.sqrt(tx * tx + ty * ty + tz * tz)
                    self.assertGreaterEqual(tlen, 0.999)
                    self.assertLessEqual(tlen, 1.001)
                    dot_nt = nx * tx + ny * ty + nz * tz
                    self.assertLess(abs(dot_nt), 1e-3, f"USD mesh {mi} |dot(N,T)|={abs(dot_nt)}")
                    self.assertIn(tw, (-1.0, 1.0))
            else:
                self.assertNotIn("primvars:tangent", part)
        return total_tris

    def test_glb_auto_uv_and_tangents_without_unwrap(self):
        script = "b = box(2, 1, 0.5)\ns = sphere(0.6, segs=32, rings=16, at=(2, 0, 0))\n"
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            plain = tmp / "plain.glb"
            auto_uv = tmp / "autouv.glb"
            tan = tmp / "tan.glb"
            for flags, out in (([], plain), (["--auto-uv"], auto_uv), (["--tangents"], tan)):
                res = self.run_bob("eval", "--scene", *flags, "--out", str(out), "-", script=script)
                self.assertEqual(res.returncode, 0, res.stderr)
            self.assert_glb_game_ready(plain, expect_uv=False, expect_tan=False)
            self.assert_glb_game_ready(auto_uv, expect_uv=True, expect_tan=False, check_uv_unit=True)
            self.assert_glb_game_ready(tan, expect_uv=True, expect_tan=True, check_uv_unit=True)

    def test_usdz_and_usda_st_and_tangent(self):
        script = "b = box(2, 1, 0.5)\ns = sphere(0.6, segs=32, rings=16, at=(2, 0, 0))\n"
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            usdz = tmp / "out.usdz"
            usda = tmp / "out.usda"
            res = self.run_bob("eval", "--scene", "--tangents", "--out", str(usdz), "--out", str(usda), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assert_usdz_game_ready(usdz, expect_uv=True, expect_tan=True, check_uv_unit=True)
            usda_text = usda.read_text()
            self.assertIn('texCoord2f[] primvars:st=[', usda_text)
            self.assertIn('float4[] primvars:tangent=[', usda_text)

    def test_lods_glb_and_usdz_default_ratios(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out_glb = tmp / "asset.glb"
            out_usdz = tmp / "asset.usdz"
            res = self.run_bob(
                "eval", "--scene", "--json", "--tangents", "--lods",
                "--out", str(out_glb), "--out", str(out_usdz), str(CASE_187),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            report = json.loads(res.stdout)
            self.assertTrue(report["ok"])
            expected = [
                tmp / "asset.glb", tmp / "asset_lod1.glb", tmp / "asset_lod2.glb",
                tmp / "asset.usdz", tmp / "asset_lod1.usdz", tmp / "asset_lod2.usdz",
            ]
            for p in expected:
                self.assertIn(str(p), report["written"])
                self.assertTrue(p.is_file(), f"missing {p}")

            glb_tris = []
            for p in expected[:3]:
                tris, _ = self.assert_glb_game_ready(p, expect_uv=True, expect_tan=True)
                self.inspect_watertight(p)
                glb_tris.append(tris)
            usd_tris = [self.assert_usdz_game_ready(p, expect_uv=True, expect_tan=True) for p in expected[3:]]

            self.assertEqual(glb_tris, usd_tris)
            t0, t1, t2 = glb_tris
            self.assertGreater(t0, t1)
            self.assertGreater(t1, t2)
            self.assertGreater(t1 / t0, 0.42)
            self.assertLess(t1 / t0, 0.58)
            self.assertGreater(t2 / t0, 0.18)
            self.assertLess(t2 / t0, 0.33)

    def test_custom_lod_ratios_and_validation(self):
        script = "s = sphere(1, segs=48, rings=24)\n"
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = tmp / "orb.glb"
            res = self.run_bob("eval", "--tangents", "--lod-ratios", "0.6,0.3", "--out", str(out), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr)
            t0, _ = self.assert_glb_game_ready(out, expect_uv=True, expect_tan=True, check_uv_unit=True)
            t1, _ = self.assert_glb_game_ready(tmp / "orb_lod1.glb", expect_uv=True, expect_tan=True, check_uv_unit=True)
            t2, _ = self.assert_glb_game_ready(tmp / "orb_lod2.glb", expect_uv=True, expect_tan=True, check_uv_unit=True)
            for p in (out, tmp / "orb_lod1.glb", tmp / "orb_lod2.glb"):
                self.inspect_watertight(p)
            self.assertGreater(t1 / t0, 0.52)
            self.assertLess(t1 / t0, 0.68)
            self.assertGreater(t2 / t0, 0.22)
            self.assertLess(t2 / t0, 0.38)

            for bad in ("0", "1", "-0.5", "1.2", "abc", "0.5,", ",0.5"):
                err = self.run_bob("eval", "--lod-ratios", bad, "--out", str(tmp / "x.glb"), "-", script=script)
                self.assertEqual(err.returncode, 1, f"expected failure for --lod-ratios {bad}")

    def test_lods_skip_glb_instances(self):
        script = "_s = sphere(0.5, segs=32, rings=16)\ninst(_s, at=[(0,0,0),(2,0,0)])\n"
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = tmp / "inst.glb"
            res = self.run_bob("eval", "--scene", "--tangents", "--lods", "--out", str(out), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr)
            t0, _ = self.assert_glb_game_ready(out)
            t1, _ = self.assert_glb_game_ready(tmp / "inst_lod1.glb")
            t2, _ = self.assert_glb_game_ready(tmp / "inst_lod2.glb")
            # LOD0 shares 1 instanced mesh, while LOD1/2 export each decimated part (or fewer tris per part).
            # Check per-part triangles strictly reduced.
            self.assertLess(t1, t0 * 2 * 0.6)
            self.assertLess(t2, t1 * 0.6)
            for p in (out, tmp / "inst_lod1.glb", tmp / "inst_lod2.glb"):
                self.inspect_watertight(p)


if __name__ == "__main__":
    unittest.main()
