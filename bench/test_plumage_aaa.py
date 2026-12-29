"""Plumage & Fur AAA regression suite: coat() normal_transfer + root_ao, shell_fur(), and compact GLB budgets.

Verifies:
1. `coat(..., normal_transfer=0.9, root_ao=0.8)` transfers normals toward host (`NORMAL`) and writes
   root-to-tip AO gradient into `COLOR_0.A` (`check_glb == 0`).
2. `shell_fur()` keeps host visible, extrudes N concentric shells with `MAX_SHELL_TRIS = 120_000` cap,
   writes Inner AO (`0.22..1.0`) in `COLOR_0.A`, valid UVs in `[0, 1]^2`, `alphaMode=MASK` + `doubleSided=True`,
   and `check_glb == 0`.
3. Compact GLB budgets: `rooster_compact.glb <= 1.25 MB`, `hen_compact.glb <= 1.1 MB`,
   `chick_compact.glb <= 850 KB`, all with `check_glb == 0`.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()

AVIAN_PARTS = (
    "body", "wings", "tail", "leg_core", "leg_scutes", "leg_lips", "leg_creases", "leg_claws",
    "head_eyes", "head_eyelids", "head_beak", "head_comb_wattles",
    "plumage_body", "plumage_neck_head", "plumage_wings", "plumage_tail",
)


def parse_glb(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen + 8
    return doc, raw[bin_off:]


def read_accessor(doc, bin_data, acc_idx):
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    ctype = acc["componentType"]
    atype = acc["type"]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
    fmt_c = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}[ctype]
    csize = struct.calcsize(fmt_c)
    stride = bv.get("byteStride", ncomp * csize)
    out = []
    for i in range(cnt):
        vals = struct.unpack_from("<" + fmt_c * ncomp, bin_data, off + i * stride)
        out.append(vals)
    return out


class PlumageAAATests(unittest.TestCase):
    def run_bob(self, *args, script=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=ROOT,
            timeout=180,
        )

    def test_coat_normal_transfer_and_root_ao(self):
        # Single-instance coat exports baked NORMAL & COLOR_0 directly; compare normal_transfer=0 vs 1.
        def export_attrs(nt, rao):
            script = (
                "_h = sphere(0.5, segs=24, rings=12)\n"
                "_c = plane(0.12, 0.24) | rot(90, 0, 0)\n"
                f"out = _h | coat(_c, count=1, tilt=0.9, jitter=0, seed=5, normal_transfer={nt}, root_ao={rao})\n"
            )
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / "coat.glb"
                r = self.run_bob("eval", "--out", str(glb), "-", script=script)
                self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
                errs, _ = check_glb(str(glb))
                self.assertEqual(errs, [], f"check_glb errors: {errs}")
                doc, bdata = parse_glb(glb.read_bytes())
                prim = doc["meshes"][0]["primitives"][0]["attributes"]
                nrms = read_accessor(doc, bdata, prim["NORMAL"])
                cols = read_accessor(doc, bdata, prim["COLOR_0"]) if "COLOR_0" in prim else []
                return nrms, cols

        n0, c0 = export_attrs(0.0, 0.0)
        n1, c1 = export_attrs(1.0, 0.8)
        self.assertEqual(c0, [], "root_ao=0 & normal_transfer=0 should not add COLOR_0")
        self.assertGreater(len(c1), 0, "root_ao=0.8 must emit COLOR_0")
        alphas = [c[3] for c in c1]
        self.assertLess(min(alphas), 140, f"expected dark root AO (<140), got {alphas}")
        self.assertGreater(max(alphas), 240, f"expected bright tip AO (>240), got {alphas}")
        # Transferred normals must differ meaningfully from untransferred card normals.
        dot_avg = sum(a[0]*b[0] + a[1]*b[1] + a[2]*b[2] for a, b in zip(n0, n1)) / len(n0)
        self.assertLess(abs(dot_avg), 0.99, f"normal_transfer=1.0 did not rotate normals (dot={dot_avg})")

    def test_shell_fur_geometry_uv_ao_and_tri_cap(self):
        script = (
            "host = sphere(0.25, segs=16, rings=10) | mat(color=(0.95, 0.80, 0.40))\n"
            "fuzz = host | shell_fur(shells=8, height=0.025, droop=0.012, density=140, seed=7)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "shell_fur.glb"
            r = self.run_bob("eval", "--scene", "--full", "--json", "--out", str(glb), "-", script=script)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            self.assertIn("host", rep["parts"], "shell_fur must keep host visible without --scene")
            self.assertIn("fuzz", rep["parts"])
            self.assertEqual(rep["parts"]["fuzz"]["tris"], rep["parts"]["host"]["tris"] * 8)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"check_glb errors: {errs}")
            doc, bdata = parse_glb(glb.read_bytes())
            fuzz_node = next(n for n in doc["nodes"] if n.get("name") == "fuzz")
            prim = doc["meshes"][fuzz_node["mesh"]]["primitives"][0]
            attrs = prim["attributes"]
            self.assertIn("NORMAL", attrs)
            self.assertIn("TEXCOORD_0", attrs)
            self.assertIn("COLOR_0", attrs)
            uvs = read_accessor(doc, bdata, attrs["TEXCOORD_0"])
            self.assertTrue(all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in uvs), "UVs out of [0,1]")
            cols = read_accessor(doc, bdata, attrs["COLOR_0"])
            alphas = [c[3] for c in cols]
            self.assertLess(min(alphas), 165, f"inner shell AO must be shaded (<165), got {min(alphas)}")
            self.assertGreater(max(alphas), 245, f"outer shell AO must be bright (>245), got {max(alphas)}")
            mat = doc["materials"][prim["material"]]
            self.assertEqual(mat.get("alphaMode"), "MASK")
            self.assertTrue(mat.get("doubleSided"))

        # Verify MAX_SHELL_TRIS = 120_000 cap on dense host.
        cap_script = (
            "_h = sphere(0.5, segs=120, rings=80)\n"
            "capped = _h | shell_fur(shells=16, height=0.02, droop=0.005, density=120, seed=1)\n"
        )
        rc = self.run_bob("eval", "--full", "--json", "-", script=cap_script)
        self.assertEqual(rc.returncode, 0, rc.stderr or rc.stdout)
        crep = json.loads(rc.stdout)
        self.assertLessEqual(crep["parts"]["capped"]["tris"], 120_000)

        # Invalid args must fail cleanly.
        rbad = self.run_bob("eval", "--json", "-", script="_h = sphere(0.2)\nx = _h | shell_fur(shells=0)\n")
        self.assertNotEqual(rbad.returncode, 0)

    def test_avian_compact_glb_size_budgets(self):
        cases = (
            ("rooster_compact.glb", 1.0, "rooster", 1_250_000),
            ("hen_compact.glb", 1.0, "hen", 1_100_000),
            ("chick_compact.glb", 0.0, "hen", 850_000),
        )
        for fname, age, sex, max_bytes in cases:
            script = (
                'include("stdlib/fauna_aaa.pipe")\n'
                f'_b = avian_base(age={age}, sex="{sex}", seed=11)\n'
                + "\n".join(f"{name} = _b[{idx}]" for idx, name in enumerate(AVIAN_PARTS))
                + "\n"
            )
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / fname
                r = self.run_bob("eval", "--scene", "--compact", "--out", str(glb), "-", script=script)
                self.assertEqual(r.returncode, 0, f"{fname}: {r.stderr or r.stdout}")
                errs, _ = check_glb(str(glb))
                self.assertEqual(errs, [], f"{fname}: check_glb errors: {errs}")
                sz = glb.stat().st_size
                self.assertLessEqual(sz, max_bytes, f"{fname}: {sz} B > {max_bytes} B budget")


if __name__ == "__main__":
    unittest.main()
