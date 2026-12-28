"""Tests for agnostic flow-oriented surface coverage operator coat()."""
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()
COAT_FIXTURE = ROOT / "bench/cases/196_organic_coat.pipe"


def run_bob(args, script=None, cwd=ROOT):
    return subprocess.run(
        [str(BOB), *args],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(cwd),
        timeout=60,
    )


def eval_json(script, extra=()):
    r = run_bob(["eval", "--full", "--json", *extra, "-"], script=script)
    if r.returncode != 0:
        raise AssertionError(f"bob failed ({r.returncode}): {r.stderr or r.stdout}")
    return json.loads(r.stdout)


def extract_glb_uvs(path):
    data = path.read_bytes()
    jlen = int.from_bytes(data[12:16], "little")
    gltf = json.loads(data[20:20 + jlen])
    uvs = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_idx = prim.get("attributes", {}).get("TEXCOORD_0")
            if acc_idx is None:
                continue
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            bin_off = 20 + jlen + 8 + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            for i in range(acc["count"]):
                u, v = struct.unpack_from("<ff", data, bin_off + i * 8)
                uvs.append((u, v))
    return uvs


class CoatTests(unittest.TestCase):
    def test_wt_host_visibility_and_material(self):
        script = (
            'host = sphere(0.4, segs=24, rings=12)\n'
            '_p = cone(0.02, 0.0, 0.06, segs=6) | mat("bronze", color="#c88a4b")\n'
            'cloak = host | coat(_p, count=80, seed=3)\n'
        )
        doc = eval_json(script)
        # Host stays visible without --scene.
        self.assertIn("host", doc["parts"])
        self.assertIn("cloak", doc["parts"])
        c = doc["parts"]["cloak"]
        self.assertTrue(c["watertight"])
        self.assertEqual(c["boundary_edges"], 0)
        self.assertEqual(c["non_manifold_edges"], 0)
        self.assertEqual(c["tris"], 80 * 10)
        self.assertEqual(c.get("material"), "bronze")

    def test_determinism_by_seed(self):
        with TemporaryDirectory() as tmp:
            p1, p2, p3 = Path(tmp) / "a.obj", Path(tmp) / "b.obj", Path(tmp) / "c.obj"
            base = (
                '_h = sphere(0.4, segs=20, rings=10)\n'
                '_p = box(0.03, 0.02, 0.05)\n'
                'c = _h | coat(_p, count=60, seed={seed})\n'
            )
            eval_json(base.format(seed=42), extra=("--out", str(p1)))
            eval_json(base.format(seed=42), extra=("--out", str(p2)))
            eval_json(base.format(seed=99), extra=("--out", str(p3)))
            b1, b2, b3 = p1.read_bytes(), p2.read_bytes(), p3.read_bytes()
            self.assertEqual(b1, b2, "same seed must produce identical output")
            self.assertNotEqual(b1, b3, "different seed must change placement")

    def test_zmin_zmax_filter_and_empty_error(self):
        # Single-ring cyl(0..1) has side tri centroids at z=1/3 and z=2/3; zmin=0.3, zmax=0.4 selects lower ring only.
        script = (
            '_h = cyl(0.3, 1.0, segs=24, z0=0)\n'
            '_p = box(0.02, 0.02, 0.04)\n'
            'c = _h | coat(_p, count=60, tilt=0, taper=0, jitter=0, zmin=0.3, zmax=0.4, seed=1)\n'
        )
        c = eval_json(script)["parts"]["c"]
        self.assertTrue(c["watertight"])
        self.assertLess(c["bbox_max"][2], 1.05)

        # Narrow band on multi-ring sphere strictly constrains z range.
        s_band = (
            '_h = sphere(0.5, segs=24, rings=16, at=(0, 0, 0.5))\n'
            '_p = box(0.015, 0.015, 0.02)\n'
            'c = _h | coat(_p, count=50, tilt=0, taper=0, jitter=0, zmin=0.75, zmax=0.95, seed=2)\n'
        )
        sb = eval_json(s_band)["parts"]["c"]
        self.assertTrue(sb["watertight"])
        self.assertGreater(sb["bbox_min"][2], 0.65)
        self.assertLess(sb["bbox_max"][2], 1.05)

        # 0 triangles in [zmin, zmax] must fail cleanly.
        r = run_bob(
            ["eval", "--json", "-"],
            script='_h = sphere(0.3)\n_p = box(0.02)\nc = _h | coat(_p, zmin=5.0, zmax=6.0)\n',
        )
        self.assertNotEqual(r.returncode, 0)

    def test_flow_tilt_and_taper_edge(self):
        base = (
            '_h = cyl(0.3, 0.6, segs=24, z0=0)\n'
            '_p = cone(0.015, 0.0, 0.12, segs=6)\n'
            'c = _h | coat(_p, count=90, flow={flow}, tilt={tilt}, taper={taper}, jitter=0, zmin=0.1, zmax=0.5, seed=5)\n'
        )
        d_up = eval_json(base.format(flow="(0, 0, 1)", tilt=0.9, taper=0.0))["parts"]["c"]
        d_dn = eval_json(base.format(flow="(0, 0, -1)", tilt=0.9, taper=0.0))["parts"]["c"]
        d_rad = eval_json(base.format(flow="(0, 0, 1)", tilt=0.0, taper=0.0))["parts"]["c"]
        d_zero_flow = eval_json(base.format(flow="(0, 0, 0)", tilt=0.5, taper=1.0))["parts"]["c"]
        for d in (d_up, d_dn, d_rad, d_zero_flow):
            self.assertTrue(d["watertight"])
            self.assertEqual(d["boundary_edges"], 0)
            self.assertEqual(d["non_manifold_edges"], 0)
        # Tilting along +Z raises top z vs tilting along -Z.
        self.assertGreater(d_up["bbox_max"][2], d_dn["bbox_max"][2] + 0.05)
        self.assertLess(d_dn["bbox_min"][2], d_up["bbox_min"][2] - 0.05)
        # Radial (tilt=0) extends farther in XY than strongly tangent-tilted (tilt=0.9).
        rad_rx = d_rad["bbox_max"][0] - d_rad["bbox_min"][0]
        up_rx = d_up["bbox_max"][0] - d_up["bbox_min"][0]
        self.assertGreater(rad_rx, up_rx + 0.05)

    def test_layers_and_tri_cap(self):
        script = (
            '_h = sphere(0.4, segs=20, rings=10)\n'
            '_p = cone(0.02, 0.0, 0.08, segs=6)\n'
            'c = _h | coat(_p, count=60, tilt=0.65, taper=0, jitter=0, layers={layers}, seed=11)\n'
        )
        d1 = eval_json(script.format(layers=1))["parts"]["c"]
        d2 = eval_json(script.format(layers=2))["parts"]["c"]
        self.assertTrue(d1["watertight"] and d2["watertight"])
        self.assertEqual(d2["tris"], d1["tris"] * 2)
        self.assertGreater(d2["surface_area"], d1["surface_area"] * 1.6)
        # All layers remain rooted on host surface (no floating offset beyond host radius + proto height).
        max_abs = max(max(abs(v) for v in d2["bbox_min"]), max(abs(v) for v in d2["bbox_max"]))
        self.assertLessEqual(max_abs, 0.4 + 0.08 + 1e-3, f"floating elements detected: max_abs={max_abs}")
        # Layer 2 adds distinct overlapping coverage/tilt variation without duplicating layer 1.
        self.assertNotEqual(d1["bbox_max"], d2["bbox_max"])

        # Strict <= 120,000 tri cap + warning.
        cap_script = (
            '_h = sphere(0.5, segs=20, rings=10)\n'
            '_p = icosphere(0.02, 2)\n'  # 320 tris -> 500 * 320 = 160,000 > 120,000
            'c = _h | coat(_p, count=500, layers=1, seed=1)\n'
        )
        doc = eval_json(cap_script)
        cp = doc["parts"]["c"]
        self.assertTrue(cp["watertight"])
        self.assertLessEqual(cp["tris"], 120_000)
        self.assertEqual(cp["tris"], (120_000 // 320) * 320)
        self.assertTrue(any("120000" in w for w in doc["warnings"]), doc["warnings"])

    def test_uv_propagation_in_glb(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "coat_uv.glb"
            script = (
                '_h = sphere(0.4, segs=20, rings=10)\n'
                '_p = box(0.03, 0.02, 0.05) | bevel(all, 0.004) | unwrap()\n'
                'c = _h | coat(_p, count=64, layers=2, seed=4)\n'
            )
            doc = eval_json(script, extra=("--out", str(out)))
            self.assertTrue(doc["parts"]["c"]["watertight"])
            uvs = extract_glb_uvs(out)
            self.assertGreater(len(uvs), 0, "TEXCOORD_0 missing in GLB")
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

    def test_guards_reject_invalid_args(self):
        bad = [
            "coat(_p, count=0)",
            "coat(_p, count=20001)",
            "coat(_p, count=12.5)",
            "coat(_p, scale=0)",
            "coat(_p, scale=-0.5)",
            "coat(_p, tilt=1.5)",
            "coat(_p, tilt=-1.5)",
            "coat(_p, taper=-0.1)",
            "coat(_p, taper=1.1)",
            "coat(_p, jitter=-0.1)",
            "coat(_p, jitter=1.1)",
            "coat(_p, layers=0)",
            "coat(_p, layers=9)",
            "coat(_p, layers=1.5)",
            "coat(_p, zmin=1.0, zmax=-1.0)",
            "coat(_p, scale=0/0)",
            "coat(_p, flow=(0/0, 0, 1))",
        ]
        for expr in bad:
            r = run_bob(["eval", "--json", "-"], script=f"_h = sphere(0.3)\n_p = box(0.02)\nc = _h | {expr}\n")
            self.assertNotEqual(r.returncode, 0, expr)

    def test_fixture_196_and_perf(self):
        times = []
        last_doc = None
        for _ in range(5):
            r = run_bob(["eval", "--full", "--json", str(COAT_FIXTURE)])
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            last_doc = json.loads(r.stdout)
            times.append(float(last_doc["elapsed_ms"]))
        self.assertIn("host", last_doc["parts"])
        self.assertIn("cloak", last_doc["parts"])
        self.assertIn("pedestal", last_doc["parts"])
        for pname, pinfo in last_doc["parts"].items():
            self.assertTrue(pinfo["watertight"], pname)
            self.assertEqual(pinfo["boundary_edges"], 0, pname)
            self.assertEqual(pinfo["non_manifold_edges"], 0, pname)
            self.assertLessEqual(pinfo["tris"], 120_000, pname)
        med_ms = median(times)
        self.assertLess(med_ms, 25.0, f"196_organic_coat median eval {med_ms:.2f}ms >= 25ms")


if __name__ == "__main__":
    unittest.main()
