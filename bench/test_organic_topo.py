"""Tests for Onda 5.2: inflate(), crease(), quad-dominant retopo, max_valence QA, and USD LOD UV sanitize."""
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()
FIX_185 = ROOT / "bench/cases/185_lint_aaa.pipe"
FIX_187 = ROOT / "bench/cases/187_game_export.pipe"
FIX_191 = ROOT / "bench/cases/191_organic_retopo.pipe"
FIX_193 = ROOT / "bench/cases/193_organic_sculpt.pipe"


def run_bob(args, script=None, cwd=ROOT):
    return subprocess.run(
        [str(BOB), *args],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(cwd),
        timeout=90,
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
    prim = gltf["meshes"][0]["primitives"][0]
    acc_idx = prim["attributes"].get("TEXCOORD_0")
    if acc_idx is None:
        return []
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    bin_off = 20 + jlen + 8 + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return [struct.unpack_from("<ff", data, bin_off + i * 8) for i in range(acc["count"])]


def count_obj_face_arities(path):
    tris = quads = other = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("f "):
            n = len(line.split()) - 1
            if n == 3:
                tris += 1
            elif n == 4:
                quads += 1
            else:
                other += 1
    return tris, quads, other


def parse_usd_st(text):
    st_all = []
    for part in re.split(r'\ndef Mesh "', text)[1:]:
        m_st = re.search(r'texCoord2f\[\] primvars:st=\[([^\]]*)\]\(interpolation="vertex"\)', part)
        if not m_st:
            continue
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", m_st[1])]
        st_all.extend((nums[i], nums[i + 1]) for i in range(0, len(nums), 2))
    return st_all


def make_high_valence_dome_obj(path, spokes=20):
    """Builds a closed watertight >=64-face mesh with an interior non-planar 20-valence pole (not at bbox extreme)."""
    # A boxy outer frame with a recessed 20-spoke curved dimple inside the top face so the pole is interior.
    verts = []
    faces = []
    # Ring 0: inner recessed pole at (0, 0, 0.35) (below top rim z=0.5, above bottom z=0) -> NOT at bbox extreme!
    verts.append((0.0, 0.0, 0.35))
    # Ring 1 (r=0.22, z=0.46), Ring 2 (r=0.45, z=0.50), Ring 3 (r=0.45, z=0.00), bottom pole (0, 0, -0.15)
    rings = [(0.22, 0.46), (0.45, 0.50), (0.45, 0.00)]
    for rad, z in rings:
        for k in range(spokes):
            ang = 2.0 * math.pi * k / spokes
            verts.append((rad * math.cos(ang), rad * math.sin(ang), z))
    bot_idx = len(verts) + 1
    verts.append((0.0, 0.0, -0.15))
    # Top recessed fan (20 tris around vertex 1 -> valence=20, curved non-planar, NOT at bbox extreme)
    r1 = 2
    r2 = 2 + spokes
    r3 = 2 + 2 * spokes
    for k in range(spokes):
        kn = (k + 1) % spokes
        faces.append((1, r1 + k, r1 + kn))
        faces.append((r1 + k, r2 + k, r2 + kn))
        faces.append((r1 + k, r2 + kn, r1 + kn))
        faces.append((r2 + k, r3 + k, r3 + kn))
        faces.append((r2 + k, r3 + kn, r2 + kn))
        faces.append((r3 + k, bot_idx, r3 + kn))
    path.write_text(
        "".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
        + "".join(f"f {a} {b} {c}\n" for a, b, c in faces),
        encoding="utf-8",
    )


class OrganicTopoTests(unittest.TestCase):
    def test_inflate_volume_clamp_uv_and_validation(self):
        base = eval_json("p = icosphere(0.5, 2)\n")["parts"]["p"]
        pos = eval_json("p = icosphere(0.5, 2) | inflate(0.05, iters=2)\n")["parts"]["p"]
        neg = eval_json("p = icosphere(0.5, 2) | inflate(-0.05, iters=2)\n")["parts"]["p"]
        zero = eval_json("p = icosphere(0.5, 2) | inflate(0, iters=2)\n")["parts"]["p"]
        clamped = eval_json("p = icosphere(0.5, 2) | inflate(-5.0, iters=2)\n")["parts"]["p"]

        self.assertTrue(pos["watertight"] and neg["watertight"] and clamped["watertight"])
        self.assertEqual(pos["boundary_edges"], 0)
        self.assertEqual(pos["non_manifold_edges"], 0)
        self.assertGreater(pos["volume"], base["volume"] * 1.20)
        self.assertLess(neg["volume"], base["volume"] * 0.85)
        self.assertGreater(clamped["volume"], 0.0)
        self.assertAlmostEqual(zero["volume"], base["volume"], delta=1e-9)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "inf.glb"
            d = eval_json(
                "p = icosphere(0.5, 2) | unwrap() | inflate(amount=0.04, iters=2)\n",
                extra=("--out", str(out)),
            )
            self.assertTrue(d["parts"]["p"]["watertight"])
            uvs = extract_glb_uvs(out)
            self.assertGreater(len(uvs), 0)
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

        for bad in ("inflate(iters=-1)", "inflate(iters=65)", "inflate(iters=1.5)", "inflate(amount=0/0)"):
            r = run_bob(["eval", "--json", "-"], script=f"p = sphere(0.5) | {bad}\n")
            self.assertNotEqual(r.returncode, 0, bad)

        sp = run_bob(["spec", "inflate"])
        self.assertEqual(sp.returncode, 0)
        self.assertIn("inflate(", sp.stdout)

    def test_crease_deterministic_ridge_pinch_subdivs_uv_and_validation(self):
        base = eval_json("p = icosphere(0.5, 3)\n")["parts"]["p"]
        c1 = eval_json("p = icosphere(0.5, 3) | crease(amp=0.04, scale=3, sharpness=2, seed=5)\n")["parts"]["p"]
        c1b = eval_json("p = icosphere(0.5, 3) | crease(0.04, 3, 2, 5, 0)\n")["parts"]["p"]
        c2 = eval_json("p = icosphere(0.5, 3) | crease(amp=0.04, scale=3, sharpness=2, seed=6)\n")["parts"]["p"]
        c_sh = eval_json("p = icosphere(0.5, 3) | crease(amp=0.04, scale=3, sharpness=5, seed=5)\n")["parts"]["p"]
        c_neg = eval_json("p = icosphere(0.5, 3) | crease(amp=-0.04, scale=3, sharpness=2, seed=5)\n")["parts"]["p"]
        c_zero = eval_json("p = icosphere(0.5, 3) | crease(amp=0, scale=3, sharpness=2, seed=5)\n")["parts"]["p"]

        self.assertEqual(c1, c1b)
        self.assertNotEqual(c1, c2)
        self.assertNotEqual(c1, c_sh)
        self.assertTrue(c1["watertight"] and c2["watertight"] and c_sh["watertight"] and c_neg["watertight"])
        self.assertLess(c1["volume"], base["volume"])
        self.assertGreater(c_neg["volume"], base["volume"])
        self.assertAlmostEqual(c_zero["volume"], base["volume"], delta=1e-9)

        # Optional subdivs refinement + 200k tri cap.
        sub = eval_json("p = box(1, 1, 1) | crease(amp=0.03, scale=3, sharpness=2, seed=1, subdivs=16)\n")["parts"]["p"]
        self.assertTrue(sub["watertight"])
        self.assertGreater(sub["faces"], 1000)
        cap = eval_json("p = box(1, 1, 1) | crease(amp=0.02, scale=3, sharpness=2, seed=1, subdivs=256)\n")["parts"]["p"]
        self.assertTrue(cap["watertight"])
        self.assertLessEqual(cap["tris"], 210_000)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "cr.glb"
            d = eval_json(
                "p = icosphere(0.5, 3) | unwrap() | crease(amp=0.03, scale=3, sharpness=2, seed=3)\n",
                extra=("--out", str(out)),
            )
            self.assertTrue(d["parts"]["p"]["watertight"])
            uvs = extract_glb_uvs(out)
            self.assertGreater(len(uvs), 0)
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

        for bad in (
            "crease(scale=0)",
            "crease(scale=-2)",
            "crease(sharpness=0)",
            "crease(sharpness=40)",
            "crease(amp=0/0)",
            "crease(subdivs=-1)",
            "crease(subdivs=1.5)",
        ):
            r = run_bob(["eval", "--json", "-"], script=f"p = sphere(0.5) | {bad}\n")
            self.assertNotEqual(r.returncode, 0, bad)

        sp = run_bob(["spec", "crease"])
        self.assertEqual(sp.returncode, 0)
        self.assertIn("crease(", sp.stdout)

    def test_retopo_quad_dominance_uv_and_rebind(self):
        with TemporaryDirectory() as tmp:
            tri_obj = Path(tmp) / "tri.obj"
            quad_obj = Path(tmp) / "quad.obj"
            quad_glb = Path(tmp) / "quad.glb"

            d_tri = eval_json(
                "p = icosphere(0.5, 3) | crease(amp=0.02, scale=3, seed=2) | unwrap()"
                " | retopo(target_tris=900, smooth_iters=3)\n",
                extra=("--out", str(tri_obj)),
            )["parts"]["p"]
            d_quad = eval_json(
                "p = icosphere(0.5, 3) | crease(amp=0.02, scale=3, seed=2) | unwrap()"
                " | retopo(target_tris=900, smooth_iters=3, quads=true)\n",
                extra=("--out", str(quad_obj), "--out", str(quad_glb)),
            )["parts"]["p"]

            self.assertTrue(d_tri["watertight"] and d_quad["watertight"])
            self.assertEqual(d_quad["boundary_edges"], 0)
            self.assertEqual(d_quad["non_manifold_edges"], 0)

            t0, q0, _ = count_obj_face_arities(tri_obj)
            t1, q1, _ = count_obj_face_arities(quad_obj)
            self.assertEqual(q0, 0, f"default quads=false should stay tri-only: {(t0, q0)}")
            self.assertGreater(q1, 0)
            quad_ratio = q1 / max(1, t1 + q1)
            self.assertGreaterEqual(quad_ratio, 0.55, f"quad dominance too low: {quad_ratio:.2f} (tris={t1}, quads={q1})")
            self.assertLess(d_quad["faces"], d_quad["tris"])

            uvs = extract_glb_uvs(quad_glb)
            self.assertGreater(len(uvs), 0)
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

        # Rigged retopo with quads=true keeps WT=ok.
        rig_doc = eval_json(
            'rig = skeleton("biped", 1.7)\n'
            'p0 = pose(rig, arm_l=(0, -30, 0))\n'
            'body = sphere(0.35, segs=24, rings=16, at=(0, 0, 1.0)) | bind(p0) | retopo(ratio=0.5, smooth_iters=2, quads=true)\n'
        )
        bp = rig_doc["parts"]["body"]
        self.assertTrue(bp["watertight"])
        self.assertLess(bp["faces"], bp["tris"])

    def test_max_valence_warn_zero_fp_and_lint_overhead(self):
        with TemporaryDirectory() as tmp:
            # 1. Interior non-planar 20-valence pole on >=64-face mesh -> warn max_valence>14.
            dome = Path(tmp) / "dome.obj"
            make_high_valence_dome_obj(dome, spokes=20)
            r = run_bob(["eval", "--json", "--lint", "-"], script=f'p = load("{dome.as_posix()}") | unwrap()\n')
            self.assertEqual(r.returncode, 0, r.stderr)
            issues = json.loads(r.stdout)["lint"]["issues"]
            mv = [i for i in issues if i["code"] == "topology_qa" and i["severity"] == "warn" and "max_valence=" in i["metric"]]
            self.assertEqual(len(mv), 1, issues)
            self.assertIn("max_valence=20", mv[0]["metric"])

            # 2. UV sphere (<=2 extreme axial poles) -> 0 max_valence warns.
            r_sp = run_bob(["eval", "--json", "--lint", "-"], script="p = sphere(0.5, segs=32, rings=16, z0=0) | unwrap()\n")
            self.assertEqual(r_sp.returncode, 0, r_sp.stderr)
            sp_mv = [i for i in json.loads(r_sp.stdout)["lint"]["issues"] if "max_valence=" in i["metric"]]
            self.assertEqual(sp_mv, [])

            # 3. Subdivided cylinder with 24-valence planar caps -> 0 max_valence warns.
            r_cy = run_bob(["eval", "--json", "--lint", "-"], script="p = cyl(0.4, 0.5, segs=24, z0=0) | subdivide(1, smooth=false) | unwrap()\n")
            self.assertEqual(r_cy.returncode, 0, r_cy.stderr)
            cy_mv = [i for i in json.loads(r_cy.stdout)["lint"]["issues"] if "max_valence=" in i["metric"]]
            self.assertEqual(cy_mv, [])

        # 4. Zero FP on 185 (arch), 191 (prop), and 193 (prop).
        for fix, dom in ((FIX_185, "arch"), (FIX_191, "prop"), (FIX_193, "prop")):
            r = run_bob(["eval", "--full", "--json", "--lint", "--domain", dom, str(fix)])
            self.assertEqual(r.returncode, 0, f"{fix.name}: {r.stderr}")
            doc = json.loads(r.stdout)
            self.assertEqual(doc["lint"]["issues"], [], f"{fix.name}: {doc['lint']}")
            for pname, pinfo in doc["parts"].items():
                self.assertTrue(pinfo["watertight"], f"{fix.name}:{pname}")

        # 5. --lint overhead < 5ms on 185_lint_aaa.pipe.
        base_args = ["eval", "--json", str(FIX_185)]
        lint_args = ["eval", "--json", "--lint", "--domain", "arch", str(FIX_185)]
        self.assertEqual(run_bob(base_args).returncode, 0)
        self.assertEqual(run_bob(lint_args).returncode, 0)
        t_base, t_lint = [], []
        for _ in range(7):
            t0 = time.perf_counter()
            self.assertEqual(run_bob(base_args).returncode, 0)
            t_base.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            self.assertEqual(run_bob(lint_args).returncode, 0)
            t_lint.append((time.perf_counter() - t0) * 1000.0)
        overhead_ms = median(t_lint) - median(t_base)
        self.assertLess(overhead_ms, 5.0, f"--lint overhead too high: {overhead_ms:.2f}ms")

    def test_usd_lod_uv_sanitized_unit_range(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            usdz = t / "asset.usdz"
            usda = t / "asset.usda"
            r = run_bob([
                "eval", "--scene", "--json", "--tangents", "--lods",
                "--out", str(usdz), "--out", str(usda), str(FIX_187),
            ])
            self.assertEqual(r.returncode, 0, r.stderr)
            for suffix in ("", "_lod1", "_lod2"):
                zp = t / f"asset{suffix}.usdz"
                ap = t / f"asset{suffix}.usda"
                self.assertTrue(zp.is_file(), zp)
                self.assertTrue(ap.is_file(), ap)
                with zipfile.ZipFile(io.BytesIO(zp.read_bytes())) as zf:
                    ztxt = zf.read("model.usda").decode("utf-8")
                atxt = ap.read_text(encoding="utf-8")
                for label, txt in ((zp.name, ztxt), (ap.name, atxt)):
                    uvs = parse_usd_st(txt)
                    self.assertGreater(len(uvs), 0, f"missing primvars:st in {label}")
                    for u, v in uvs:
                        self.assertTrue(math.isfinite(u) and math.isfinite(v), label)
                        self.assertGreaterEqual(u, -1e-5, f"{label}: u={u}")
                        self.assertLessEqual(u, 1.0 + 1e-5, f"{label}: u={u}")
                        self.assertGreaterEqual(v, -1e-5, f"{label}: v={v}")
                        self.assertLessEqual(v, 1.0 + 1e-5, f"{label}: v={v}")


if __name__ == "__main__":
    unittest.main()
