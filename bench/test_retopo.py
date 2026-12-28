"""Tests for subdivide (smooth/linear), smooth_mesh (Taubin), retopo pipeline and lint topology_qa."""
import json
import math
import os
from pathlib import Path
from statistics import median, pstdev
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()
AAA_FIXTURE = ROOT / "bench/cases/185_lint_aaa.pipe"
RETOPO_FIXTURE = ROOT / "bench/cases/191_organic_retopo.pipe"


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
    prim = gltf["meshes"][0]["primitives"][0]
    acc_idx = prim["attributes"].get("TEXCOORD_0")
    if acc_idx is None:
        return []
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    bin_off = 20 + jlen + 8 + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    uvs = []
    for i in range(acc["count"]):
        u, v = struct.unpack_from("<ff", data, bin_off + i * 8)
        uvs.append((u, v))
    return uvs


def obj_radial_std(path):
    rs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            x, y, z = map(float, line.split()[1:4])
            rs.append(math.sqrt(x * x + y * y + z * z))
    return pstdev(rs)


class RetopoTests(unittest.TestCase):
    def test_subdivide_smooth_linear_compat_and_uv(self):
        # 100% backward compatibility with subsurf(levels, crease=).
        d_sub = eval_json("p = box(1) | subsurf(2, 20)\n")
        d_div = eval_json("p = box(1) | subdivide(2, smooth=true, crease=20)\n")
        self.assertEqual(d_sub["parts"]["p"]["faces"], d_div["parts"]["p"]["faces"])
        self.assertEqual(d_sub["parts"]["p"]["verts"], d_div["parts"]["p"]["verts"])
        self.assertAlmostEqual(d_sub["parts"]["p"]["volume"], d_div["parts"]["p"]["volume"], delta=1e-9)

        # Linear midpoint split: preserves exact box volume, sharp corners, 4x quads per level, WT=ok.
        d_lin_box = eval_json("p = box(1) | subdivide(2, smooth=false)\n")
        pb = d_lin_box["parts"]["p"]
        self.assertTrue(pb["watertight"])
        self.assertEqual(pb["boundary_edges"], 0)
        self.assertEqual(pb["non_manifold_edges"], 0)
        self.assertEqual(pb["faces"], 6 * 16)
        self.assertAlmostEqual(pb["volume"], 1.0, delta=1e-9)

        # Linear midpoint split on triangle mesh (icosphere): exact 4x triangles and exact volume.
        base_ico = eval_json("p = icosphere(0.5, 1)\n")["parts"]["p"]
        lin_ico = eval_json("p = icosphere(0.5, 1) | subdivide(1, smooth=false)\n")["parts"]["p"]
        self.assertTrue(lin_ico["watertight"])
        self.assertEqual(lin_ico["tris"], base_ico["tris"] * 4)
        self.assertAlmostEqual(lin_ico["volume"], base_ico["volume"], delta=1e-9)

        # UV preservation on both smooth=true and smooth=false (verified in GLB TEXCOORD_0).
        with TemporaryDirectory() as tmp:
            for smooth_flag in ("true", "false"):
                out = Path(tmp) / f"sub_{smooth_flag}.glb"
                d = eval_json(
                    f"p = box(0.6) | bevel(all, 0.04) | unwrap() | subdivide(1, smooth={smooth_flag})\n",
                    extra=("--out", str(out)),
                )
                self.assertTrue(d["parts"]["p"]["watertight"])
                uvs = extract_glb_uvs(out)
                self.assertGreater(len(uvs), 0, f"missing UVs for smooth={smooth_flag}")
                self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
                self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

    def test_subdivide_200k_cap_and_validation(self):
        # icosphere(1, 4) has 5,120 tris -> lvl 3 exceeds 200k tris for both smooth and linear.
        for smooth_flag in ("true", "false"):
            with self.subTest(smooth=smooth_flag):
                d = eval_json(f"p = icosphere(1, 4) | subdivide(4, smooth={smooth_flag})\n")
                p = d["parts"]["p"]
                self.assertTrue(p["watertight"])
                self.assertLessEqual(p["tris"], 200_000)
                self.assertTrue(any("200000" in w for w in d["warnings"]), d["warnings"])

        # Bad parameters rejected cleanly.
        for expr in ("subdivide(1, crease=-5)", "subdivide(1, crease=200)", "subdivide(1, crease=0/0)"):
            r = run_bob(["eval", "--json", "-"], script=f"p = box(1) | {expr}\n")
            self.assertNotEqual(r.returncode, 0, expr)

    def test_smooth_mesh_taubin_volume_boundary_uv_and_no_collision(self):
        # Displaced icosphere smoothed with Taubin: WT=ok, |dVol|/Vol < 2%, UVs preserved, roughness reduced, no shading collision.
        with TemporaryDirectory() as tmp:
            raw_obj = Path(tmp) / "raw.obj"
            sm_obj = Path(tmp) / "sm.obj"
            sm_glb = Path(tmp) / "sm.glb"
            base = eval_json(
                "p = icosphere(0.5, 3) | displace('noise', amp=0.04, scale=12, seed=1) | unwrap()\n",
                extra=("--out", str(raw_obj)),
            )["parts"]["p"]
            doc = eval_json(
                "p = icosphere(0.5, 3) | displace('noise', amp=0.04, scale=12, seed=1) | unwrap()"
                " | smooth_mesh(iters=8, lambda=0.5, mu=-0.53) | smooth(45)\n",
                extra=("--out", str(sm_obj), "--out", str(sm_glb)),
            )
            p = doc["parts"]["p"]
            self.assertTrue(p["watertight"])
            self.assertEqual(p["boundary_edges"], 0)
            self.assertEqual(p["non_manifold_edges"], 0)
            self.assertEqual(p["verts"], base["verts"])
            self.assertEqual(p["faces"], base["faces"])
            rel_dvol = abs(p["volume"] - base["volume"]) / abs(base["volume"])
            self.assertLess(rel_dvol, 0.02, f"Taubin volume drift {rel_dvol:.4f} >= 2%")
            # High-frequency displacement variance must decrease after Taubin smoothing.
            self.assertLess(obj_radial_std(sm_obj), obj_radial_std(raw_obj) * 0.85)
            uvs = extract_glb_uvs(sm_glb)
            self.assertGreater(len(uvs), 0)
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

        # Boundary vertices on an open sheet must stay locked.
        with TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "open_grid.obj"
            n = 6
            pts = []
            for y in range(n + 1):
                for x in range(n + 1):
                    z = 0.15 if (0 < x < n and 0 < y < n and (x + y) % 2 == 0) else 0.0
                    pts.append((x / n, y / n, z))
            quads = [
                (y * (n + 1) + x + 1, y * (n + 1) + x + 2, (y + 1) * (n + 1) + x + 2, (y + 1) * (n + 1) + x + 1)
                for y in range(n) for x in range(n)
            ]
            sheet.write_text(
                "".join(f"v {x} {y} {z}\n" for x, y, z in pts)
                + "".join(f"f {a} {b} {c} {d}\n" for a, b, c, d in quads),
                encoding="utf-8",
            )
            out = Path(tmp) / "smoothed_grid.obj"
            run_bob(["eval", "--no-strict", "--out", str(out), "-"],
                    script=f'p = load("{sheet.as_posix()}") | smooth_mesh(iters=6)\n')
            out_vs = [tuple(map(float, l.split()[1:4])) for l in out.read_text().splitlines() if l.startswith("v ")]
            self.assertEqual(len(out_vs), len(pts))
            for idx, (ox, oy, oz) in enumerate(pts):
                gx, gy = idx % (n + 1), idx // (n + 1)
                if gx in (0, n) or gy in (0, n):
                    nx, ny, nz = out_vs[idx]
                    self.assertAlmostEqual(nx, ox, delta=1e-6)
                    self.assertAlmostEqual(ny, oy, delta=1e-6)
                    self.assertAlmostEqual(nz, oz, delta=1e-6)

        # Invalid parameters rejected.
        for expr in (
            "smooth_mesh(iters=-1)",
            "smooth_mesh(iters=65)",
            "smooth_mesh(iters=2.5)",
            "smooth_mesh(lambda=0)",
            "smooth_mesh(lambda=1.5)",
            "smooth_mesh(mu=0)",
            "smooth_mesh(mu=-1.5)",
        ):
            r = run_bob(["eval", "--json", "-"], script=f"p = sphere(0.5) | {expr}\n")
            self.assertNotEqual(r.returncode, 0, expr)

    def test_retopo_pipeline_budget_uv_repair_and_rebind(self):
        # Full pipeline: voxel > 0 + smooth_iters > 0 + target_tris > 0.
        base = eval_json("p = join(sphere(0.4), sphere(0.3, at=(0.35, 0, 0)))\n")["parts"]["p"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "retopo.glb"
            doc = eval_json(
                "p = join(sphere(0.4), sphere(0.3, at=(0.35, 0, 0))) | unwrap()"
                " | retopo(target_tris=900, voxel=0.04, smooth_iters=4)\n",
                extra=("--out", str(out)),
            )
            p = doc["parts"]["p"]
            self.assertTrue(p["watertight"])
            self.assertEqual(p["boundary_edges"], 0)
            self.assertEqual(p["non_manifold_edges"], 0)
            self.assertLessEqual(p["tris"], 902)
            self.assertGreater(p["tris"], 200)
            for k in ("bbox_min", "bbox_max"):
                for a, b in zip(p[k], base[k]):
                    self.assertLess(abs(a - b), 0.08)
            uvs = extract_glb_uvs(out)
            self.assertGreater(len(uvs), 0)
            self.assertTrue(all(math.isfinite(u) and math.isfinite(v) for u, v in uvs))
            self.assertTrue(any(u > 0.01 or v > 0.01 for u, v in uvs))

        # Ratio-only retopo without remesh + rebind on rigged part.
        rig_doc = eval_json(
            'rig = skeleton("biped", 1.7)\n'
            'p0 = pose(rig, arm_l=(0, -30, 0))\n'
            'body = sphere(0.35, segs=24, rings=16, at=(0, 0, 1.0)) | bind(p0) | retopo(ratio=0.5, smooth_iters=2)\n'
        )
        bp = rig_doc["parts"]["body"]
        self.assertTrue(bp["watertight"])
        self.assertLessEqual(bp["tris"], 400)

        # Repair fallback: an open box with one missing face is repaired to WT=ok by retopo.
        with TemporaryDirectory() as tmp:
            open_box = Path(tmp) / "open_box.obj"
            open_box.write_text(
                "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                "v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
                "f 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
                encoding="utf-8",
            )
            d_rep = eval_json(f'p = load("{open_box.as_posix()}") | retopo(ratio=1.0, smooth_iters=0)\n')
            self.assertTrue(d_rep["parts"]["p"]["watertight"])

        # Bad parameters rejected.
        for expr in (
            "retopo(target_tris=-10)",
            "retopo(ratio=0)",
            "retopo(ratio=1.2)",
            "retopo(voxel=-0.05)",
            "retopo(smooth_iters=100)",
        ):
            r = run_bob(["eval", "--json", "-"], script=f"p = sphere(0.5) | {expr}\n")
            self.assertNotEqual(r.returncode, 0, expr)

    def test_lint_topology_qa_sliver_degenerate_and_zero_fp(self):
        with TemporaryDirectory() as tmp:
            # 1. Sliver triangle (obtuse needle, min_abs_cos > 0.02, l_max^2/(2*area) = 50 > 12) -> warn.
            sliver_obj = Path(tmp) / "sliver.obj"
            sliver_obj.write_text(
                "v 0 0 0\nv 1 0 0\nv 0.5 0.02 0\nf 1 2 3\n",
                encoding="utf-8",
            )
            r_sl = run_bob(["eval", "--json", "--lint", "-"], script=f'p = load("{sliver_obj.as_posix()}") | unwrap()\n')
            self.assertEqual(r_sl.returncode, 0, r_sl.stderr)
            issues_sl = json.loads(r_sl.stdout)["lint"]["issues"]
            tqa_warn = [i for i in issues_sl if i["code"] == "topology_qa" and i["severity"] == "warn"]
            self.assertEqual(len(tqa_warn), 1, issues_sl)
            self.assertEqual(tqa_warn[0]["fix"], "retopo()/repair()")

            # 2. Right-angle chamfer triangle (90 deg corner -> min_abs_cos == 0 <= 0.02) -> NO sliver warn.
            chamfer_obj = Path(tmp) / "chamfer.obj"
            chamfer_obj.write_text(
                "v 0 0 0\nv 1 0 0\nv 0 0.02 0\nf 1 2 3\n",
                encoding="utf-8",
            )
            r_ch = run_bob(["eval", "--json", "--lint", "-"], script=f'p = load("{chamfer_obj.as_posix()}") | unwrap()\n')
            self.assertEqual(r_ch.returncode, 0, r_ch.stderr)
            issues_ch = json.loads(r_ch.stdout)["lint"]["issues"]
            self.assertFalse(any(i["code"] == "topology_qa" and i["severity"] == "warn" for i in issues_ch), issues_ch)

            # 3. Degenerate zero-area triangle -> error.
            degen_obj = Path(tmp) / "degen.obj"
            degen_obj.write_text(
                "v 0 0 0\nv 1 0 0\nv 0.5 0 0\nv 0 1 0\nf 1 2 3\nf 1 2 4\n",
                encoding="utf-8",
            )
            r_dg = run_bob(["eval", "--json", "--lint", "-"], script=f'p = load("{degen_obj.as_posix()}") | unwrap()\n')
            self.assertEqual(r_dg.returncode, 0, r_dg.stderr)
            issues_dg = json.loads(r_dg.stdout)["lint"]["issues"]
            tqa_err = [i for i in issues_dg if i["code"] == "topology_qa" and i["severity"] == "error"]
            self.assertEqual(len(tqa_err), 1, issues_dg)
            self.assertEqual(tqa_err[0]["fix"], "retopo()/repair()")

            # 4. Inverted closed tetrahedron (WT=ok, vol < 0) -> error.
            inv_obj = Path(tmp) / "inverted.obj"
            inv_obj.write_text(
                "v 0 0 0\nv 0.5 0 0\nv 0 0.5 0\nv 0 0 0.5\n"
                "f 1 2 3\nf 1 4 2\nf 2 4 3\nf 3 4 1\n",
                encoding="utf-8",
            )
            r_inv = run_bob(["eval", "--json", "--lint", "-"], script=f'p = load("{inv_obj.as_posix()}") | unwrap()\n')
            self.assertEqual(r_inv.returncode, 0, r_inv.stderr)
            issues_inv = json.loads(r_inv.stdout)["lint"]["issues"]
            self.assertTrue(any(i["code"] == "topology_qa" and i["severity"] == "error" for i in issues_inv), issues_inv)

        # 5. Zero false positives on 185_lint_aaa.pipe (domain=arch).
        r_aaa = run_bob(["eval", "--json", "--lint", "--domain", "arch", str(AAA_FIXTURE)])
        self.assertEqual(r_aaa.returncode, 0, r_aaa.stderr)
        self.assertEqual(json.loads(r_aaa.stdout)["lint"]["issues"], [])

        # 6. Zero issues and WT=ok on 191_organic_retopo.pipe (domain=prop).
        r_191 = run_bob(["eval", "--full", "--json", "--lint", "--domain", "prop", str(RETOPO_FIXTURE)])
        self.assertEqual(r_191.returncode, 0, r_191.stderr)
        d_191 = json.loads(r_191.stdout)
        self.assertEqual(d_191["lint"]["issues"], [], d_191["lint"])
        for pname, pinfo in d_191["parts"].items():
            self.assertTrue(pinfo["watertight"], pname)

        # 7. --lint overhead < 5ms on AAA fixture.
        base_args = ["eval", "--json", str(AAA_FIXTURE)]
        lint_args = ["eval", "--json", "--lint", "--domain", "arch", str(AAA_FIXTURE)]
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


if __name__ == "__main__":
    unittest.main()
