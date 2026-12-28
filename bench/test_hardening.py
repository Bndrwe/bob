#!/usr/bin/env python3
"""Hardening Pass v1 regression suite: 6 edge-case, math, and security guards (Mac + Win).

Usage: BOB=target/bob-metal python3 bench/test_hardening.py
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from check_glb import check as check_glb

BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_187 = ROOT / "bench" / "cases" / "187_game_export.pipe"


def run_bob(args, script=None, cwd=None, timeout=120):
    return subprocess.run(
        [str(BOB), *args],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(cwd) if cwd is not None else None,
        timeout=timeout,
    )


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


def parse_obj_by_part(path: Path):
    verts = []
    parts = {}
    cur = "default"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("o ") or line.startswith("g "):
            cur = line.split(None, 1)[1].strip()
            parts.setdefault(cur, [])
        elif line.startswith("v "):
            _, x, y, z = line.split()[:4]
            verts.append((float(x), float(y), float(z)))
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            parts.setdefault(cur, [])
            for k in range(1, len(idx) - 1):
                parts[cur].append((idx[0], idx[k], idx[k + 1]))
    out = {}
    for name, tris in parts.items():
        used = sorted({i for t in tris for i in t})
        remap = {old: new for new, old in enumerate(used)}
        p_verts = [verts[i] for i in used]
        p_tris = [(remap[a], remap[b], remap[c]) for a, b, c in tris]
        out[name] = (p_verts, p_tris)
    return out


def connected_components(verts, tris):
    adj = [set() for _ in range(len(verts))]
    for a, b, c in tris:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    seen = [False] * len(verts)
    comps = []
    for i in range(len(verts)):
        if seen[i] or not adj[i]:
            continue
        q = deque([i])
        seen[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(verts[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        comps.append(comp)
    return comps


def assert_glb_finite(tc, path: Path):
    errs, _ = check_glb(str(path))
    tc.assertEqual(errs, [], f"{path.name}: check_glb errors: {errs}")
    doc, bin_ = parse_glb(path.read_bytes())
    vcount = 0
    for mesh in doc.get("meshes", []):
        for pr in mesh["primitives"]:
            for key in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"):
                if key in pr["attributes"]:
                    rows = read_accessor(doc, bin_, pr["attributes"][key])
                    if key == "POSITION":
                        vcount += len(rows)
                    for row in rows:
                        for x in row:
                            tc.assertTrue(math.isfinite(x), f"{path.name} {key} non-finite: {row}")
    tc.assertGreater(vcount, 0, f"{path.name} has zero vertices")
    return doc, bin_


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def point_inside_box(p, lo, hi, tol=1e-3):
    return (
        lo[0] + tol < p[0] < hi[0] - tol
        and lo[1] + tol < p[1] < hi[1] - tol
        and lo[2] + tol < p[2] < hi[2] - tol
    )


class HardeningTests(unittest.TestCase):
    def test_1_displace_extreme_scale_no_nan_inf(self):
        """1) displace(scale=1e308) -> 0 NaN/Inf vertices, WT=ok across all 3 modes."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-1-") as d:
            tmp = Path(d)
            for mode in ("noise", "voronoi", "ridged"):
                for scale_expr, seed_expr in (("1e308", "3"), ("-1e308", "7"), ("1e308", "1e308")):
                    out = tmp / f"{mode}_{scale_expr}_{seed_expr}.glb"
                    script = (
                        f"p = sphere(1, segs=32, rings=16) "
                        f"| displace({mode}, amp=0.1, scale={scale_expr}, seed={seed_expr})\n"
                    )
                    res = run_bob(["eval", "--json", "--out", str(out), "-"], script=script, cwd=tmp)
                    self.assertEqual(res.returncode, 0, f"{mode}/{scale_expr}: {res.stderr}")
                    doc_j = json.loads(res.stdout)
                    self.assertTrue(doc_j["ok"], doc_j)
                    p = doc_j["parts"]["p"]
                    self.assertTrue(p["watertight"], f"{mode}/{scale_expr} not watertight: {p}")
                    self.assertTrue(math.isfinite(p["volume"]) and p["volume"] > 0.0, p)
                    for v in p["bbox_min"] + p["bbox_max"]:
                        self.assertTrue(math.isfinite(v), f"non-finite bbox: {p}")
                    assert_glb_finite(self, out)

    def test_2_remesh_degenerate_and_thin_no_nan_inf(self):
        """2) remesh (sparse + dense) on thin/degenerate geometry -> 0 NaN/Inf."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-2-") as d:
            tmp = Path(d)
            # Sparse remesh path (max dims > 132) on a very thin elongated strip.
            out_sparse = tmp / "thin_sparse.glb"
            res = run_bob(
                ["eval", "--json", "--out", str(out_sparse), "-"],
                script="p = box(2.0, 0.25, 0.015) | remesh(0.014)\n",
                cwd=tmp,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            j = json.loads(res.stdout)
            self.assertTrue(j["ok"], j)
            self.assertTrue(j["parts"]["p"]["watertight"], j["parts"]["p"])
            assert_glb_finite(self, out_sparse)

            # Dense remesh on a thin sheet.
            out_dense = tmp / "thin_dense.glb"
            res2 = run_bob(
                ["eval", "--json", "--out", str(out_dense), "-"],
                script="p = box(1.0, 1.0, 0.02) | remesh(0.05)\n",
                cwd=tmp,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            j2 = json.loads(res2.stdout)
            self.assertTrue(j2["ok"], j2)
            self.assertTrue(j2["parts"]["p"]["watertight"], j2["parts"]["p"])
            assert_glb_finite(self, out_dense)

            # Paper-thin degenerate box: must either succeed with finite geometry or fail cleanly without NaN/crash.
            out_deg = tmp / "deg.glb"
            res3 = run_bob(
                ["eval", "--json", "--out", str(out_deg), "-"],
                script="p = box(1.0, 1.0, 1e-6) | remesh(0.05)\n",
                cwd=tmp,
            )
            self.assertGreaterEqual(res3.returncode, 0, "process crashed on degenerate thin mesh")
            self.assertNotIn("NaN", res3.stdout + res3.stderr)
            self.assertNotIn("inf", (res3.stdout + res3.stderr).lower())
            if res3.returncode == 0 and out_deg.is_file():
                assert_glb_finite(self, out_deg)

    def test_3_branch_root_subbranches_downward_bias(self):
        """3) branch(roots=4, depth=3) -> all root tips stay z <= base (0.0), WT=ok."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-3-") as d:
            tmp = Path(d)
            for seed, spread in ((0, 0.55), (2, 1.2), (7, 1.4), (13, 1.45)):
                out = tmp / f"tree_{seed}.obj"
                script = f"t = branch(seed={seed}, depth=3, h=3.0, r=0.18, spread={spread}, roots=4)\n"
                res = run_bob(["eval", "--json", "--out", str(out), "-"], script=script, cwd=tmp)
                self.assertEqual(res.returncode, 0, res.stderr)
                j = json.loads(res.stdout)
                self.assertTrue(j["ok"], j)
                self.assertTrue(j["parts"]["t"]["watertight"], f"seed={seed} not watertight")
                parts = parse_obj_by_part(out)
                verts, tris = next(iter(parts.values()))
                comps = connected_components(verts, tris)
                # Root components live below the canopy (max_z < 0.5 while trunk reaches z >= 2.8).
                root_comps = [c for c in comps if max(p[2] for p in c) < 0.5]
                # 4 primary roots + sub-roots at depth=3 (> 4 components).
                self.assertGreater(len(root_comps), 4, f"seed={seed}: expected primary + sub-roots, got {len(root_comps)}")
                for ci, comp in enumerate(root_comps):
                    # Farthest pair of vertices identifies the two ends of each tapered root tube.
                    p0 = max(comp, key=lambda p: sum((p[k] - comp[0][k]) ** 2 for k in range(3)))
                    p1 = max(comp, key=lambda p: sum((p[k] - p0[k]) ** 2 for k in range(3)))
                    axis_len = math.sqrt(sum((p1[k] - p0[k]) ** 2 for k in range(3)))
                    self.assertGreater(axis_len, 1e-4)
                    axis = tuple((p1[k] - p0[k]) / axis_len for k in range(3))

                    def proj(pt):
                        return sum((pt[k] - p0[k]) * axis[k] for k in range(3))

                    def radial_max(pts):
                        best = 0.0
                        for pt in pts:
                            t = proj(pt)
                            r2 = sum((pt[k] - (p0[k] + axis[k] * t)) ** 2 for k in range(3))
                            if r2 > best:
                                best = r2
                        return math.sqrt(best)

                    ra = radial_max([pt for pt in comp if proj(pt) < 0.25 * axis_len])
                    rb = radial_max([pt for pt in comp if proj(pt) > 0.75 * axis_len])
                    # Thicker end is the root base; thinner end is the growing tip.
                    start, tip = (p0, p1) if ra >= rb else (p1, p0)
                    self.assertLessEqual(
                        tip[2], 0.0,
                        f"seed={seed} spread={spread} root#{ci} tip above base: tip={tip}, start={start}",
                    )
                    self.assertLess(
                        tip[2], start[2],
                        f"seed={seed} spread={spread} root#{ci} grew upward: start={start} -> tip={tip}",
                    )

    def test_4_nedo_degenerate_collider_triangle_no_nan_no_clipping(self):
        """4) drape/soft_body over collider containing collinear/zero-area triangles -> 0 NaN, WT=ok, 0 clipping."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-4-") as d:
            tmp = Path(d)
            # Closed cube [-0.3,0.3]x[-0.3,0.3]x[0.0,0.4] PLUS collinear & needle degenerate triangles on top.
            col_obj = tmp / "deg_collider.obj"
            col_obj.write_text(
                "\n".join([
                    "v -0.3 -0.3 0.0",
                    "v  0.3 -0.3 0.0",
                    "v  0.3  0.3 0.0",
                    "v -0.3  0.3 0.0",
                    "v -0.3 -0.3 0.4",
                    "v  0.3 -0.3 0.4",
                    "v  0.3  0.3 0.4",
                    "v -0.3  0.3 0.4",
                    # Collinear 3 distinct vertices at z=0.4 (exact zero area, survives weld).
                    "v -0.25 0.0 0.4",
                    "v  0.00 0.0 0.4",
                    "v  0.25 0.0 0.4",
                    # Near-collinear needle triangle at z=0.4.
                    "v -0.20 0.05 0.4",
                    "v  0.20 0.05 0.4",
                    "v  0.00 0.05000001 0.4",
                    # Cube faces (outward CCW).
                    "f 1 4 3 2",
                    "f 5 6 7 8",
                    "f 1 2 6 5",
                    "f 2 3 7 6",
                    "f 3 4 8 7",
                    "f 4 1 5 8",
                    # Degenerate triangles.
                    "f 9 10 11",
                    "f 12 13 14",
                    "f 9 9 10",
                ]) + "\n",
                encoding="utf-8",
            )
            out_obj = tmp / "sim.obj"
            out_glb = tmp / "sim.glb"
            script = (
                '_col = import_mesh("deg_collider.obj")\n'
                "_g = [[(-0.22 + i * 0.055, -0.22 + j * 0.055, 0.46) for i in range(9)] for j in range(9)]\n"
                "cape = sheet(rows=_g, t=0.012) | drape(_col, steps=8, gravity=9.8, stiffness=0.8, margin=0.015)\n"
                "ball = icosphere(0.10, 2, at=(0.0, 0.0, 0.56)) | soft_body(_col, steps=8, gravity=9.8, stiffness=0.85, margin=0.015)\n"
            )
            res = run_bob(
                ["eval", "--scene", "--json", "--out", str(out_obj), "--out", str(out_glb), "-"],
                script=script,
                cwd=tmp,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            j = json.loads(res.stdout)
            self.assertTrue(j["ok"], j)
            for name in ("cape", "ball"):
                self.assertTrue(j["parts"][name]["watertight"], f"{name} not watertight: {j['parts'][name]}")
            assert_glb_finite(self, out_glb)

            parts = parse_obj_by_part(out_obj)
            cube_lo, cube_hi = (-0.3, -0.3, 0.0), (0.3, 0.3, 0.4)
            for name in ("cape", "ball"):
                p_verts, _ = parts[name]
                self.assertGreater(len(p_verts), 0)
                for p in p_verts:
                    self.assertTrue(all(math.isfinite(c) for c in p), f"{name} non-finite vertex: {p}")
                    self.assertFalse(
                        point_inside_box(p, cube_lo, cube_hi, tol=2e-3),
                        f"{name} clipped inside collider box at {p}",
                    )

    def test_5_symlink_escape_blocked_all_loaders(self):
        """5) Symlink escape in include(), import_mesh(), drape(weights=...) -> all blocked (rc != 0, 0 leak)."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-outside-") as out_dir, \
             tempfile.TemporaryDirectory(prefix="bob-hard-work-") as work_dir:
            outside = Path(out_dir)
            work = Path(work_dir)
            canary_token = "BOB_SECRET_CANARY_98765"
            secret_file = outside / "secret.txt"
            secret_file.write_text(f"# {canary_token}\n127.0.0.1 localhost\n", encoding="utf-8")

            hosts = Path("/etc/hosts") if os.name != "nt" else Path(
                os.environ.get("SystemRoot", r"C:\Windows")
            ) / "System32" / "drivers" / "etc" / "hosts"
            targets = [secret_file]
            if hosts.is_file():
                targets.append(hosts)

            for ti, target in enumerate(targets):
                ep = work / f"evil_{ti}.pipe"
                eo = work / f"evil_{ti}.obj"
                en = work / f"evil_{ti}.nedo"
                try:
                    os.symlink(target, ep)
                    os.symlink(target, eo)
                    os.symlink(target, en)
                except OSError as exc:
                    self.skipTest(f"symlinks unavailable on this platform/user: {exc}")

                # (a) include() from stdin and from script file
                inc_src = f'include("{ep.name}")\na = box(1, 1, 1)\n'
                inc_script = work / f"run_inc_{ti}.pipe"
                inc_script.write_text(inc_src, encoding="utf-8")
                for args, inp in ((["eval", "--json", "-"], inc_src), (["eval", "--json", str(inc_script)], None)):
                    r = run_bob(args, script=inp, cwd=work)
                    self.assertNotEqual(r.returncode, 0, f"include symlink escape succeeded for {target}!")
                    combined = r.stdout + r.stderr
                    self.assertNotIn(canary_token, combined)
                    self.assertNotIn("127.0.0.1", combined)

                # (b) import_mesh() from stdin and from script file
                mesh_src = f'p = import_mesh("{eo.name}")\n'
                mesh_script = work / f"run_mesh_{ti}.pipe"
                mesh_script.write_text(mesh_src, encoding="utf-8")
                for args, inp in ((["eval", "--json", "-"], mesh_src), (["eval", "--json", str(mesh_script)], None)):
                    r = run_bob(args, script=inp, cwd=work)
                    self.assertNotEqual(r.returncode, 0, f"import_mesh symlink escape succeeded for {target}!")
                    combined = r.stdout + r.stderr
                    self.assertNotIn(canary_token, combined)
                    self.assertNotIn("127.0.0.1", combined)

                # (c) drape(weights=...) from stdin and from script file
                nedo_src = f'c = sphere(0.3)\np = icosphere(0.1, 1, at=(0,0,0.5)) | drape(c, weights="{en.name}", steps=2)\n'
                nedo_script = work / f"run_nedo_{ti}.pipe"
                nedo_script.write_text(nedo_src, encoding="utf-8")
                for args, inp in ((["eval", "--json", "-"], nedo_src), (["eval", "--json", str(nedo_script)], None)):
                    r = run_bob(args, script=inp, cwd=work)
                    self.assertNotEqual(r.returncode, 0, f"load_nedo symlink escape succeeded for {target}!")
                    combined = r.stdout + r.stderr
                    self.assertNotIn(canary_token, combined)
                    self.assertNotIn("127.0.0.1", combined)

            # Positive sanity: local non-escaping include & import_mesh still work.
            (work / "ok.pipe").write_text("b = box(1, 1, 1)\n", encoding="utf-8")
            r_ok = run_bob(["eval", "--json", "-"], script='include("ok.pipe")\n', cwd=work)
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)

    def test_6_tangents_lods_uv_clamped_unit_and_valid(self):
        """6) --tangents --lods -> UVs finite & in [0, 1] on LOD0, LOD1, LOD2, WT=ok, check_glb 0 errs."""
        with tempfile.TemporaryDirectory(prefix="bob-hard-6-") as d:
            tmp = Path(d)
            for flag in ("--tangents", "--auto-uv"):
                out_glb = tmp / f"asset_{flag.lstrip('-')}.glb"
                res = run_bob(
                    ["eval", "--scene", "--json", flag, "--lods", "--out", str(out_glb), str(CASE_187)],
                    cwd=ROOT,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                report = json.loads(res.stdout)
                self.assertTrue(report["ok"], report)

                lod_paths = [
                    out_glb,
                    out_glb.with_name(out_glb.stem + "_lod1.glb"),
                    out_glb.with_name(out_glb.stem + "_lod2.glb"),
                ]
                tri_counts = []
                for lp in lod_paths:
                    self.assertTrue(lp.is_file(), f"missing {lp}")
                    doc, bin_ = assert_glb_finite(self, lp)
                    tris = 0
                    for mi, mesh in enumerate(doc["meshes"]):
                        for pr in mesh["primitives"]:
                            attrs = pr["attributes"]
                            self.assertIn("TEXCOORD_0", attrs, f"{lp.name} mesh {mi} missing TEXCOORD_0")
                            uvs = read_accessor(doc, bin_, attrs["TEXCOORD_0"])
                            for u, v in uvs:
                                self.assertTrue(math.isfinite(u) and math.isfinite(v))
                                self.assertGreaterEqual(u, -1e-6, f"{lp.name} mesh {mi} u={u}")
                                self.assertLessEqual(u, 1.0 + 1e-6, f"{lp.name} mesh {mi} u={u}")
                                self.assertGreaterEqual(v, -1e-6, f"{lp.name} mesh {mi} v={v}")
                                self.assertLessEqual(v, 1.0 + 1e-6, f"{lp.name} mesh {mi} v={v}")
                            if flag == "--tangents":
                                self.assertIn("TANGENT", attrs, f"{lp.name} mesh {mi} missing TANGENT")
                            tris += len(read_accessor(doc, bin_, pr["indices"])) // 3
                    tri_counts.append(tris)

                    insp = run_bob(["inspect", "--json", str(lp)], cwd=ROOT)
                    self.assertEqual(insp.returncode, 0, insp.stderr)
                    idj = json.loads(insp.stdout)
                    self.assertTrue(idj["ok"], idj)
                    for pname, info in idj["parts"].items():
                        self.assertTrue(info["watertight"], f"{lp.name} part {pname} not watertight: {info}")

                self.assertGreater(tri_counts[0], tri_counts[1], tri_counts)
                self.assertGreater(tri_counts[1], tri_counts[2], tri_counts)


if __name__ == "__main__":
    unittest.main()
