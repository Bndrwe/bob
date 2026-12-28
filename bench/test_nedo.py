#!/usr/bin/env python3
"""End-to-end verification suite for Onda 3 + Onda 4.1: NeDO multi-family CC0 cloth & soft-body solver."""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
TRAIN = ROOT / "tools" / "nedo" / "train_cc0.py"
CACHE_DIR = Path.home() / ".cache" / "bob-nedo"
WORK = Path("/tmp/bob-runs/onda-4-1/test-suite")
FAMILIES = ("cloth", "softbody", "unified")
EXPECTED_F16_BYTES = 32 + 110359 * 2  # 220,750 B (H=188, L=3)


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


def parse_obj_by_part(path: Path):
    """Parses an exported multi-part OBJ into {name: (verts, tris)}."""
    verts, parts, cur = [], {}, "default"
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
        out[name] = ([verts[i] for i in used], [(remap[a], remap[b], remap[c]) for a, b, c in tris])
    return out


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def point_tri_dist(p, a, b, c):
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return math.sqrt(_dot(ap, ap))
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return math.sqrt(_dot(bp, bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        d = _sub(p, (a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v))
        return math.sqrt(_dot(d, d))
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return math.sqrt(_dot(cp, cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        d = _sub(p, (a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w))
        return math.sqrt(_dot(d, d))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        d = _sub(p, (b[0] + (c[0] - b[0]) * w, b[1] + (c[1] - b[1]) * w, b[2] + (c[2] - b[2]) * w))
        return math.sqrt(_dot(d, d))
    denom = 1.0 / max(va + vb + vc, 1e-18)
    v, w = vb * denom, vc * denom
    d = _sub(p, (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w))
    return math.sqrt(_dot(d, d))


def point_inside_mesh(p, verts, tris):
    py, pz = p[1] + 3.1415926e-9, p[2] + 2.7182818e-9
    hits = 0
    for ia, ib, ic in tris:
        a, b, c = verts[ia], verts[ib], verts[ic]
        d1 = (py - b[1]) * (a[2] - b[2]) - (a[1] - b[1]) * (pz - b[2])
        d2 = (py - c[1]) * (b[2] - c[2]) - (b[1] - c[1]) * (pz - c[2])
        if d1 * d2 < 0.0:
            continue
        d3 = (py - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (pz - a[2])
        if (d1 < 0.0 or d2 < 0.0 or d3 < 0.0) and (d1 > 0.0 or d2 > 0.0 or d3 > 0.0):
            continue
        n = _cross(_sub(b, a), _sub(c, a))
        if abs(n[0]) < 1e-18:
            continue
        if a[0] - (n[1] * (py - a[1]) + n[2] * (pz - a[2])) / n[0] > p[0]:
            hits += 1
    return (hits % 2) == 1


def min_signed_dist(query_verts, col_verts, col_tris):
    best = 1e9
    for p in query_verts:
        d = min(point_tri_dist(p, col_verts[a], col_verts[b], col_verts[c]) for a, b, c in col_tris)
        if point_inside_mesh(p, col_verts, col_tris):
            d = -d
        if d < best:
            best = d
    return best


class NedoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True, exist_ok=True)
        # Copy cc0_mount fixture into WORK/bench/fixtures so relative import_mesh works from WORK
        fix_dst = WORK / "bench" / "fixtures" / "cc0_mount.obj"
        fix_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "bench" / "fixtures" / "cc0_mount.obj", fix_dst)

        cls.w_f16 = WORK / "cc0_f16.nedo"
        cls.w_f32 = WORK / "cc0_f32.nedo"
        cls.rep_f16 = WORK / "report_f16.json"
        # Train full H=188, L=3 (110,359 params, 220,750 B f16) with --fast and check train/val MSE drop
        subprocess.run(
            [sys.executable, str(TRAIN), "--fast", "--family", "unified", "--dtype", "f16", "--out", str(cls.w_f16), "--report", str(cls.rep_f16)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        cls.meta_f16 = json.loads(cls.rep_f16.read_text(encoding="utf-8"))
        assert cls.meta_f16["params"] == 110359, cls.meta_f16
        assert cls.meta_f16["train_mse_final"] < cls.meta_f16["train_mse_init"], cls.meta_f16
        assert cls.meta_f16["val_mse_final"] < cls.meta_f16["val_mse_init"], cls.meta_f16
        assert cls.meta_f16["min_signed_dist"] >= 0.0, cls.meta_f16
        assert cls.meta_f16["penetration_rate"] == 0.0, cls.meta_f16
        assert cls.w_f16.stat().st_size == EXPECTED_F16_BYTES

        # Compact f32 model to validate f32 parser path
        subprocess.run(
            [sys.executable, str(TRAIN), "--fast", "--hidden", "32", "--layers", "2", "--dtype", "f32", "--out", str(cls.w_f32)],
            capture_output=True, text=True, check=True, timeout=60,
        )

        # Stage the 3 full family .nedo weights from ~/.cache/bob-nedo/ or generate fast fallback in WORK
        cls.family_weights = {}
        cached_ok = all((CACHE_DIR / f"nedo_{fam}_cc0.nedo").is_file() for fam in FAMILIES)
        if cached_ok:
            for fam in FAMILIES:
                dst = WORK / f"nedo_{fam}_cc0.nedo"
                shutil.copy2(CACHE_DIR / f"nedo_{fam}_cc0.nedo", dst)
                cls.family_weights[fam] = dst.name
        else:
            subprocess.run(
                [sys.executable, str(TRAIN), "--fast", "--all-dir", str(WORK)],
                capture_output=True, text=True, check=True, timeout=90,
            )
            for fam in FAMILIES:
                cls.family_weights[fam] = f"nedo_{fam}_cc0.nedo"

    @classmethod
    def tearDownClass(cls):
        if WORK.exists():
            shutil.rmtree(WORK)

    def _assert_wt(self, data, names, tag):
        for name in names:
            p = data["parts"][name]
            self.assertTrue(p["watertight"], f"{tag}/{name} not watertight: {p}")
            self.assertEqual(p.get("boundary_edges", 0), 0, f"{tag}/{name} boundary_edges")
            self.assertEqual(p.get("non_manifold_edges", 0), 0, f"{tag}/{name} non_manifold_edges")

    def test_01_weights_and_fallback_zero_clipping_wt(self):
        """Validates f16 110K .nedo, f32 .nedo, fallback, 2-layer cloth, soft_body, zero clipping, WT=ok."""
        def make_script(w):
            return f"""
collider = sphere(0.28, segs=18, rings=10, at=(0, 0, 0.30))
_g = [[((x - 3.5) * 0.075, (y - 3.5) * 0.075, 0.60) for x in range(8)] for y in range(8)]
cape = sheet(rows=_g, t=0.012) | drape(collider, weights="{w}", steps=8, gravity=9.8, stiffness=0.8, margin=0.004, layers=2)
cushion = icosphere(0.14, 2, at=(0.0, 0.0, 0.78)) | soft_body(collider, weights="{w}", steps=8, gravity=9.8, stiffness=0.85, margin=0.004)
"""
        obj_fb, obj_f16, obj_f32 = WORK / "fb.obj", WORK / "f16.obj", WORK / "f32.obj"
        d_fb, _ = run_bob(make_script(""), "--scene", "--out", str(obj_fb))
        d_f16, _ = run_bob(make_script("cc0_f16.nedo"), "--scene", "--out", str(obj_f16))
        d_f32, _ = run_bob(make_script("cc0_f32.nedo"), "--scene", "--out", str(obj_f32))
        for tag, data, obj_p in (("fallback", d_fb, obj_fb), ("f16", d_f16, obj_f16), ("f32", d_f32, obj_f32)):
            self._assert_wt(data, ("collider", "cape", "cushion"), tag)
            self.assertEqual(data["parts"]["cape"].get("components", 1), 2, f"{tag} expected 2 cloth layers")
            meshes = parse_obj_by_part(obj_p)
            col_v, col_t = meshes["collider"]
            for target in ("cape", "cushion"):
                self.assertGreaterEqual(min_signed_dist(meshes[target][0], col_v, col_t), 0.0, f"{tag}/{target} clipped")
        self.assertNotEqual(obj_fb.read_bytes(), obj_f16.read_bytes(), "f16 weights did not alter output")

    def test_02_determinism(self):
        script = """
collider = sphere(0.26, segs=16, rings=10, at=(0, 0, 0.28))
_g = [[((x - 3.0) * 0.08, (y - 3.0) * 0.08, 0.58) for x in range(7)] for y in range(7)]
cape = sheet(rows=_g, t=0.01) | drape(collider, weights="cc0_f16.nedo", steps=8, layers=2)
"""
        a, b = WORK / "det_a.obj", WORK / "det_b.obj"
        run_bob(script, "--scene", "--out", str(a))
        run_bob(script, "--scene", "--out", str(b))
        self.assertEqual(a.read_bytes(), b.read_bytes(), "non-deterministic NeDO output")

    def test_03_collider_visible_without_scene(self):
        """188_nedo_cloth and 189_nedo_organic colliders stay visible WITHOUT --scene."""
        for fname, expected in (
            ("188_nedo_cloth.pipe", ("collider", "cape", "cushion")),
            ("189_nedo_organic.pipe", ("collider", "mantle", "pouch")),
        ):
            src = (ROOT / "bench" / "cases" / fname).read_text(encoding="utf-8")
            data, _ = run_bob(src, "--visibility")
            vis = data["visibility"]["parts"]
            for name in expected:
                self.assertIn(name, vis, f"{fname} missing {name}")
                self.assertGreater(vis[name]["visible_pixels"], 0, f"{fname}/{name} hidden without --scene")

    def test_04_organic_189_multilayer_and_zero_clipping(self):
        """Validates 189_nedo_organic.pipe (3 layers + soft-body) plus 1/2/3 layer cloth over cc0_mount + bust."""
        src189 = (ROOT / "bench" / "cases" / "189_nedo_organic.pipe").read_text(encoding="utf-8")
        obj189 = WORK / "organic189.obj"
        d189, _ = run_bob(src189, "--scene", "--out", str(obj189))
        self._assert_wt(d189, ("collider", "mantle", "pouch"), "189")
        self.assertEqual(d189["parts"]["mantle"].get("components", 1), 3, "expected 3 layers in 189_nedo_organic")
        meshes = parse_obj_by_part(obj189)
        col_v, col_t = meshes["collider"]
        for target in ("mantle", "pouch"):
            self.assertGreaterEqual(min_signed_dist(meshes[target][0], col_v, col_t), 0.0, f"189/{target} clipped")

        for n_lyr in (1, 2, 3):
            sc = f"""
_m = import_mesh("bench/fixtures/cc0_mount.obj", repair=true)
collider = _m | add(cyl(0.15, 0.30, segs=16, at=(0, 0, 0.56))) | add(sphere(0.19, segs=16, rings=10, at=(0, 0, 0.74)))
_g = [[((x - 2.5) * 0.08, (y - 2.5) * 0.08, 0.98) for x in range(6)] for y in range(6)]
cloth = sheet(rows=_g, t=0.010) | drape(collider, weights="nedo_cloth_cc0.nedo", steps=6, layers={n_lyr})
"""
            d_l, _ = run_bob(sc, "--full")
            self._assert_wt(d_l, ("collider", "cloth"), f"organic_lyr{n_lyr}")
            self.assertEqual(d_l["parts"]["cloth"].get("components", 1), n_lyr)

    def test_05_real_three_family_weights_perf_and_clipping(self):
        """Loads cloth, softbody, and unified 110K f16 .nedo models: WT=ok, 0 clipping, eval_ms < 25 ms."""
        base_src = (ROOT / "bench" / "cases" / "189_nedo_organic.pipe").read_text(encoding="utf-8")
        obj_fb = WORK / "org_fb.obj"
        d_fb, _ = run_bob(base_src, "--full", "--scene", "--out", str(obj_fb))
        self.assertLess(d_fb["eval_ms"], 25.0, f"189 fallback too slow: {d_fb['eval_ms']:.2f} ms")

        for fam in FAMILIES:
            wname = self.family_weights[fam]
            self.assertEqual((WORK / wname).stat().st_size, EXPECTED_F16_BYTES, f"{fam} size mismatch")
            src_w = base_src.replace('weights=""', f'weights="{wname}"')
            obj_w = WORK / f"org_{fam}.obj"
            d_obj, _ = run_bob(src_w, "--full", "--scene", "--out", str(obj_w))
            times = sorted(run_bob(src_w, "--full")[0]["eval_ms"] for _ in range(3))
            med_ms = times[1]
            self._assert_wt(d_obj, ("collider", "mantle", "pouch"), fam)
            self.assertEqual(d_obj["parts"]["mantle"].get("components", 1), 3)
            meshes = parse_obj_by_part(obj_w)
            col_v, col_t = meshes["collider"]
            for target in ("mantle", "pouch"):
                msd = min_signed_dist(meshes[target][0], col_v, col_t)
                self.assertGreaterEqual(msd, 0.0, f"{fam}/{target} clipped: {msd}")
            self.assertNotEqual(obj_fb.read_bytes(), obj_w.read_bytes(), f"{fam} weights had no effect")
            print(f"FAMILY {fam} ({wname}): eval_ms={med_ms:.2f}ms WT=ok clip=0")
            self.assertLess(med_ms, 25.0, f"{fam} eval_ms too slow: {med_ms:.2f} ms")

    def test_06_security_path_traversal_and_size(self):
        bad_paths = [
            "/etc/passwd", str(self.w_f16), "../cc0_f16.nedo", "sub/../cc0_f16.nedo",
            "sub\\\\cc0_f16.nedo", "C:cc0_f16.nedo", "wrong_ext.bin", ".nedo",
        ]
        for bp in bad_paths:
            err, _ = run_bob(f'c = sphere(0.3)\np = icosphere(0.12, 1, at=(0,0,0.5)) | drape(c, weights="{bp}", steps=2)', expect_ok=False)
            self.assertTrue("unsafe" in err.lower() or "error" in err.lower(), f"unexpected error for {bp}: {err}")
        big = WORK / "oversized.nedo"
        big.write_bytes(b"NEDO" + b"\x00" * (2 * 1024 * 1024 + 64))
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.12, 1, at=(0,0,0.5)) | drape(c, weights="oversized.nedo", steps=2)', expect_ok=False)
        self.assertIn("2 MB", err)

    def test_07_corrupt_magic_version_crc_nan_inf(self):
        raw = bytearray(self.w_f32.read_bytes())
        cases = [("bad_magic", slice(0, 4), b"NOPE", "magic"), ("bad_ver", None, None, "version"), ("bad_crc", None, None, "crc")]
        for name, sl, val, expect in cases:
            b = bytearray(raw)
            if name == "bad_magic":
                b[sl] = val
            elif name == "bad_ver":
                struct.pack_into("<H", b, 4, 2)
            else:
                b[40] ^= 0x55
            (WORK / f"{name}.nedo").write_bytes(b)
            err, _ = run_bob(f'c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="{name}.nedo", steps=2)', expect_ok=False)
            self.assertIn(expect, err.lower())
        b = bytearray(raw)
        struct.pack_into("<f", b, 32, float("nan"))
        struct.pack_into("<I", b, 24, zlib.crc32(bytes(b[32:])) & 0xFFFFFFFF)
        (WORK / "bad_nan.nedo").write_bytes(b)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_nan.nedo", steps=2)', expect_ok=False)
        self.assertIn("nan", err.lower())
        raw16 = bytearray(self.w_f16.read_bytes())
        struct.pack_into("<H", raw16, 32, 0x7C00)
        struct.pack_into("<I", raw16, 24, zlib.crc32(bytes(raw16[32:])) & 0xFFFFFFFF)
        (WORK / "bad_inf.nedo").write_bytes(raw16)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_inf.nedo", steps=2)', expect_ok=False)
        self.assertIn("nan", err.lower())

    def test_08_performance_188_under_25ms(self):
        script_fb = (ROOT / "bench" / "cases" / "188_nedo_cloth.pipe").read_text(encoding="utf-8")
        script_nn = """
collider = sphere(0.28, segs=18, rings=10, at=(0, 0, 0.30))
_g = [[((x - 2.5) * 0.09, (y - 2.5) * 0.09, 0.60) for x in range(6)] for y in range(6)]
cape = sheet(rows=_g, t=0.012) | drape(collider, weights="cc0_f16.nedo", steps=6, gravity=9.8, stiffness=0.8, margin=0.004, layers=1)
"""
        t_fb = sorted(run_bob(script_fb, "--full")[0]["eval_ms"] for _ in range(3))[1]
        t_nn = sorted(run_bob(script_nn, "--full")[0]["eval_ms"] for _ in range(3))[1]
        print(f"PERF eval_ms: 188_nedo_cloth={t_fb:.2f}ms, nedo_110k_f16={t_nn:.2f}ms")
        self.assertLess(t_fb, 25.0)
        self.assertLess(t_nn, 25.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
