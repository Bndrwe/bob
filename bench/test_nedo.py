#!/usr/bin/env python3
"""End-to-end verification suite for Onda 3: NeDO cloth drape & soft-body solver (Apache-2.0 / CC0)."""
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
WORK = Path("/tmp/bob-runs/onda-3/test-suite")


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
    err = p.stdout + p.stderr
    return err, wall_ms


def parse_obj_by_part(path: Path):
    """Parses an exported multi-part OBJ into {name: (verts, tris)}."""
    verts = []
    parts = {}
    cur = "default"
    for line in path.read_text().splitlines():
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


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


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
        q = (a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v)
        d = _sub(p, q)
        return math.sqrt(_dot(d, d))
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return math.sqrt(_dot(cp, cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = (a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w)
        d = _sub(p, q)
        return math.sqrt(_dot(d, d))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = (b[0] + (c[0] - b[0]) * w, b[1] + (c[1] - b[1]) * w, b[2] + (c[2] - b[2]) * w)
        d = _sub(p, q)
        return math.sqrt(_dot(d, d))
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    q = (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w)
    d = _sub(p, q)
    return math.sqrt(_dot(d, d))


def point_inside_mesh(p, verts, tris):
    """Exact +X ray parity test with slight irrational perturbation."""
    py = p[1] + 3.1415926e-9
    pz = p[2] + 2.7182818e-9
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
        x = a[0] - (n[1] * (py - a[1]) + n[2] * (pz - a[2])) / n[0]
        if x > p[0]:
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
        cls.w_f16 = WORK / "cc0_f16.nedo"
        cls.w_f32 = WORK / "cc0_f32.nedo"
        cls.rep_f16 = WORK / "report_f16.json"
        # Train full H=188, L=3 (110,359 params, ~221 KB f16) CC0 weights with --fast
        r1 = subprocess.run(
            [sys.executable, str(TRAIN), "--fast", "--dtype", "f16", "--out", str(cls.w_f16), "--report", str(cls.rep_f16)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        cls.meta_f16 = json.loads(cls.rep_f16.read_text())
        assert cls.meta_f16["params"] == 110359, cls.meta_f16
        assert cls.meta_f16["loss_final"] <= cls.meta_f16["loss_init"], cls.meta_f16
        assert cls.meta_f16["min_signed_dist"] >= 0.0, cls.meta_f16
        assert cls.meta_f16["zero_clipping_rate"] == 1.0, cls.meta_f16
        assert cls.w_f16.stat().st_size == 32 + 110359 * 2
        # Also export compact f32 weights to validate f32 parser path
        subprocess.run(
            [sys.executable, str(TRAIN), "--fast", "--hidden", "32", "--layers", "2", "--dtype", "f32", "--out", str(cls.w_f32)],
            capture_output=True, text=True, check=True, timeout=60,
        )

    def test_01_weights_and_fallback_zero_clipping_wt(self):
        """Validates f16 110K-param .nedo inference, f32 .nedo inference, fallback (weights=''),
        multi-layer zero clipping, soft_body, and WT=ok."""
        def make_script(weights_expr):
            return f"""
collider = sphere(0.28, segs=18, rings=10, at=(0, 0, 0.30))
_g = [[((x - 3.5) * 0.075, (y - 3.5) * 0.075, 0.60) for x in range(8)] for y in range(8)]
cape = sheet(rows=_g, t=0.012) | drape(collider, weights="{weights_expr}", steps=8, gravity=9.8, stiffness=0.8, margin=0.004, layers=2)
cushion = icosphere(0.14, 2, at=(0.0, 0.0, 0.78)) | soft_body(collider, weights="{weights_expr}", steps=8, gravity=9.8, stiffness=0.85, margin=0.004)
"""
        obj_fb = WORK / "fb.obj"
        obj_f16 = WORK / "f16.obj"
        obj_f32 = WORK / "f32.obj"
        d_fb, _ = run_bob(make_script(""), "--scene", "--out", str(obj_fb))
        d_f16, _ = run_bob(make_script("cc0_f16.nedo"), "--scene", "--out", str(obj_f16))
        d_f32, _ = run_bob(make_script("cc0_f32.nedo"), "--scene", "--out", str(obj_f32))

        for tag, data, obj_p in (("fallback", d_fb, obj_fb), ("f16", d_f16, obj_f16), ("f32", d_f32, obj_f32)):
            for part_name in ("collider", "cape", "cushion"):
                p = data["parts"][part_name]
                self.assertTrue(p["watertight"], f"{tag}/{part_name} not watertight: {p}")
                self.assertEqual(p.get("boundary_edges", 0), 0, f"{tag}/{part_name} boundary_edges")
                self.assertEqual(p.get("non_manifold_edges", 0), 0, f"{tag}/{part_name} non_manifold_edges")
            self.assertEqual(data["parts"]["cape"].get("components", 1), 2, f"{tag} expected 2 cloth layers")

            meshes = parse_obj_by_part(obj_p)
            col_v, col_t = meshes["collider"]
            for target in ("cape", "cushion"):
                msd = min_signed_dist(meshes[target][0], col_v, col_t)
                self.assertGreaterEqual(msd, 0.0, f"{tag}/{target} clipped collider: min_signed_dist={msd}")

        # Verify loaded .nedo weights actually influence vertex positions compared to fallback
        self.assertNotEqual(obj_fb.read_bytes(), obj_f16.read_bytes(), "f16 weights did not alter output")

    def test_02_determinism(self):
        """Two runs with the same .nedo weights must produce byte-identical OBJ output."""
        script = """
collider = sphere(0.26, segs=16, rings=10, at=(0, 0, 0.28))
_g = [[((x - 3.0) * 0.08, (y - 3.0) * 0.08, 0.58) for x in range(7)] for y in range(7)]
cape = sheet(rows=_g, t=0.01) | drape(collider, weights="cc0_f16.nedo", steps=8, layers=2)
"""
        a = WORK / "det_a.obj"
        b = WORK / "det_b.obj"
        run_bob(script, "--scene", "--out", str(a))
        run_bob(script, "--scene", "--out", str(b))
        self.assertEqual(a.read_bytes(), b.read_bytes(), "non-deterministic NeDO output")

    def test_03_collider_visible_without_scene(self):
        """Collider must remain visible in default render/visibility WITHOUT --scene (Onda 2.1 lesson)."""
        case_src = (ROOT / "bench" / "cases" / "188_nedo_cloth.pipe").read_text()
        data, _ = run_bob(case_src, "--visibility")
        vis = data["visibility"]["parts"]
        for name in ("collider", "cape", "cushion"):
            self.assertIn(name, vis, f"missing {name} in visibility")
            self.assertGreater(vis[name]["visible_pixels"], 0, f"{name} hidden without --scene: {vis}")

    def test_04_security_path_traversal_and_size(self):
        """Rejects absolute paths, .., \\, :, bad extension, and files > 2 MB."""
        bad_paths = [
            "/etc/passwd",
            str(self.w_f16),  # absolute path starts with /
            "../cc0_f16.nedo",
            "sub/../cc0_f16.nedo",
            "sub\\\\cc0_f16.nedo",
            "C:cc0_f16.nedo",
            "wrong_ext.bin",
            ".nedo",
        ]
        for bp in bad_paths:
            script = f"""
c = sphere(0.3)
p = icosphere(0.12, 1, at=(0,0,0.5)) | drape(c, weights="{bp}", steps=2)
"""
            err, _ = run_bob(script, expect_ok=False)
            self.assertTrue("unsafe" in err.lower() or "error" in err.lower(), f"unexpected error for {bp}: {err}")

        # Oversized (> 2 MB) file
        big = WORK / "oversized.nedo"
        big.write_bytes(b"NEDO" + b"\x00" * (2 * 1024 * 1024 + 64))
        script_big = """
c = sphere(0.3)
p = icosphere(0.12, 1, at=(0,0,0.5)) | drape(c, weights="oversized.nedo", steps=2)
"""
        err, _ = run_bob(script_big, expect_ok=False)
        self.assertIn("2 MB", err, f"expected 2 MB error, got: {err}")

    def test_05_corrupt_magic_version_crc_nan_inf(self):
        """Rejects corrupted magic, unsupported version, bad CRC32, and NaN/Inf weights."""
        raw = bytearray(self.w_f32.read_bytes())

        # Bad magic
        bad_magic = WORK / "bad_magic.nedo"
        b = bytearray(raw)
        b[0:4] = b"NOPE"
        bad_magic.write_bytes(b)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_magic.nedo", steps=2)', expect_ok=False)
        self.assertIn("magic", err.lower())

        # Bad version
        bad_ver = WORK / "bad_ver.nedo"
        b = bytearray(raw)
        struct.pack_into("<H", b, 4, 2)
        bad_ver.write_bytes(b)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_ver.nedo", steps=2)', expect_ok=False)
        self.assertIn("version", err.lower())

        # Bad CRC
        bad_crc = WORK / "bad_crc.nedo"
        b = bytearray(raw)
        b[40] ^= 0x55
        bad_crc.write_bytes(b)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_crc.nedo", steps=2)', expect_ok=False)
        self.assertIn("crc", err.lower())

        # NaN weight with valid CRC (f32)
        bad_nan = WORK / "bad_nan.nedo"
        b = bytearray(raw)
        struct.pack_into("<f", b, 32, float("nan"))
        struct.pack_into("<I", b, 24, zlib.crc32(bytes(b[32:])) & 0xFFFFFFFF)
        bad_nan.write_bytes(b)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_nan.nedo", steps=2)', expect_ok=False)
        self.assertIn("nan", err.lower())

        # Inf weight with valid CRC (f16)
        raw16 = bytearray(self.w_f16.read_bytes())
        bad_inf = WORK / "bad_inf.nedo"
        struct.pack_into("<H", raw16, 32, 0x7C00)  # +Inf in IEEE binary16
        struct.pack_into("<I", raw16, 24, zlib.crc32(bytes(raw16[32:])) & 0xFFFFFFFF)
        bad_inf.write_bytes(raw16)
        err, _ = run_bob('c = sphere(0.3)\np = icosphere(0.1,1,at=(0,0,0.5)) | drape(c, weights="bad_inf.nedo", steps=2)', expect_ok=False)
        self.assertIn("nan", err.lower())

    def test_06_performance_under_30ms(self):
        """Verifies solver + NeDO inference eval time stays < 30 ms (median of 3 runs)."""
        script_fb = (ROOT / "bench" / "cases" / "188_nedo_cloth.pipe").read_text()
        script_nn = """
collider = sphere(0.28, segs=18, rings=10, at=(0, 0, 0.30))
_g = [[((x - 3.5) * 0.065, (y - 3.5) * 0.065, 0.60) for x in range(8)] for y in range(8)]
cape = sheet(rows=_g, t=0.012) | drape(collider, weights="cc0_f16.nedo", steps=8, gravity=9.8, stiffness=0.8, margin=0.004, layers=1)
"""
        times_fb = []
        times_nn = []
        for _ in range(3):
            d_fb, _ = run_bob(script_fb, "--full")
            times_fb.append(d_fb["eval_ms"])
            d_nn, _ = run_bob(script_nn, "--full")
            times_nn.append(d_nn["eval_ms"])
        med_fb = sorted(times_fb)[1]
        med_nn = sorted(times_nn)[1]
        print(f"PERF eval_ms: 188_nedo_cloth={med_fb:.2f}ms, nedo_110k_f16={med_nn:.2f}ms")
        self.assertLess(med_fb, 30.0, f"188_nedo_cloth too slow: {med_fb:.2f} ms")
        self.assertLess(med_nn, 30.0, f"nedo 110K f16 inference too slow: {med_nn:.2f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
