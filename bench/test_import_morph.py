"""Tests for safe import_mesh(), morph() and surface/socket attach()."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()

# Unit cube corners [0, 1]^3 with outward-wound faces.
CORNERS = [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
TRIS = [t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))]


def make_obj(scale=(1.0, 1.0, 1.0), with_uv=True):
    sx, sy, sz = scale
    lines = [f"v {x * sx:.4f} {y * sy:.4f} {z * sz:.4f}" for x, y, z in CORNERS]
    if with_uv:
        lines += [f"vt {x:.3f} {y:.3f}" for x, y, _ in CORNERS]
        lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in TRIS]
    else:
        lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in TRIS]
    return ("\n".join(lines) + "\n").encode()


def make_stl_binary(scale=(1.0, 1.0, 1.0)):
    sx, sy, sz = scale
    pts = [(x * sx, y * sy, z * sz) for x, y, z in CORNERS]
    out = bytearray(b"synthetic cc0 cube".ljust(80, b"\0"))
    out += struct.pack("<I", len(TRIS))
    for a, b, c in TRIS:
        out += struct.pack("<3f3f3f3fH", 0.0, 0.0, 0.0, *pts[a], *pts[b], *pts[c], 0)
    return bytes(out)


def make_glb(parts=(("one", (0.0, 0.0, 0.0)), ("two", (3.0, 0.0, 0.0)))):
    flat = [i for t in TRIS for i in t]
    data = b"".join(struct.pack("<3f", *p) for p in CORNERS) + struct.pack(f"<{len(flat)}H", *flat)
    split = 12 * len(CORNERS)
    nodes = [{"name": name, "mesh": 0, "translation": list(pos)} for name, pos in parts]
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": len(data)}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(CORNERS), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": len(flat), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteLength": split},
            {"buffer": 0, "byteOffset": split, "byteLength": len(data) - split},
        ],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    data += b"\0" * (-len(data) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data))
        + struct.pack("<I4s", len(text), b"JSON") + text
        + struct.pack("<I4s", len(data), b"BIN\0") + data
    )


class ImportMorphAttachTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def run_bob(self, *args, script=None, cwd=None):
        return subprocess.run(
            [BOB, *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=cwd or self.dir,
            timeout=30,
        )

    def eval_json(self, script, *, script_file=None, cwd=None, extra=()):
        if script_file is not None:
            p = Path(script_file)
            p.write_text(script)
            run = self.run_bob("eval", "--json", "--full", *extra, str(p), cwd=cwd or ROOT)
        else:
            run = self.run_bob("eval", "--json", "--full", *extra, "-", script=script, cwd=cwd or self.dir)
        self.assertEqual(run.returncode, 0, f"stderr={run.stderr}\nstdout={run.stdout}")
        return json.loads(run.stdout)

    def test_import_mesh_obj_glb_stl_and_resolution(self):
        obj_bytes = make_obj((1.0, 2.0, 3.0))
        stl_bytes = make_stl_binary((2.0, 1.0, 1.0))
        glb_bytes = make_glb()
        for b in (obj_bytes, stl_bytes, glb_bytes):
            self.assertLess(len(b), 5120)

        (self.dir / "a.obj").write_bytes(obj_bytes)
        (self.dir / "b.stl").write_bytes(stl_bytes)
        (self.dir / "c.glb").write_bytes(glb_bytes)

        # Script-dir resolution when executed from repo root CWD.
        scene = self.dir / "scene.pipe"
        out = self.eval_json(
            'o = import_mesh("a.obj", repair=true)\n'
            'oy = import_mesh("a.obj", yup=true)\n'
            's = import_mesh("b.stl", repair=true)\n'
            'g = import_mesh("c.glb", part="two")\n',
            script_file=scene,
            cwd=ROOT,
        )
        parts = out["parts"]
        self.assertTrue(parts["o"]["watertight"])
        self.assertAlmostEqual(parts["o"]["volume"], 6.0, places=4)
        # yup=true maps (x, y, z) -> (x, -z, y): [0..1, 0..2, 0..3] -> [0..1, -3..0, 0..2].
        self.assertAlmostEqual(parts["oy"]["bbox_min"][1], -3.0, places=4)
        self.assertAlmostEqual(parts["oy"]["bbox_max"][2], 2.0, places=4)
        self.assertTrue(parts["s"]["watertight"])
        self.assertAlmostEqual(parts["s"]["volume"], 2.0, places=4)
        # GLB node "two" translated by +3 in X (Y-up -> Z-up built into GLB reader).
        self.assertTrue(parts["g"]["watertight"])
        self.assertAlmostEqual(parts["g"]["bbox_min"][0], 3.0, places=4)
        self.assertAlmostEqual(parts["g"]["bbox_max"][0], 4.0, places=4)

        # CWD fallback: script in sub/ importing fixture in CWD.
        sub = self.dir / "sub"
        sub.mkdir()
        out_cwd = self.eval_json(
            'o = import_mesh("a.obj")\n',
            script_file=sub / "fallback.pipe",
            cwd=self.dir,
        )
        self.assertAlmostEqual(out_cwd["parts"]["o"]["volume"], 6.0, places=4)

    def test_import_mesh_path_security(self):
        (self.dir / "ok.obj").write_bytes(make_obj())
        (self.dir / "bad.txt").write_text("not a mesh\n")
        blocked = [
            ("", "unsafe path"),
            ("/etc/passwd.obj", "unsafe path"),
            ("/tmp/ok.obj", "unsafe path"),
            ("../ok.obj", "unsafe path"),
            ("sub/../ok.obj", "unsafe path"),
            ("C:ok.obj", "unsafe path"),
            ("sub\\\\ok.obj", "unsafe path"),
            ("bad.txt", "unsupported extension"),
            ("mesh.gltf", "unsupported extension"),
            ("mesh.3mf", "unsupported extension"),
            ("noext", "unsupported extension"),
        ]
        for bad, expected in blocked:
            with self.subTest(path=bad):
                run = self.run_bob("eval", "-", script=f'p = import_mesh("{bad}")\n')
                self.assertEqual(run.returncode, 1, f"expected failure for {bad}: {run.stdout}")
                self.assertIn(expected, run.stderr, f"path={bad} stderr={run.stderr}")

        # Raw NUL byte in script source path must also fail cleanly.
        proc = subprocess.run(
            [BOB, "eval", "-"],
            input=b'p = import_mesh("ok\x00.obj")\n',
            capture_output=True,
            cwd=self.dir,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 1)

    def test_morph_mesh_deltas_clamp_uv_and_errors(self):
        (self.dir / "cube.obj").write_bytes(make_obj((1.0, 1.0, 1.0), with_uv=True))
        glb_out = self.dir / "morphed.glb"
        out = self.eval_json(
            '_a = import_mesh("cube.obj")\n'
            '_b = _a | scale(2, 2, 2)\n'
            'm_half = _a | morph(_b, weight=0.5)\n'
            'm_over = _a | morph(_b, weight=2.0)\n'
            'm_clamped = _a | morph(_b, weight=2.0, clamp=true)\n'
            'm_zero = _a | morph(_b, weight=-1.0, clamp=true)\n'
            'm_delta = _a | morph([(0, 0, 1) for i in range(8)], weight=0.5)\n',
            extra=("--out", str(glb_out)),
        )
        parts = out["parts"]
        # 1 -> 2 at weight 0.5 gives [0..1.5]^3 (vol 3.375)
        self.assertTrue(parts["m_half"]["watertight"])
        self.assertAlmostEqual(parts["m_half"]["volume"], 1.5 ** 3, places=4)
        # unclamped weight 2.0 gives [0..3]^3 (vol 27)
        self.assertAlmostEqual(parts["m_over"]["volume"], 27.0, places=4)
        # clamped weight 2.0 -> 1.0 gives [0..2]^3 (vol 8)
        self.assertAlmostEqual(parts["m_clamped"]["volume"], 8.0, places=4)
        # clamped weight -1.0 -> 0.0 gives [0..1]^3 (vol 1)
        self.assertAlmostEqual(parts["m_zero"]["volume"], 1.0, places=4)
        # delta (0,0,1) * 0.5 shifts cube up by +0.5 preserving volume and UVs
        self.assertTrue(parts["m_delta"]["watertight"])
        self.assertAlmostEqual(parts["m_delta"]["bbox_min"][2], 0.5, places=4)
        self.assertAlmostEqual(parts["m_delta"]["bbox_max"][2], 1.5, places=4)
        self.assertIn(b"TEXCOORD_0", glb_out.read_bytes())

        # Errors: vertex count mismatch (mesh and deltas), non-finite weight/delta.
        for label, bad_script, msg in [
            ("mesh_mismatch", "a = box(1,1,1)\nb = cyl(0.5,1,segs=12)\nc = a | morph(b)\n", "mismatch"),
            ("delta_mismatch", "a = box(1,1,1)\nc = a | morph([(0,0,1),(0,0,1)])\n", "mismatch"),
            ("inf_weight", "a = box(1,1,1)\nb = box(2,2,2)\nc = a | morph(b, weight=1e308 * 10)\n", "finite"),
            ("inf_delta", "a = box(1,1,1)\nc = a | morph([(0,0,1e308*10) for i in range(8)])\n", "finite"),
        ]:
            with self.subTest(err=label):
                run = self.run_bob("eval", "-", script=bad_script)
                self.assertEqual(run.returncode, 1, f"{label}: {run.stdout}")
                self.assertTrue(
                    msg in run.stderr.lower() or "non-finite" in run.stderr.lower(),
                    f"{label}: stderr={run.stderr}",
                )

    def test_attach_surface_anchors_offset_rot_and_socket(self):
        out = self.eval_json(
            'host = box(2, 2, 2)\n'
            # Default at= top-center (0, 0, 1), anchor="bottom" -> box(0.4,0.4,0.6) sits z=[1.0, 1.6]
            'top_bot = box(0.4, 0.4, 0.6) | attach(host)\n'
            # anchor="center" + offset=0.2 -> z=[0.9, 1.5]
            'top_ctr = box(0.4, 0.4, 0.6) | attach(host, anchor="center", offset=0.2)\n'
            # anchor="top" -> z=[0.4, 1.0]
            'top_top = box(0.4, 0.4, 0.6) | attach(host, anchor="top")\n'
            # Side face +X (normal=(1,0,0)): +Z of part aligns to +X, so height 0.6 spans x=[1.0, 1.6]
            'side_x = box(0.4, 0.4, 0.6) | attach(host, at=(2, 0, 0), anchor="bottom", align_normal=true)\n'
            # align_normal=false keeps +Z upright at (1, 0, 0) with offset 0.1 along +X -> x=[0.9, 1.3], z=[0, 0.6]
            'side_no_align = box(0.4, 0.4, 0.6) | attach(host, at=(2, 0, 0), anchor="bottom", align_normal=false, offset=0.1)\n'
            # rot=(0, 0, 45) spins square 45 deg around Z -> width sqrt(2)*0.4 ~= 0.5657
            'top_rot = box(0.4, 0.4, 0.6) | attach(host, rot=(0, 0, 45))\n'
            # Rig / Pose socket attachment
            'rig = skeleton([("root", (0, 0, 0), (0, 0, 1), 0), ("arm", (0, 0, 1), (0, 0, 2), "root")])\n'
            'p = pose(rig, arm=(0, 90, 0), move=(1, 0, 0))\n'
            'sock = box(0.2, 0.2, 0.5) | attach(p, socket="arm", anchor="bottom", offset=0.1)\n'
        )
        parts = out["parts"]
        for name in ("top_bot", "top_ctr", "top_top", "side_x", "side_no_align", "top_rot", "sock"):
            self.assertTrue(parts[name]["watertight"], name)

        self.assertAlmostEqual(parts["top_bot"]["bbox_min"][2], 1.0, places=4)
        self.assertAlmostEqual(parts["top_bot"]["bbox_max"][2], 1.6, places=4)
        self.assertAlmostEqual(parts["top_ctr"]["bbox_min"][2], 0.9, places=4)
        self.assertAlmostEqual(parts["top_ctr"]["bbox_max"][2], 1.5, places=4)
        self.assertAlmostEqual(parts["top_top"]["bbox_min"][2], 0.4, places=4)
        self.assertAlmostEqual(parts["top_top"]["bbox_max"][2], 1.0, places=4)

        self.assertAlmostEqual(parts["side_x"]["bbox_min"][0], 1.0, places=4)
        self.assertAlmostEqual(parts["side_x"]["bbox_max"][0], 1.6, places=4)

        self.assertAlmostEqual(parts["side_no_align"]["bbox_min"][0], 0.9, places=4)
        self.assertAlmostEqual(parts["side_no_align"]["bbox_max"][0], 1.3, places=4)
        self.assertAlmostEqual(parts["side_no_align"]["bbox_min"][2], 0.0, places=4)
        self.assertAlmostEqual(parts["side_no_align"]["bbox_max"][2], 0.6, places=4)

        w_rot = parts["top_rot"]["bbox_max"][0] - parts["top_rot"]["bbox_min"][0]
        self.assertAlmostEqual(w_rot, 0.4 * (2.0 ** 0.5), places=4)

        # arm head is at (1, 0, 1); arm rotated +90 deg about Y points along +X; offset 0.1 -> x=[1.1, 1.6]
        self.assertAlmostEqual(parts["sock"]["bbox_min"][0], 1.1, places=4)
        self.assertAlmostEqual(parts["sock"]["bbox_max"][0], 1.6, places=4)
        self.assertAlmostEqual(parts["sock"]["bbox_min"][2], 0.9, places=4)
        self.assertAlmostEqual(parts["sock"]["bbox_max"][2], 1.1, places=4)

        # Socket error cases
        run_missing = self.run_bob("eval", "-", script='r = skeleton("biped")\nx = box(1,1,1) | attach(r)\n')
        self.assertEqual(run_missing.returncode, 1)
        self.assertIn("socket", run_missing.stderr)
        run_bad_bone = self.run_bob("eval", "-", script='r = skeleton("biped")\nx = box(1,1,1) | attach(r, socket="nope")\n')
        self.assertEqual(run_bad_bone.returncode, 1)
        self.assertIn("no bone", run_bad_bone.stderr)

    def test_case_186_watertight_and_perf(self):
        case = ROOT / "bench/cases/186_cc0_attach.pipe"
        fixture = ROOT / "bench/fixtures/cc0_mount.obj"
        self.assertLess(fixture.stat().st_size, 2048)

        t0 = time.perf_counter()
        run = self.run_bob("eval", "--json", "--full", str(case), cwd=ROOT)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads(run.stdout)
        self.assertTrue(data["ok"])
        for name, part in data["parts"].items():
            self.assertTrue(part["watertight"], f"{name} not watertight")
            self.assertGreater(part["volume"], 0.0)
        self.assertLess(data["elapsed_ms"], 20.0, f"eval took {data['elapsed_ms']:.2f} ms (wall {wall_ms:.2f} ms)")

    def test_attach_and_morph_keep_host_and_target_visible_without_scene(self):
        # Default render (NO --scene) of 186_cc0_attach.pipe must include host `pedestal`
        # alongside `cap` and `flange` (48 + 248 = 296 tris) and report positive visible pixels.
        case = ROOT / "bench/cases/186_cc0_attach.pipe"
        png = self.dir / "preview.png"
        run = self.run_bob(
            "eval", str(case), "--render", str(png), "--preview", "--fast",
            cwd=ROOT,
        )
        self.assertEqual(run.returncode, 0, f"stderr={run.stderr}\nstdout={run.stdout}")
        self.assertIn("tris=296", run.stdout, run.stdout)
        self.assertTrue(png.is_file() and png.stat().st_size > 100)

        vis = self.run_bob("eval", "--json", "--visibility", str(case), cwd=ROOT)
        self.assertEqual(vis.returncode, 0, vis.stderr)
        vparts = json.loads(vis.stdout)["visibility"]["parts"]
        for name in ("pedestal", "cap", "flange"):
            self.assertIn(name, vparts, vparts)
            self.assertGreater(vparts[name]["visible_pixels"], 0, f"{name} hidden in default scene")

        # morph() keeps its named target visible while still hiding the piped source part.
        vis_m = self.eval_json(
            'src = box(1, 1, 1)\n'
            'tgt = box(1, 1, 1, at=(3, 0, 0))\n'
            'out = src | morph(tgt, weight=0.5)\n',
            extra=("--visibility",),
        )["visibility"]["parts"]
        self.assertEqual(vis_m["src"]["visible_pixels"], 0)
        self.assertGreater(vis_m["tgt"]["visible_pixels"], 0)
        self.assertGreater(vis_m["out"]["visible_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
