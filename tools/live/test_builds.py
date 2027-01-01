#!/usr/bin/env python3
"""Run with python3 tools/live/test_builds.py. The integration tests use $BOB or bob on PATH."""

import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("bob_live", Path(__file__).with_name("bob-live.py"))
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


def scene(n=24):
    lines = ["tile%d = box(1) | move(%d,0,0) | mat(color=\"#fedcba\")" % (i, 3*i) for i in range(n)]
    return "\n".join(lines + ["camera((0,-4,8),(0,0,0))", "light((0,0,10), power=20)", "render(exposure=1)"]) + "\n"


def png(red):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes([red, 40, 80])*2)*2
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


OBJ = """v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
vt 0 0
vt 1 0
vt 0 1
f 1/1 3/3 2/2
f 1/1 2/2 4/3
f 1/1 4/2 3/3
f 2/1 3/2 4/3
"""


def contents(blob):
    """Compare reachable geometry and materials, independent of buffer packing or deduplication."""
    n = struct.unpack_from("<I", blob, 12)[0]
    doc, binary = json.loads(blob[20:20+n]), blob[28+n:]

    def data(i):
        view = doc["bufferViews"][i]
        start = view.get("byteOffset", 0)
        return binary[start:start + view["byteLength"]]

    def values(i):
        a = dict(doc["accessors"][i])
        return data(a.pop("bufferView")), a

    for mat in doc["materials"]:
        for obj in (mat, mat["pbrMetallicRoughness"], *mat.get("extensions", {}).values()):
            for key, value in obj.items():
                if key.endswith("Texture"):
                    image = doc["images"][doc["textures"][value["index"]]["source"]]
                    value["index"] = data(image["bufferView"])
    meshes = []
    for mesh in doc["meshes"]:
        p, = mesh["primitives"]
        meshes.append((mesh["name"], {k: values(i) for k, i in p["attributes"].items()},
                       values(p["indices"]), doc["materials"][p["material"]]))
    return (meshes, doc["nodes"], doc["scenes"], doc.get("cameras"), doc.get("extensions"),
            sorted(doc.get("extensionsUsed", ())), len(doc.get("images", ())))


class Safety(unittest.TestCase):
    def test_restrict_language_and_keep_global_settings(self):
        src = "world(strength=.4)\n" + scene()
        groups = live.static_groups(src, 4)
        self.assertEqual(len(groups), 4)
        self.assertIn("camera(", groups[0][1])
        for _, text, _ in groups[1:]:
            self.assertNotRegex(text, "world|camera|light|render")
        self.assertEqual(len(live.static_groups(scene(8), 4)), 1)
        self.assertEqual(len(live.static_groups(src, 1)), 1)
        for expr in ("box(i)", "box(frame)", "load(path)", "load('a.glb')", "load('/tmp/a.obj')",
                     "load('../a.obj')", "load('a.obj', file='b.obj')", "load('a.obj' path=x)",
                     "box(1) | mat(texture=file)", "box(1) | mat(rough=.5texture=x)", "box(1) | fur(export=20)",
                     "box(1) | cut(tile1)", "box(1); tile2=box(3)", "box(1) | move(0, time, 0)",
                     "plane(1,1,t=0) | cloth()", "sphere(.2) | soft()", "morph(_face, blink=.2)",
                     "box(1) | sculpt([])", 'tree("oak", 6)', 'box(1) | leaves("ivy")'):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                live.static_groups(src.replace("box(1)", expr, 1), 4)
        for add in ("tile1=box(1)", "world(hdri='foo.hdr')", "render(frames=2)", "include('x.pipe')",
                    "smooth(45)", "units('cm')", "fluid(tile0)", "push(tile1)", "hinge(tile0, tile1)"):
            with self.subTest(add=add), self.assertRaises(ValueError):
                live.static_groups(src + add, 4)

    def test_disposable_cache(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(live.build_cache(d, "test"))
            rows = {bytes(32): (b"glTF", {})}
            live.save_build(path, rows)
            self.assertEqual(live.read_build(path), rows)
            raw = path.read_bytes()
            for bad in (raw[:-1], raw + b"!", raw[:25] + b"!" + raw[26:], b""):
                path.write_bytes(bad)
                self.assertEqual(live.read_build(path), {})
            self.assertEqual(list(Path(d).iterdir()), [path])

    def test_only_known_input_contents_may_be_reused(self):
        src = scene().replace("box(1)", 'load("mesh.obj")', 1)
        groups = live.static_groups(src, 4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            engine, asset = root / "engine", root / "mesh.obj"
            engine.write_bytes(b"MZtest1")
            asset.write_text(OBJ)
            with patch.object(live.mcp, "find_bob", return_value=([str(engine)], "native")):
                def keys():
                    return live.build_keys(folder, groups, live.Run())

                first = keys()
                engine.write_bytes(b"MZtest2")
                self.assertTrue(set(first).isdisjoint(keys()))
                asset.write_bytes(b" " * (256 * 1024 - 3) + b"mtllib a.mtl")
                self.assertRaises(ValueError, keys)
                asset.unlink()
                self.assertRaises(OSError, keys)
            with patch.object(live.mcp, "find_bob", return_value=([str(engine)], "wsl")):
                self.assertRaises(ValueError, keys)

    def test_cancel_stops_group_processes(self):
        ready = threading.Barrier(3)
        parent = live.Run()
        groups = live.static_groups(scene(), 2)
        stopped = []

        class Child(live.Run):
            def __init__(self):
                super().__init__()
                self.event = threading.Event()

            def stop(self):
                super().stop()
                self.event.set()

        def evaluate(child, text):
            ready.wait(timeout=5)
            if child.event.wait(5):
                stopped.append(True)
                raise live.mcp.Cancelled()
            raise AssertionError("child did not stop")

        preview = type("Preview", (), {"evaluate": staticmethod(evaluate)})
        builds = live.Builds(2, None, "test")

        def cancel():
            ready.wait(timeout=5)
            parent.stop()

        with patch.object(live, "Run", Child):
            thread = threading.Thread(target=cancel)
            thread.start()
            with self.assertRaises(live.mcp.Cancelled):
                builds.fill(preview, parent, groups, [b"a", b"b"], {}, [0, 1])
            thread.join(timeout=5)
        self.assertEqual(stopped, [True, True])
        self.assertFalse(parent.children)


class Native(unittest.TestCase):
    def setUp(self):
        cmd, mode = live.mcp.find_bob()
        if mode != "native" or not cmd or not os.path.isabs(cmd[0]):
            self.skipTest("needs a native bob executable")
        with open(cmd[0], "rb") as f:
            if f.read(2) == b"#!":
                self.skipTest("needs a native bob executable")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.preview = live.Preview(str(self.root / "scene.pipe"), folder.name)
        self.addCleanup(self.preview.close)

    def open(self):
        p = self.preview
        p.builds = live.Builds(4, str(self.root), p.id)

    def build(self, src):
        p = self.preview
        p.job = live.Run()
        with patch.object(p, "evaluate", wraps=p.evaluate) as evaluate:
            p.build(p.job, src)
        self.assertEqual(p.state["status"], "ok", p.state.get("error"))
        self.assertEqual(p.good, src)
        return evaluate.call_count

    def compare(self, src):
        p = self.preview
        model, report = p.evaluate(live.Run(), src)
        self.assertEqual(contents(model), contents(p.model))
        self.assertEqual(list(p.state["parts"]), list(report["parts"]))
        for name, part in p.state["parts"].items():
            self.assertEqual(part, {k: report["parts"][name][k] for k in ("faces", "watertight")})
        self.assertEqual(p.state["warnings"], report.get("warnings", []))

    def test_default_incremental_reopen_and_diagnostics(self):
        p = self.preview
        src = scene() + "# private comment\n"
        self.assertEqual(self.build(src), 1)
        self.assertFalse(list(self.root.iterdir()))
        self.open()
        self.assertEqual(self.build(src), 4)
        self.compare(src)
        src = src.replace("tile9 = box(1)", "tile9 = box(2)")
        self.assertEqual(self.build(src), 1)
        self.compare(src)
        path = Path(p.builds.path)
        self.assertNotIn(b"private comment", path.read_bytes())
        self.open()
        self.assertEqual(self.build(src), 0)
        path.write_bytes(path.read_bytes()[:-3])
        self.open()
        self.assertEqual(self.build(src), 4)
        good = p.model
        p.job = live.Run()
        p.build(p.job, src.replace("tile11 = box(1)", "tile11 = box(-1)"))
        self.assertEqual(p.state["status"], "error")
        self.assertIn("line 12", p.state["error"]["message"])
        self.assertEqual((p.good, p.model), (src, good))

        # A transient typo must not evict the last successful groups.
        self.assertEqual(self.build(src), 0)

    def test_cross_group_gap_and_camera_edit(self):
        src = scene(8).replace("move(12,0,0)", "move(10.01,0,0)")
        self.preview.builds = live.Builds(4, None, self.preview.id)
        self.assertEqual(self.build(src), 1)
        self.assertIn("almost touch", " ".join(self.preview.state["warnings"]))
        self.compare(src)
        src = scene().replace("camera((0,-4,8),(0,0,0))", "camera((0,-4,8),(0,0,0), roll=12)")
        self.assertEqual(self.build(src), 4)
        self.compare(src)
        src = src.replace("roll=12", "roll=24")
        self.assertEqual(self.build(src), 1)
        self.compare(src)

    def test_asset_changed_during_build(self):
        path = self.root / "part.obj"
        path.write_text(OBJ, encoding="utf-8")
        src = scene().replace("box(1)", 'load("part.obj")', 1)
        self.open()
        p = self.preview
        native = p.evaluate

        def worker(job, text):
            result = native(job, text)
            if text != src and "load(" in text:
                path.write_text(OBJ.replace("v 1", "v 2"), encoding="utf-8")
            return result

        p.job = live.Run()
        with patch.object(p, "evaluate", side_effect=worker) as calls:
            p.build(p.job, src)
            self.assertEqual(calls.call_args.args[1], src)
        self.assertFalse(Path(p.builds.path).exists())
        self.compare(src)

    def test_changed_inputs_and_rebased_textures(self):
        self.open()
        src = scene()
        for n, red in ((0, 100), (12, 200)):
            (self.root / ("%d.png" % n)).write_bytes(png(red))
            src = src.replace("tile%d = box(1)" % n,
                              'tile%d = load("part.obj") | mat(texture="%d.png")' % (n, n))
        path = self.root / "part.obj"
        path.write_text(OBJ, encoding="utf-8")
        self.assertEqual(self.build(src), 4)
        self.compare(src)
        old = path.stat()
        path.write_text(OBJ.replace("v 1", "v 2"), encoding="utf-8")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        self.open()
        self.assertEqual(self.build(src), 2)
        self.compare(src)
        (self.root / "12.png").write_bytes(png(111))
        self.assertEqual(self.build(src), 1)
        self.compare(src)
        self.assertFalse(list(Path(self.preview.tmp).iterdir()))

    def test_worker_warning_or_bad_model_retries_the_original(self):
        p = self.preview
        self.open()
        src = scene()
        native = p.evaluate
        for warning in (True, False):
            def worker(job, text):
                blob, report = native(job, text)
                if text != src:
                    if warning:
                        report["warnings"] = ["check the whole scene"]
                    else:
                        blob = blob[:-1]
                return blob, report

            p.job = live.Run()
            with patch.object(p, "evaluate", side_effect=worker) as calls:
                p.build(p.job, src)
                self.assertEqual(calls.call_args.args[1], src)
            self.assertEqual(p.state["status"], "ok")
            self.assertFalse(Path(p.builds.path).exists())
            self.compare(src)


if __name__ == "__main__":
    unittest.main()
