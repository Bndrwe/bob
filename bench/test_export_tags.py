#!/usr/bin/env python3
"""Regression for glTF extras; BOB=/path/to/bob python3 bench/test_export_tags.py."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "bazel-bin" / "bob")).resolve()
BASELINE = os.environ.get("BOB_BASELINE")


def json_chunk(data):
    magic, version, size, n, kind = struct.unpack_from("<5I", data)
    assert (magic, version, size, kind) == (0x46546C67, 2, len(data), 0x4E4F534A)
    return json.loads(data[20:20+n])


class ExportTags(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="bob-extras-")
        self.d = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def run_bob(self, text, flag="--scene", exe=BOB, succeed=True):
        src = self.d / "fixture.pipe"
        out = self.d / "fixture.glb"
        src.write_text(text, encoding="utf-8")
        if out.exists():
            out.unlink()
        p = subprocess.run([str(exe), "eval", flag, "--out", str(out), str(src)],
                           cwd=self.d, capture_output=True, text=True, timeout=120)
        if succeed:
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            data = out.read_bytes()
            return data, json_chunk(data), p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, text)
        self.assertFalse(out.exists(), "invalid script must not emit output")
        return p.stdout + p.stderr

    @staticmethod
    def nodes(obj):
        return {n["name"]: n for n in obj["nodes"] if "mesh" in n}

    @staticmethod
    def material_index(obj, node):
        return obj["meshes"][node["mesh"]]["primitives"][0]["material"]

    def test_scalar_extras_and_overrides(self):
        script = """
_p = box(1) | tag(node=[("unit_id", 42), ("label", "door"), ("visible", true)],
                  material=[("surface", "panel"), ("factor", -0.5)])
a = _p | mat("steel") | tag(node=[("unit_id", 0), ("label", "door copy")], material=[("factor", 0)])
b = _p | move(2,0,0)
"""
        _, obj, _ = self.run_bob(script)
        ns = self.nodes(obj)
        self.assertEqual(ns["a"]["extras"], {"unit_id": 0, "label": "door copy", "visible": True})
        self.assertEqual(ns["b"]["extras"], {"unit_id": 42, "label": "door", "visible": True})
        a = obj["materials"][self.material_index(obj, ns["a"])]["extras"]
        b = obj["materials"][self.material_index(obj, ns["b"])]["extras"]
        self.assertEqual(a, {"surface": "panel", "factor": 0})
        self.assertEqual(b, {"surface": "panel", "factor": -0.5})

    def test_material_identity_and_node_independence(self):
        script = """
a = box(1) | tag(node=[("part", "first")], material=[("rough_hint", 0.5), ("finish", "matte")])
b = box(1) | move(2,0,0) | tag(node=[("part", "second")], material=[("finish", "matte"), ("rough_hint", 0.5)])
c = box(1) | move(4,0,0) | tag(material=[("finish", "gloss"), ("rough_hint", 0.5)])
"""
        _, obj, _ = self.run_bob(script)
        ns = self.nodes(obj)
        a,b,c = [self.material_index(obj, ns[x]) for x in ("a","b","c")]
        self.assertEqual(a,b, "equal materials dedupe regardless of tag order or node tags")
        self.assertNotEqual(a,c, "different material extras must not dedupe")
        self.assertEqual(ns["a"]["extras"]["part"], "first")
        self.assertEqual(ns["b"]["extras"]["part"], "second")
        self.assertNotIn("extras", ns["c"])

    def test_instanced_parts_preserve_node_and_material_metadata(self):
        script = """
_p = box(1) | tag(node=[("category", "post")], material=[("rating", 3)])
inst(_p, at=[(0,0,0),(2,0,0),(4,0,0)], name="part")
"""
        _, obj, _ = self.run_bob(script)
        ns = self.nodes(obj)
        copies = [node for name,node in ns.items() if name.startswith("part_")]
        self.assertEqual(len(copies), 3)
        self.assertEqual(len({node["mesh"] for node in copies}), 1)
        for node in copies:
            self.assertEqual(node["extras"], {"category": "post"})
            mat = obj["materials"][self.material_index(obj,node)]
            self.assertEqual(mat["extras"], {"rating": 3})

    def test_instance_replacement_and_geometry_twins(self):
        script = """
_p = box(1) | tag(node=[("category","post")],material=[("finish","matte")])
inst(_p, at=[(0,0,0),(2,0,0),(4,0,0)], name="post")
post_1 = _p | move(2,0,0) | tag(node=[("category","replacement")],material=[("finish","gloss")])
inst(_p | tag(material=[("finish","satin")]), at=[(6,0,0),(8,0,0)], name="other")
"""
        _, obj, _ = self.run_bob(script)
        ns = self.nodes(obj)
        self.assertEqual(ns["post_0"]["mesh"], ns["post_2"]["mesh"])
        self.assertNotEqual(ns["post_0"]["mesh"], ns["post_1"]["mesh"])
        self.assertEqual(ns["other_0"]["mesh"], ns["other_1"]["mesh"])
        self.assertNotEqual(ns["post_0"]["mesh"], ns["other_0"]["mesh"])
        self.assertEqual(ns["post_1"]["extras"], {"category":"replacement"})
        self.assertEqual(ns["post_2"]["extras"], {"category":"post"})
        finishes = [obj["materials"][self.material_index(obj,ns[n])]["extras"]["finish"]
                    for n in ("post_0","post_1","other_0")]
        self.assertEqual(finishes,["matte","gloss","satin"])
        # Geometric twins can share index/normal accessors without sharing material.
        prim = [obj["meshes"][ns[n]["mesh"]]["primitives"][0] for n in ("post_0","post_1","other_0")]
        self.assertEqual(len({p["indices"] for p in prim}),1)
        self.assertEqual(len({p["material"] for p in prim}),3)

    def test_more_state_transform_uv_and_fur(self):
        script = """
_p = box(1) | tag(node=[("kind","sample")],material=[("finish","paint")])
a = _p | mat("steel") | rot(0,0,90) | unwrap()
b = _p | move(2,0,0) | fur(length=0.05, density=1, export=0)
"""
        _, obj, _ = self.run_bob(script)
        ns = self.nodes(obj)
        for n in ("a","b"):
            self.assertEqual(ns[n]["extras"], {"kind":"sample"})
            self.assertEqual(obj["materials"][self.material_index(obj,ns[n])]["extras"]["finish"], "paint")
    def test_existing_bob_shader_extras_coexist(self):
        _, obj, _ = self.run_bob('a=box(1)|mat(shader="checker",color=(0.2,0.3,0.4))|tag(material=[("finish","sealed")])\n')
        mat = obj["materials"][0]["extras"]
        self.assertEqual(mat["finish"], "sealed")
        self.assertIn("bob_shader", mat)
        self.assertIn("bob_color", mat)

    def test_merge_preserves_node_identity(self):
        script = """
a=box(1)|tag(node=[("part","one")],material=[("surface","panel")])
b=box(1)|move(2,0,0)
c=box(1)|move(4,0,0)
"""
        _, obj, report = self.run_bob(script, flag="--merge")
        ns = self.nodes(obj)
        self.assertIn("a", ns)
        self.assertEqual(ns["a"]["extras"], {"part":"one"})
        self.assertEqual(obj["materials"][self.material_index(obj,ns["a"])]["extras"], {"surface":"panel"})
        self.assertIn("merged",ns)
        self.assertIn("export tags",report)

    def test_untagged_and_empty_tag_noop(self):
        src = "a=box(1)|mat(\"steel\")\n"
        plain, obj, _ = self.run_bob(src)
        self.assertNotIn("extras", self.nodes(obj)["a"])
        self.assertNotIn("extras", obj["materials"][0])
        empty, _, _ = self.run_bob(src.strip()+"|tag()|tag(node=[],material=[])\n")
        self.assertEqual(plain, empty)
        if BASELINE:
            baseline, _, _ = self.run_bob(src, exe=Path(BASELINE).resolve())
            self.assertEqual(plain,baseline)

    def test_invalid_pairs_keys_and_values(self):
        cases = [
            'tag(node=42)',
            'tag(node=[2])',
            'tag(node=[("a",2,3)])',
            'tag(node=[(2,3)])',
            'tag(material=[("bob_shader","spoof")])',
            'tag(node=[("",1)])',
            'tag(node=[("x",[1,2,3])])',
            'tag(material=[("x",box(1))])',
            'tag(node=[("' + 'a'*65 + '",1)])',
            'tag(node=[("x","' + 'a'*1025 + '")])',
            'tag(node=[(str(i),i) for i in range(129)])',
        ]
        for op in cases:
            with self.subTest(op=op[:120]):
                report=self.run_bob("a=box(1)|"+op+"\n",succeed=False)
                self.assertIn("tag",report)

if __name__ == "__main__":
    unittest.main(verbosity=2)
