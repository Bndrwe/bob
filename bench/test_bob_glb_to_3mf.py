"""Exercise the tools-only converter on native Bob GLB and independent STL geometry."""
from collections import Counter
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "dist/bob-linux-x86_64")).resolve()
TOOL = ROOT / "tools/bob_glb_to_3mf.py"
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"


def canonical(triangle):
    a, b, c = (tuple(round(x, 6) for x in p) for p in triangle)
    return min((a, b, c), (b, c, a), (c, a, b))


def stl_faces(path, factor):
    data = path.read_bytes()
    n, = struct.unpack_from("<I", data, 80)
    assert len(data) == 84 + 50*n
    counts = Counter()
    for i in range(n):
        coords = struct.unpack_from("<12fH", data, 84 + i*50)[3:12]
        counts[canonical([tuple(x*factor for x in coords[j:j+3]) for j in (0,3,6)])] += 1
    return counts


def model_faces(path):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"3D/3dmodel.model", "[Content_Types].xml", "_rels/.rels"}
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
    assert model.get("unit") == "millimeter"
    triangles = Counter()
    objects = {p.get("id"): p for p in model.findall(CORE+"resources/"+CORE+"object")}
    palette, = model.findall(CORE+"resources/"+CORE+"basematerials")
    colors = {}
    for item in model.findall(CORE+"build/"+CORE+"item"):
        assert "transform" not in item.attrib
        part = objects.pop(item.get("objectid"))
        assert part.get("name") not in colors
        assert part.get("pid") == palette.get("id")
        colors[part.get("name")] = palette[int(part.get("pindex"))].get("displaycolor")
        mesh, = part.findall(CORE+"mesh")
        verts = [tuple(float(p.get(k)) for k in "xyz") for p in mesh.findall(CORE+"vertices/"+CORE+"vertex")]
        edges = Counter()
        for t in mesh.findall(CORE+"triangles/"+CORE+"triangle"):
            a, b, c = [int(t.get(k)) for k in ("v1","v2","v3")]
            assert min(a,b,c) >= 0 and max(a,b,c) < len(verts)
            triangles[canonical((verts[a], verts[b], verts[c]))] += 1
            edges.update(((a,b), (b,c), (c,a)))
        assert all(n == 1 and edges[b,a] == 1 for (a,b),n in edges.items())
    assert not objects
    return colors, triangles


class Bob3mf(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.glb = self.root / "source.glb"
        self.stl = self.root / "reference.stl"
        self.output = self.root / "converted.3mf"

    def export(self, script):
        return subprocess.run([str(BOB),"eval","--scene","--full","--out",str(self.glb),
                               "--out",str(self.stl),"-"], input=script, cwd=self.root, text=True,
                              capture_output=True, check=True, timeout=10)

    def convert(self, unit="mm", target=None, extra=()):
        return subprocess.run([sys.executable,str(TOOL),str(self.glb),str(target or self.output),
                               "--model-unit",unit,*extra], cwd=self.root, text=True,
                              capture_output=True, timeout=20)

    def accepted(self, script, unit, factor):
        self.export(script)
        run = self.convert(unit)
        self.assertEqual(run.returncode, 0, run.stderr)
        colors, actual = model_faces(self.output)
        self.assertEqual(actual, stl_faces(self.stl, factor))
        return colors

    def rejected(self, script, error):
        self.export(script)
        run = self.convert()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(error, run.stderr)
        self.assertFalse(self.output.exists())

    def test_named_assembly_triangle_order_and_srgb_palette(self):
        colors = self.accepted('units("mm"); body=box(18,14,6,at=(31,28,3))|color(1,0,0); '
                               'trim=box(6,14,6,at=(43.5,28,3))|color(0,0,1); '
                               'dense=box(4,4,3,at=(31,28,2.5))', "mm", 1)
        self.assertEqual(colors, {"body":"#FF0000", "trim":"#0000FF", "dense":"#E7E7E7"})
        copy = self.root / "copy.3mf"
        run = self.convert(target=copy)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.output.read_bytes(), copy.read_bytes())
        with ZipFile(self.output) as z:
            self.assertTrue(all(info.date_time == (1980,1,1,0,0,0) for info in z.infolist()))
        before = self.output.read_bytes()
        self.assertNotEqual(self.convert().returncode, 0)
        self.assertEqual(before, self.output.read_bytes())

    def test_mixed_packed_index_widths_preserve_stock_3mf(self):
        self.export('units("mm"); left=box(2); right=box(3,at=(5,0,0))')
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = self.glb.read_bytes()
        length, = struct.unpack_from("<I", raw, 12)
        end = 20 + length
        doc = json.loads(raw[20:end])
        data = raw[end+8:]
        index = doc["meshes"][0]["primitives"][0]["indices"]
        acc = doc["accessors"][index]
        if acc["componentType"] == 5123:
            # A compact input binary already uses u16 for the first box.
            index = doc["meshes"][1]["primitives"][0]["indices"]
            acc = doc["accessors"][index]
            old, new, kind = "<H", "<I", 5125
        else:
            old, new, kind = "<I", "<H", 5123
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stop = start + acc["count"] * struct.calcsize(old)
        packed = b"".join(struct.pack(new, i) for i, in struct.iter_unpack(old, data[start:stop]))
        acc.update(componentType=kind, bufferView=len(doc["bufferViews"]))
        acc.pop("byteOffset", None)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(packed)})
        data += packed
        doc["buffers"][0]["byteLength"] = len(data)

        def write():
            meta = json.dumps(doc).encode()
            meta += b" " * (-len(meta) % 4)
            binary = data + b"\0" * (-len(data) % 4)
            self.glb.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28+len(meta)+len(binary),
                                            len(meta), b"JSON")
                                 + meta + struct.pack("<I4s", len(binary), b"BIN\0") + binary)

        write()
        mixed = self.root / "mixed.3mf"
        result = self.convert(target=mixed)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(mixed.read_bytes(), self.output.read_bytes())

        for wrong in (5121, 5122, 5126):
            with self.subTest(component=wrong):
                acc["componentType"] = wrong
                write()
                target = self.root / "invalid.3mf"
                result = self.convert(target=target)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("index component type", result.stderr)
                self.assertFalse(target.exists())

    def test_nested_pivots_and_shared_mesh_placements_with_units(self):
        script = ('units("cm"); _crate=box(.5,.25,.5,at=(0,0,.25)); '
                  'inst(_crate, at=[(0,0,0),(1,2,0)]); '
                  'part=box(.25,.5,.25,at=(3,2,0)); '
                  'group("parent",["part"],pivot=(1,1,1)); '
                  'group("parent/children",["crate"],pivot=(2,-1,0))')
        self.assertEqual(set(self.accepted(script,"cm",10)), {"crate_0","crate_1","part"})

    def test_empty_leaf_and_separate_baked_mirrors(self):
        self.assertEqual(set(self.accepted('units("mm"); mirrored=box(4,4,2,at=(0,8,1))|mirror(y); '
                                          'empty=box(1)|cut(box(2)); '
                                          'light("point",at=(1,2,3),power=3); camera((1,2,3),(0,0,0))',
                                          "mm",1)), {"mirrored"})

    def test_refuses_ambiguous_weld_and_nontranslation_instances(self):
        fixture = ROOT / "bench/cases/17_mirror_diamond_edge.pipe"
        self.rejected(fixture.read_text(encoding="utf-8"), "ambiguous coincident edges")
        self.rejected('units("mm"); _p=box(4,2,2); inst(_p, at=[(0,0,0),(6,0,0)],rot=(0,0,90))',
                      "translation-only")

    def test_refuses_nonfinite_coordinates_and_empty_scene(self):
        self.rejected('units("mm"); part=box(2,3,4,at=(1e308*1e308,0,0))',
                      "nonfinite coordinates")
        self.rejected('print(1)', "no")
        self.assertFalse(self.output.exists())

    def test_refuses_wrong_profile_units_and_truncated_glb(self):
        self.export('part=box(2)')
        raw = self.glb.read_bytes()
        self.assertNotEqual(self.convert("unknown").returncode, 0)
        result = subprocess.run([sys.executable, str(TOOL), str(self.glb), str(self.output)],
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--model-unit", result.stderr)
        self.glb.write_bytes(raw[:-1])
        result = self.convert()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GLB", result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
