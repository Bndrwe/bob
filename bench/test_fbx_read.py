"""Run with BOB_FBX_READ=1 BOB=/path/to/bob-fbx-read python3 bench/test_fbx_read.py."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import test_fbx as fbx


def corners(doc):
    mesh, = doc.get("Geometry", "Mesh")
    points = mesh.value("Vertices")
    uv = mesh["LayerElementUV"]
    coords = uv.value("UV")
    result = []
    for i, j in zip(mesh.value("PolygonVertexIndex"), uv.value("UVIndex"), strict=True):
        if i < 0:
            i = ~i
        result.append(tuple(round(x, 6) for x in points[3*i:3*i+3] + coords[2*j:2*j+2]))
    return sorted(result)


@unittest.skipUnless(os.environ.get("BOB_FBX_READ"), "optional reader build")
class TestFbxRead(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def cli(self, *args, script="", error=None):
        p = subprocess.run([fbx.BOB, *args], input=script, text=True, capture_output=True, cwd=self.root)
        if error is not None:
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertIn(error, p.stderr)
        else:
            self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def make(self, script, *opts):
        self.cli("eval", "--scene", "--out", "a.fbx", *opts, "-", script=script)
        return fbx.Document((self.root / "a.fbx").read_bytes())

    def back(self):
        self.cli("convert", "a.fbx", "b.fbx")
        return fbx.Document((self.root / "b.fbx").read_bytes())

    def positions(self, expr):
        self.cli("eval", "--out", "sample.obj", "-", script="sample=" + expr)
        return [tuple(map(float, s.split()[1:])) for s in (self.root / "sample.obj").read_text().splitlines()
                if s.startswith("v ")]

    def test_units_uv_and_inspect(self):
        doc = self.make('units("mm")\nblock=box(10,20,30) | unwrap(margin=0.03)')
        part = json.loads(self.cli("inspect", "--json", "a.fbx"))["parts"]["block"]
        self.assertEqual(part["bbox_max"], [0.005, 0.01, 0.015])
        self.assertEqual(corners(self.back()), corners(doc))
        self.assertAlmostEqual(max(p[2] for p in self.positions('load("a.fbx",to="mm")')), 15)

    def test_skin_and_clips(self):
        source = 'clips(a=1,b=0.5,once=["a","b"])\n' + fbx.RIG
        doc = self.make(source, "--fps", "8")
        info = json.loads(self.cli("inspect", "--json", "a.fbx"))["fbx"]
        self.assertEqual(info["joints"], ["arm", "hand"])
        self.assertEqual(info["clips"], {"a": 1, "b": 0.5})
        back = self.back()
        self.assertEqual([s.label for s in back.get("AnimationStack")], ["a", "b"])
        self.assertEqual(len(back.get("Deformer", "Skin")), 2)
        old, new = (d.get("Deformer", "Cluster") for d in (doc, back))
        for a, b in zip(old, new, strict=True):
            self.assertEqual(a.value("Indexes"), b.value("Indexes"))
            for x, y in zip(a.value("Weights"), b.value("Weights"), strict=True):
                self.assertAlmostEqual(x, y)
        self.cli("convert", "a.fbx", "b.glb")
        data = (self.root / "b.glb").read_bytes()
        glb = json.loads(data[20:20+struct.unpack_from("<I", data, 12)[0]])
        self.assertEqual([a["name"] for a in glb["animations"]], ["a", "b"])
        self.assertTrue(glb["skins"])

    def test_pose_selection(self):
        self.make('clips(go=1,stay=1,once=["go","stay"])\n' + fbx.RIG.replace(
            "move=(0,t,0)", 'move=(0,t if clip=="go" else 0,0)'))
        for clip, expected in (("go", 0.5), ("stay", 0)):
            pts = self.positions(f'load("a.fbx",part="forearm",clip="{clip}",time=0.5)')
            self.assertAlmostEqual(min(z for _, _, z in pts), 0)
            self.assertAlmostEqual(min(y for _, y, z in pts if z < 0.01), expected-0.1, places=5)

    def test_named_shape_before_skin(self):
        self.make('shift=0\n' + fbx.RIG.replace("move(0,0,2)", "move(shift,0,2)") +
                  'render(frames=8,fps=8)', "--shape", "shift=0.25")
        info = json.loads(self.cli("inspect", "--json", "a.fbx"))["fbx"]
        self.assertEqual(info["shapes"], ["shift"])
        shape, = self.back().get("Geometry", "Shape")
        self.assertEqual(shape.label, "shift")
        for weight in (0, 0.5, 1):
            pts = self.positions(f'load("b.fbx",part="palm",time=0.5,shape="shift",weight={weight})')
            self.assertAlmostEqual(max(x for x, _, _ in pts), 0.1+0.25*weight)

    def test_keyed_deformation(self):
        self.make('part=box(1)+(box(1) | move(2+t,0,0))\nrender(frames=4,fps=4)')
        self.assertTrue(self.back().get("Geometry", "Shape"))
        for file in ("a.fbx", "b.fbx"):
            pts = self.positions(f'load("{file}",time=0.5)')
            self.assertAlmostEqual(max(x for x, _, _ in pts), 3.0, places=5)

    def test_bad_selectors(self):
        self.make(fbx.RIG)
        for arg, why in [("", "choose part"), (',part="missing"', "unknown mesh"),
                         (',clip="missing"', "unknown clip"), (',shape="missing"', "unknown blend shape"),
                         (',weight=1', "weight needs shape")]:
            self.cli("eval", "-", script=f'x=load("a.fbx"{arg})', error=why)

    def test_initial_shape_weight(self):
        self.make("shift=0\nblock=box(1) | move(shift,0,0)", "--shape", "shift=0.25")
        # A DCC can save its slider fully on. The exported basis must still
        # have the original size and position with the slider switched off.
        path = self.root / "a.fbx"
        data = path.read_bytes()
        for prefix in (b"DeformPercent", b"NumberS\x00\x00\x00\x00S\x01\x00\x00\x00A"):
            pattern = prefix + b"D" + struct.pack("<d", 0)
            self.assertEqual(data.count(pattern), 1)
            data = data.replace(pattern, prefix + b"D" + struct.pack("<d", 100))
        path.write_bytes(data)
        self.back()
        for file in ("a.fbx", "b.fbx"):
            pts = self.positions(f'load("{file}")')
            self.assertAlmostEqual(max(p[0] for p in pts), 0.75)
            pts = self.positions(f'load("{file}",shape="shift",weight=0)')
            self.assertAlmostEqual(max(p[0] for p in pts), 0.5)

    def test_ascii(self):
        (self.root / "a.fbx").write_text("""; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXVersion: 7400
}
Objects: {
    Geometry: 1, "Geometry::Triangle", "Mesh" {
        Vertices: *9 { a: 0,0,0,100,0,0,0,100,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
    }
    Model: 2, "Model::Triangle", "Mesh" {}
}
Connections: {
    C: "OO",1,2
    C: "OO",2,0
}
""")
        self.assertEqual(json.loads(self.cli("inspect", "--json", "a.fbx"))["parts"]["Triangle"]["tris"], 1)

    def test_truncated_input_preserves_output(self):
        self.make(fbx.BOX)
        path = self.root / "a.fbx"
        path.write_bytes(path.read_bytes()[:40])
        out = self.root / "keep.obj"
        out.write_bytes(b"keep")
        self.cli("convert", "a.fbx", "keep.obj", error="FBX:")
        self.assertEqual(out.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
