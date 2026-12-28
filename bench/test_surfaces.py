"""Single-layer primitives, winding, patterns, topology and export contracts."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
GRID = "[[(0,0,0),(1,0,0),(2,0,0)],[(0,1,1),(1,1,0),(2,1,1)]]"
RING = "[(0,0),(1,0),(1,1),(0,1)]"


class Surfaces(unittest.TestCase):
    def evaluate(self, expr, *args, error=None):
        p = subprocess.run([BOB, "eval", "--strict", "--full", *args, "-"], text=True,
                           input=expr + "\n", capture_output=True, timeout=10)
        self.assertEqual(p.returncode, int(error is not None), (expr, p.stdout, p.stderr))
        result = json.loads(p.stdout)
        if error is not None:
            self.assertIn(error, result["error"])
        else:
            return result["parts"]["result"]

    def surface(self, expr, verts, faces, boundary):
        p = self.evaluate(expr)
        self.assertFalse(p["watertight"])
        self.assertEqual((p["verts"], p["faces"], p["boundary_edges"]), (verts, faces, boundary))
        self.assertEqual(p["non_manifold_edges"], 0)
        self.assertIsNone(p["volume"])
        self.assertIsNone(p["genus"])
        return p

    def test_plane(self):
        p = self.surface("plane(2,3,t=0)", 4, 1, 4)
        self.assertEqual((p["tris"], p["surface_area"]), (2, 6))
        self.assertEqual(p["bbox_min"], [-1, -1.5, 0])

    def test_sheet(self):
        self.surface(f"sheet({GRID},t=0)", 6, 2, 6)
        self.surface("sheet([[(0,0,z),(1,0,z),(1,1,z)] for z in range(3)],t=0,wrap_u=true)", 9, 6, 6)

    def test_uncapped(self):
        for expr, n in [("cylinder(1,2,axis=x,segs=8,cap=none)", 8),
                        ('tube([(0,0,0),(1,1,1)],segs=10,cap="none")', 10),
                        (f"sweep({RING},[(0,0,0),(0,0,1)],cap=none)", 4),
                        (f"loft([(0,{RING}),(2,{RING})],cap=none)", 4),
                        ("loft([[(0,0,z),(1,0,z),(1,1,z)] for z in range(2)],cap=none)", 3)]:
            with self.subTest(expr=expr):
                self.surface(expr, n*2, n, n*2)

    def test_original_solids(self):
        self.assertEqual(self.evaluate("plane(1)")["volume"], 0.001)
        for expr in [f"sheet({GRID})", "cyl(1,2)", "tube([(0,0,0),(1,0,0)],cap=round)",
                     f"loft([(0,{RING}),(2,{RING})])", "plane(2,2,t=0.1) | cut(cyl(0.1,1))"]:
            with self.subTest(expr=expr):
                self.assertTrue(self.evaluate(expr)["watertight"])

    def test_patterns_keep_overlapping_cards(self):
        for expr in ["plane(t=0,at=[(0,0,0),(0.5,0,0)])", "plane(t=0) | array(2,(0.5,0,0))",
                     "plane(t=0) | radial(2,0.2)", "plane(t=0,at=(0.2,0,0)) | mirror(x)"]:
            with self.subTest(expr=expr):
                self.assertEqual(self.surface(expr, 8, 2, 8)["components"], 2)

    def test_modifiers(self):
        self.surface("plane(t=0) | flip() | rot(12,0,0) | smooth() | unwrap()", 4, 1, 4)
        self.surface("plane(t=0) | subsurf(1)", 9, 4, 8)

    def test_bad_args(self):
        for expr, msg in [("plane(t=-1)", "plane:"), (f"sheet({GRID},t=-1)", "sheet:"),
                          ("sheet([[(1,0,1)],[]],t=0)", "sheet:"),
                          ("sheet([[(x,0,0) for x in range(2)] for y in range(2)],t=0)", "grid"),
                          ("tube([(0,0,0),(0,0,1)],r=0,cap=none)", "radii"),
                          ("cyl(1,2,cap=round)", "cap="), ("cyl(1,2,cap=3)", "cap"),
                          ("tube([(0,0,0),(1,1,0)],closed=true,cap=none)", "open path"),
                          (f"loft([(0,{RING}),(2,{RING})],t=1,cap=none)", "t=0")]:
            with self.subTest(expr=expr):
                self.evaluate(expr, error=msg)

    def test_solid_ops(self):
        for expr in ["plane(t=0) | solidify(0.1)", "plane(t=0) | shell(0.2)", "volume(plane(t=0))",
                     "box(2) | cut(plane(t=0))", "plane(t=0) | intersect(box(2))",
                     "box(1) + plane(t=0)", "add([plane(t=0),box(1)])", "plane(t=0) | smooth_add(box(1))"]:
            with self.subTest(expr=expr):
                self.evaluate(expr, error="watertight solid")

    def test_formats(self):
        with TemporaryDirectory() as d:
            for ext in ["3mf", "step", "amf"]:
                path = Path(d, "card." + ext)
                self.evaluate("plane(t=0)", "--out", path, error="watertight")
                self.assertFalse(path.exists())
            for ext in ["glb", "obj"]:
                path = Path(d, "card." + ext)
                self.evaluate("plane(t=0)", "--out", path)
                result = subprocess.check_output([BOB, "inspect", "--json", path], timeout=10)
                p, = json.loads(result)["parts"].values()
                self.assertEqual((p["verts"], p["tris"], p["boundary_edges"]), (4, 2, 4))


if __name__ == "__main__":
    unittest.main()
