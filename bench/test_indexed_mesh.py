"""Indexed polygons have user-defined winding and optional per-vertex UVs."""
import json
import os
from pathlib import Path
import subprocess
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
V = "[(0,0,0),(2,0,0),(2,1,0),(0,1,0)]"
UV = "[(0,0),(1,0),(1,1),(0,1)]"


class IndexedMesh(unittest.TestCase):
    def evaluate(self, expr, error=None):
        p = subprocess.run([BOB, "eval", "--full", "-"], text=True, input=expr + "\n",
                           capture_output=True, timeout=10)
        self.assertEqual(p.returncode, int(error is not None), (expr, p.stdout, p.stderr))
        data = json.loads(p.stdout)
        if error is not None:
            self.assertIn(error, data["error"])
        else:
            return data["parts"]["result"]

    def test_quad(self):
        p = self.evaluate(f"mesh(vertices={V},faces=[(0,1,2,3)],uvs={UV})")
        self.assertEqual((p["verts"], p["faces"], p["tris"]), (4, 1, 2))
        self.assertEqual((p["boundary_edges"], p["surface_area"]), (4, 2))
        self.assertIsNone(p["volume"])

    def test_shared_edge_and_placement(self):
        p = self.evaluate(f"mesh({V},[(0,1,2),(0,2,3)],{UV},at=(1,2,3)) | scale(2)")
        self.assertEqual((p["verts"], p["boundary_edges"], p["non_manifold_edges"]), (4, 4, 0))
        self.assertEqual(p["bbox_min"], [2, 4, 6])
        self.assertEqual(p["bbox_max"], [6, 6, 6])

    def test_concave(self):
        p = self.evaluate("mesh([(0,0,0),(2,0,0),(2,2,0),(1,1,0),(0,2,0)],[(0,1,2,3,4)])")
        self.assertEqual(p["tris"], 3)
        self.assertAlmostEqual(p["surface_area"], 3)

    def test_closed_tetrahedron(self):
        expr = "mesh([(0,0,0),(1,0,0),(0,1,0),(0,0,1)],[(0,2,1),(0,1,3),(1,2,3),(2,0,3)])"
        p = self.evaluate(expr)
        self.assertTrue(p["watertight"])
        self.assertAlmostEqual(p["volume"], 1/6)
        self.assertTrue(self.evaluate(expr + " | cut(box(0.25))")["watertight"])

    def test_indices(self):
        for faces, msg in [("[]", "nonempty"), ("[(0,1)]", "at least 3"),
                           ("[(0,1,2,1)]", "repeats"), ("[(0,1,-1)]", "integer"),
                           ("[(0,1,4)]", "integer"), ("[(0,1,1.5)]", "integer"),
                           ('[(0,1,"2")]', "integer"), ("[(0,1,2),(0,3,2)]", "winding")]:
            with self.subTest(faces=faces):
                self.evaluate(f"mesh({V},{faces})", msg)

    def test_bad_geometry(self):
        self.evaluate(f"mesh({V},[(0,1,2)])", "not used")
        self.evaluate(f"mesh({V},[(0,1,2,3),(3,2,1,0)])", "zero volume")
        self.evaluate("mesh([(0,0,0),(1,0,0),(2,0,0)],[(0,1,2)])", "degenerate")
        self.evaluate(f"mesh({V},[(0,2,1,3)])", "degenerate")
        self.evaluate("mesh([(0,0,0),(3,2,0),(0,2,0),(1,0,0)],[(0,1,2,3)])", "crosses")
        self.evaluate("mesh([(0,0,0),(1,0,0),(1,0,0),(0,1,0)],[(0,1,2,3)])", "degenerate")

    def test_bad_attributes(self):
        self.evaluate(f"mesh({UV},[(0,1,2,3)])", "vertex 0")
        self.evaluate(f"mesh({V},[(0,1,2,3)],{V})", "UV 0")
        self.evaluate(f"mesh({V},[(0,1,2,3)],[(0,0)])", "per vertex")

    def test_generated_indices(self):
        p = self.evaluate("mesh([(x,y,0) for y in range(5) for x in range(5)],"
                          "[(i,i+1,i+6,i+5) for i in range(20) if i%5 != 4])")
        self.assertEqual((p["verts"], p["faces"], p["boundary_edges"]), (25, 16, 16))


if __name__ == "__main__":
    unittest.main()
