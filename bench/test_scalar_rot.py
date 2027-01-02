"""A single rot= number turns about x, the same as rot(45), for shapes and inst()."""
import json
import os
from pathlib import Path
import subprocess
import unittest

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


def evaluate(source):
    result = subprocess.run(
        [str(BOB), "eval", "--json", "-"],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    return json.loads(result.stdout)


class ScalarRotation(unittest.TestCase):
    def assert_same_box(self, left, right):
        for key in ("faces", "watertight", "volume", "bbox_min", "bbox_max"):
            self.assertEqual(left[key], right[key])

    def test_shape_scalar_rot_matches_rot_operation(self):
        parts = evaluate(
            "scalar = box(1,2,3, rot=45)\n"
            "triple = box(1,2,3, rot=(45,0,0))\n"
            "op = box(1,2,3) | rot(45)\n"
        )["parts"]
        self.assert_same_box(parts["scalar"], parts["triple"])
        self.assert_same_box(parts["scalar"], parts["op"])

    def test_inst_scalar_rot_matches_triple_rot(self):
        base = "p = box(1,2,3)\n"
        scalar = evaluate(base + 'inst(p, at=[(0,0,0)], rot=45, name="s")\n')["parts"]["s_0"]
        triple = evaluate(base + 'inst(p, at=[(0,0,0)], rot=(45,0,0), name="s")\n')["parts"]["s_0"]
        self.assert_same_box(scalar, triple)


if __name__ == "__main__":
    unittest.main()
