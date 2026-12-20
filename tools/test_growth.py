"""Exercise procedural surfaces through the CLI. No texture assets needed."""
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

BOB = sys.argv.pop(1) if len(sys.argv) > 1 else "bob"


def run(source, *options, success=True):
    result = subprocess.run([BOB, "eval", "--full", *options, "-"],
                            input=source, capture_output=True, text=True)
    if success != (result.returncode == 0):
        raise AssertionError((result.stdout, result.stderr))
    return json.loads(result.stdout) if success else result.stdout + result.stderr


class GrowthTests(unittest.TestCase):
    def test_grid(self):
        x = run("x = stem(sides=8,intervals=4,seed=1)")["parts"]["x"]
        self.assertEqual((x["verts"], x["tris"]), (45, 64))

    def test_invalid_part(self):
        self.assertIn("stem part", run('x = stem(part="bad")', success=False))

    def test_density_limit(self):
        self.assertIn("density", run('x = stem(part="wood",branches=4,density=500)', success=False))

    def test_wrong_ring_layout(self):
        msg = run('x = stem(part="wood",branches=3,sides=8)', "--height-map",
                  "missing.png", success=False)
        self.assertIn("128-sided", msg)

    def test_maps_need_profile(self):
        self.assertIn("height map", run('x = stem()', "--plant-maps", ".", success=False))

    def test_seeds_and_attributes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "tree.glb"
            hashes = []
            for seed in (12, 12, 13):
                run(f"x = stem(seed={seed},sides=8,intervals=6)", "--out", str(path))
                data = path.read_bytes()
                magic, version, total, size = struct.unpack_from("<4sIII", data)
                self.assertEqual((magic, version, total), (b"glTF", 2, len(data)))
                header = json.loads(data[20:20+size])
                prim = header["meshes"][0]["primitives"][0]
                for key in ("POSITION", "NORMAL", "TEXCOORD_0", "_PIGMENT"):
                    attr = header["accessors"][prim["attributes"][key]]
                    self.assertEqual(attr["count"], 63)
                hashes.append(hashlib.sha256(data).hexdigest())
            self.assertEqual(hashes[0], hashes[1])
            self.assertNotEqual(hashes[0], hashes[2])


if __name__ == "__main__":
    unittest.main()
