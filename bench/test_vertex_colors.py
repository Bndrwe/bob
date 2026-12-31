"""COLOR_0 of a GLB in load(), made here with the standard library."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()

# A cube of side 2 with four vertices of its own on each side, seen from outside.
CORNERS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
POSITIONS = [CORNERS[i] for q in QUADS for i in q]
INDICES = [s * 4 + i for s in range(6) for i in (0, 1, 2, 0, 2, 3)]
SIX = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
SIDES = [c for c in SIX for _ in range(4)]


def glb(colors, kind=5126, width=3, factor=None, stride=False, positions=POSITIONS, indices=INDICES, uvs=None):
    """The cube as one mesh with `colors`, one for each vertex; `factor` gives it a material."""
    code, top, size = {5126: ("f", 1, 4), 5121: ("B", 255, 1), 5123: ("H", 65535, 2)}[kind]
    values = [[v if kind == 5126 else round(v * top) for v in (*c, 1)[:width]] for c in colors]
    # An element of a vertex attribute starts at a multiple of 4.
    step = (width * size + 3) // 4 * 4 + (4 if stride else 0)
    parts = [b"".join(struct.pack("<3f", *p) for p in positions), struct.pack(f"<{len(indices)}H", *indices),
             b"".join(struct.pack(f"<{width}{code}", *v).ljust(step, b"\0") for v in values)]
    views, data = [], b""
    for p in parts:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(p)})
        data += p + b"\0" * (-len(p) % 4)
    if step != width * size:
        views[2]["byteStride"] = step
    primitive = {"attributes": {"POSITION": 0, "COLOR_0": 2}, "indices": 1}
    doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "cube"}],
           "meshes": [{"primitives": [primitive]}], "buffers": [{"byteLength": len(data)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
                         {"bufferView": 2, "componentType": kind, "count": len(values), "type": f"VEC{width}",
                          **({} if kind == 5126 else {"normalized": True})}]}
    if uvs:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": 8 * len(uvs)})
        data += b"".join(struct.pack("<2f", *t) for t in uvs)
        doc["buffers"][0]["byteLength"] = len(data)
        doc["accessors"].append({"bufferView": 3, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        primitive["attributes"]["TEXCOORD_0"] = 3
    if factor:
        primitive["material"] = 0
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": factor}}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def read(doc, buf, index):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt = {5123: "H", 5125: "I", 5126: "f"}[acc["componentType"]]
    n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
    step = view.get("byteStride", struct.calcsize(f"<{n}{fmt}"))
    return [struct.unpack_from(f"<{n}{fmt}", buf, start + i * step) for i in range(acc["count"])]


def effective_color(doc, buf, prim):
    """Mean colour of the equal-area triangles of the cube, including the material factor."""
    base = doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]
    if "COLOR_0" not in prim["attributes"]:
        return base
    rgb = read(doc, buf, prim["attributes"]["COLOR_0"])
    corners = [rgb[i] for i, in read(doc, buf, prim["indices"])]
    return [b * sum(c[k] for c in corners) / len(corners) for k, b in enumerate(base)]


class VertexColors(unittest.TestCase):
    def export(self, data, line, scene=True):
        with TemporaryDirectory() as folder:
            (Path(folder) / "in.glb").write_bytes(data)
            cmd = [BOB, "eval", "--out", "out.glb", "-"]
            if scene:
                cmd.insert(2, "--scene")
            subprocess.run(cmd, input=line, cwd=folder, text=True, capture_output=True, timeout=60, check=True)
            out = (Path(folder) / "out.glb").read_bytes()
        size, = struct.unpack_from("<I", out, 12)
        return json.loads(out[20:20 + size]), out[28 + size:]

    def test_round_trip(self):
        positions = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (0, 1, 0), (-1, 0, 0)]
        # The two triangles share positions and normals but disagree on colour.
        for scene in (False, True):
            for kind, width in ((5126, 3), (5121, 4), (5123, 4)):
                with self.subTest(scene=scene, kind=kind, width=width):
                    factor = [0.5, 0.25, 1, 1]
                    colors = [(*c, i / 5)[:width] for i, c in enumerate(SIX)]
                    data = glb(colors, kind, width, factor, True, positions, range(6), [(0, 0)] * 6)
                    doc, buf = self.export(data, 'part = load("in.glb")', scene)
                    prim = doc["meshes"][0]["primitives"][0]
                    attrs = prim["attributes"]
                    self.assertIn("COLOR_0", attrs)
                    self.assertIn("TEXCOORD_0", attrs)
                    mat = doc["materials"][prim["material"]]
                    self.assertEqual(mat["pbrMetallicRoughness"]["baseColorFactor"], factor)

                    got = read(doc, buf, attrs["COLOR_0"])
                    self.assertEqual(len(got), len(read(doc, buf, attrs["POSITION"])))
                    self.assertEqual(len(got[0]), width)
                    corners = [got[i] for i, in read(doc, buf, prim["indices"])]
                    self.assertEqual(len(corners), len(colors))
                    for c, expected in zip(corners, colors):
                        for value, want in zip(c, expected):
                            self.assertAlmostEqual(value, want, places=5)

    def test_triangle_without_a_material(self):
        data = glb(SIX[:3], positions=POSITIONS[:3], indices=range(3))
        for scene in (False, True):
            doc, _ = self.export(data, 'part = load("in.glb")', scene)
            prim = doc["meshes"][0]["primitives"][0]
            self.assertIn("COLOR_0", prim["attributes"])
            self.assertEqual(doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"], [1] * 4)

    def test_repainting_a_mesh_replaces_imported_colors(self):
        doc, _ = self.export(glb(SIDES), 'cube = load("in.glb") | color(0,1,0)')
        prim = doc["meshes"][0]["primitives"][0]
        self.assertNotIn("COLOR_0", prim["attributes"])
        self.assertEqual(doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"], [0, 1, 0, 1])

    def test_uncolored_mesh_beside_a_colored_one(self):
        doc, _ = self.export(glb(SIDES), 'a = load("in.glb"); b = box(1)')
        attrs = [m["primitives"][0]["attributes"] for m in doc["meshes"]]
        self.assertEqual(["COLOR_0" in a for a in attrs], [True, False])
        for a in attrs:
            self.assertEqual(doc["accessors"][a["POSITION"]]["type"], "VEC3")
            self.assertEqual(doc["accessors"][a["NORMAL"]]["type"], "VEC3")

    def load(self, data, line):
        """The parts that `line` makes of the file, each with its colour, and what inspect says of them."""
        with TemporaryDirectory() as folder:
            (Path(folder) / "in.glb").write_bytes(data)
            run = subprocess.run([BOB, "eval", "--scene", "--out", "out.glb", "-"], input=line, cwd=folder,
                                 text=True, capture_output=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            out = (Path(folder) / "out.glb").read_bytes()
            size, = struct.unpack_from("<I", out, 12)
            doc, buf = json.loads(out[20:20 + size]), out[28 + size:]
            colors = {n["name"]: effective_color(doc, buf, doc["meshes"][n["mesh"]]["primitives"][0])
                      for n in doc["nodes"] if "mesh" in n}
            report = subprocess.run([BOB, "inspect", "--json", "out.glb"], cwd=folder, text=True, capture_output=True, timeout=60)
            return colors, json.loads(report.stdout)["parts"]

    def assert_colors(self, got, expected):
        self.assertEqual(len(got), len(expected), got)
        for color, reference in zip(sorted(got), sorted(expected)):
            for a, b in zip(color, reference):
                self.assertAlmostEqual(a, b, places=2)

    def test_parts_has_one_for_each_color(self):
        for kind in (5126, 5121, 5123):
            for width in (3, 4):
                for stride in (False, True):
                    with self.subTest(kind=kind, width=width, stride=stride):
                        colors, _ = self.load(glb(SIDES, kind, width, stride=stride), 'load("in.glb", parts=true)')
                        self.assertEqual(sorted(colors), [f"cube_color{i}" for i in range(1, 7)])
                        self.assert_colors(colors.values(), SIX)

    def test_one_color_stays_one_closed_part(self):
        for line in ('load("in.glb", parts=true)', 'cube = load("in.glb")'):
            colors, parts = self.load(glb([(0.5, 0.25, 0.125)] * 24), line)
            self.assertEqual(list(colors), ["cube"])
            self.assert_colors(colors.values(), [(0.5, 0.25, 0.125)])
            self.assertTrue(parts["cube"]["watertight"])

    def test_one_mesh_of_many_colors_stays_closed_with_their_mean(self):
        for line in ('cube = load("in.glb")', 'cube = load("in.glb", part="cube")'):
            colors, parts = self.load(glb(SIDES), line)
            self.assert_colors(colors.values(), [(0.5, 0.5, 0.5)])
            self.assertTrue(parts["cube"]["watertight"])
            self.assertAlmostEqual(parts["cube"]["volume"], 8, places=4)

    def test_times_the_color_of_the_material(self):
        colors, _ = self.load(glb([(1, 0.5, 0.25)] * 24, factor=[0.5, 0.5, 0.5, 1]), 'cube = load("in.glb")')
        self.assert_colors(colors.values(), [(0.5, 0.25, 0.125)])

    def test_each_color_keeps_its_uvs(self):
        # Each side has a strip of its own, so that a UV tells from which side it comes.
        uvs = [((i + x) / 6, y) for i in range(6) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
        with TemporaryDirectory() as folder:
            (Path(folder) / "in.glb").write_bytes(glb(SIDES, uvs=uvs))
            subprocess.run([BOB, "eval", "--scene", "--out", "out.glb", "-"], input='load("in.glb", parts=true)', cwd=folder,
                           text=True, capture_output=True, timeout=60, check=True)
            out = (Path(folder) / "out.glb").read_bytes()
        size, = struct.unpack_from("<I", out, 12)
        doc = json.loads(out[20:20 + size])
        self.assertEqual(len(doc["meshes"]), 6)
        for mesh in doc["meshes"]:
            uv = doc["accessors"][mesh["primitives"][0]["attributes"]["TEXCOORD_0"]]
            start = 28 + size + doc["bufferViews"][uv["bufferView"]].get("byteOffset", 0) + uv.get("byteOffset", 0)
            across = {round(struct.unpack_from("<f", out, start + 8 * k)[0], 4) for k in range(uv["count"])}
            self.assertEqual(len(across), 2, across)
            self.assertAlmostEqual(max(across) - min(across), 1 / 6, places=3)

    def test_more_colors_than_a_part_is_split_into(self):
        for n, expected in ((64, 64), (65, 1)):
            positions = [(i + x, y, 0) for i in range(n) for x, y in ((0, 0), (1, 0), (0, 1))]
            colors = [(i / (n - 1), 0, 0) for i in range(n) for _ in range(3)]
            data = glb(colors, positions=positions, indices=range(3 * n))
            got, _ = self.load(data, 'load("in.glb", parts=true)')
            self.assertEqual(len(got), expected)

    def test_colors_that_do_not_fit_the_vertices_are_left_out(self):
        doc, _ = self.export(glb(SIDES[:8]), 'cube = load("in.glb")')
        self.assertNotIn("COLOR_0", doc["meshes"][0]["primitives"][0]["attributes"])
        got, _ = self.load(glb(SIDES[:8]), 'cube = load("in.glb")')
        self.assertEqual(got, {"cube": [0.8, 0.8, 0.8]})


if __name__ == "__main__":
    unittest.main()
