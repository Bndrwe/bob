"""morph(): a part that is a mix of shapes, in renders and as morph targets of a GLB."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
FACE = """
def _face(jaw=0, smile=0) = tube([(0,0,0),(0,0,0.3),(0,-0.1*smile,0.6-0.1*jaw),(0.1*smile,0,1)],[0.1,0.12+0.04*jaw,0.2,0.1],segs=12)
"""
RIG = 'rig = skeleton([("root",(0,0,0),(0,0,0.5),0),("head",0,(0,0,1),"root")])\n'
TYPES = {5123: "H", 5125: "I", 5126: "f", 5121: "B"}


class Glb:
    """A small reader with its own morph, skin and animation, by the glTF 2.0 text."""

    def __init__(self, raw):
        n, = struct.unpack_from("<I", raw, 12)
        self.doc, self.bin = json.loads(raw[20:20 + n]), raw[28 + n:]

    def read(self, i):
        a = self.doc["accessors"][i]
        v = self.doc["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        kind = TYPES[a["componentType"]]
        size = struct.calcsize(kind) * k
        at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        step = v.get("byteStride", size)
        rows = [struct.unpack_from(f"<{k}{kind}", self.bin, at + step * j) for j in range(a["count"])]
        if a.get("normalized"):
            rows = [tuple(x / 255 for x in r) for r in rows]
        if "min" in a:
            assert [min(c) for c in zip(*rows)] == [float(x) for x in a["min"]] or k == 1, a
        return rows

    def node(self, name):
        return next(i for i, n in enumerate(self.doc["nodes"]) if n.get("name") == name)

    def mesh(self, name):
        return self.doc["meshes"][self.doc["nodes"][self.node(name)]["mesh"]]

    def value(self, node, path, t, clip=0):
        """The animated value, or None."""
        for a in self.doc.get("animations", [])[clip:clip + 1]:
            for c in a["channels"]:
                if c["target"] == {"node": node, "path": path}:
                    s = a["samplers"][c["sampler"]]
                    ts = [r[0] for r in self.read(s["input"])]
                    vs = self.read(s["output"])
                    if path == "weights":
                        n = len(vs) // len(ts)
                        assert n * len(ts) == len(vs)
                        vs = [tuple(v[0] for v in vs[n * i:n * i + n]) for i in range(len(ts))]
                    j = max([i for i, x in enumerate(ts) if x <= t + 1e-6] or [0])
                    if j + 1 == len(ts):
                        return vs[j]
                    u = (t - ts[j]) / (ts[j + 1] - ts[j])
                    v = [a + (b - a) * u for a, b in zip(vs[j], vs[j + 1])]
                    if path == "rotation":
                        d = math.sqrt(sum(x * x for x in v))
                        v = [x / d for x in v]
                    return v
        return None

    def weights(self, name, t, clip=0):
        got = self.value(self.node(name), "weights", t, clip)
        return got if got is not None else self.mesh(name).get("weights")

    def matrix(self, i, t, clip):
        n = self.doc["nodes"][i]
        move = self.value(i, "translation", t, clip) or n.get("translation", (0, 0, 0))
        x, y, z, w = self.value(i, "rotation", t, clip) or n.get("rotation", (0, 0, 0, 1))
        s = self.value(i, "scale", t, clip) or n.get("scale", (1, 1, 1))
        r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m = [[r[a][b] * s[b] for b in range(3)] + [move[a]] for a in range(3)] + [[0, 0, 0, 1]]
        up = [j for j, p in enumerate(self.doc["nodes"]) if i in p.get("children", [])]
        return times(self.matrix(up[0], t, clip), m) if up else m

    def points(self, name, t, clip=0):
        """The points of the part at time t in Bob's axes."""
        i = self.node(name)
        prim, = self.mesh(name)["primitives"]
        ps = self.read(prim["attributes"]["POSITION"])
        ws = self.weights(name, t, clip) or []
        for w, target in zip(ws, prim.get("targets", [])):
            ps = [tuple(a + w * b for a, b in zip(p, d)) for p, d in zip(ps, self.read(target["POSITION"]))]
        skin = self.doc["nodes"][i].get("skin")
        if skin is None:
            m = self.matrix(i, t, clip)
            out = [apply(m, p) for p in ps]
        else:
            skin = self.doc["skins"][skin]
            back = [[[r[4 * b + a] for b in range(4)] for a in range(4)] for r in self.read(skin["inverseBindMatrices"])]
            ms = [times(self.matrix(j, t, clip), b) for j, b in zip(skin["joints"], back)]
            out = []
            for p, js, vs in zip(ps, self.read(prim["attributes"]["JOINTS_0"]), self.read(prim["attributes"]["WEIGHTS_0"])):
                qs = [(v, apply(ms[j], p)) for j, v in zip(js, vs) if v > 0]
                out.append(tuple(sum(v * q[a] for v, q in qs) for a in range(3)))
        return [(x, -z, y) for x, y, z in out]


def times(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def apply(m, p):
    return tuple(sum(m[i][k] * p[k] for k in range(3)) + m[i][3] for i in range(3))


def obj(text, name):
    out, now = [], None
    for line in text.splitlines():
        if line.startswith("o "):
            now = line[2:]
        elif line.startswith("v ") and now == name:
            out.append(tuple(map(float, line.split()[1:4])))
    return out


def apart(a, b):
    """The farthest that a point of one is from the nearest of the other."""
    return max(max(min(math.dist(p, q) for q in y) for p in x) for x, y in ((a, b), (b, a)))


class Morph(unittest.TestCase):
    def run_bob(self, source, kind="glb", *flags):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ("scene." + kind)
            r = subprocess.run([BOB, "eval", "--scene", *flags, "--out", path, "-"],
                               input=source, text=True, capture_output=True, timeout=120)
            raw = path.read_bytes() if path.exists() else b""
        return raw, r

    def glb(self, source, *flags):
        raw, r = self.run_bob(source, "glb", *flags)
        self.assertEqual(r.returncode, 0, r.stderr)
        return Glb(raw), r.stdout + r.stderr

    def at(self, source, name, t, clip=None):
        """Bob's own mesh at the time t."""
        fixed = f"t = {t!r}\n" + (f'clip = "{clip}"\n' if clip else "")
        lines = [x for x in source.splitlines() if not x.startswith(("clips(", "render("))]
        raw, r = self.run_bob(fixed + "\n".join(lines), "obj")
        self.assertEqual(r.returncode, 0, r.stderr)
        return obj(raw.decode(), name)

    def same(self, source, name, times, clip=None, index=0, within=1e-6):
        g, told = self.glb(source)
        for t in times:
            self.assertLess(apart(g.points(name, t, index), self.at(source, name, t, clip)), within, (name, t))
        return g, told

    def test_names_weights_and_places(self):
        src = "render(frames=25, fps=24)\n" + FACE + "face = morph(_face, jaw=keys(t,[(0,0.2),(0.5,1),(1,0)]), smile=t*t-0.1) | mat(\"skin\", color=(0.8,0.6,0.5)) | smooth(50)\n"
        g, told = self.same(src, "face", [0, 5 / 24, 12 / 24, 23 / 24])
        self.assertIn("morph _face: jaw moves up to 0.1", told)
        self.assertNotIn("still", told)
        m = g.mesh("face")
        self.assertEqual(m["extras"]["targetNames"], ["jaw", "smile"])
        self.assertEqual(len(m["primitives"][0]["targets"]), 2)
        for a, b in zip(m["weights"], (0.2, -0.1)):
            self.assertAlmostEqual(a, b, 6)
        self.assertAlmostEqual(g.weights("face", 0.5)[0], 1, 5)
        self.assertAlmostEqual(g.weights("face", 0.5)[1], 0.15, 5)
        # The normals with a target in full are those of the part with that shape.
        prim = m["primitives"][0]
        ns = g.read(prim["attributes"]["NORMAL"])
        for target in prim["targets"]:
            for n, d in zip(ns, g.read(target["NORMAL"])):
                self.assertAlmostEqual(math.hypot(*(a + b for a, b in zip(n, d))), 1, 3)

    def test_a_still(self):
        g, _ = self.glb(FACE + "face = morph(_face, jaw=0.5)\n")
        self.assertEqual(g.mesh("face")["weights"], [0.5])
        self.assertNotIn("animations", g.doc)
        self.assertLess(apart(g.points("face", 0), self.at(FACE + "face = morph(_face, jaw=0.5)\n", "face", 0)), 1e-6)

    def test_moved_turned_and_scaled(self):
        src = "render(frames=13, fps=12)\n" + FACE + "face = morph(_face, jaw=t, smile=0.5) | scale(2) | rot(0,0,90*t) | move(t,0,1)\n"
        g, _ = self.same(src, "face", [0, 4 / 12, 11 / 12])
        paths = {c["target"]["path"] for c in g.doc["animations"][0]["channels"]}
        self.assertEqual(paths, {"weights", "rotation", "translation"})

    def test_with_a_skeleton(self):
        src = "render(frames=25, fps=24)\n" + RIG + FACE + "face = morph(_face, jaw=t, smile=sin(6*t)) | bind(pose(rig, head=40*sin(5*t))) | mat(\"skin\")\nhat = cyl(0.2,0.1,z0=1) | bind(pose(rig, head=40*sin(5*t)), \"head\")\n"
        g, told = self.same(src, "face", [0, 6 / 24, 17 / 24])
        self.assertNotIn("without its shapes", told)
        self.assertIn("skin", g.doc["nodes"][g.node("face")])
        self.assertEqual(g.mesh("face")["extras"]["targetNames"], ["jaw", "smile"])
        self.assertNotIn("weights", g.mesh("hat"))

    def test_clips(self):
        src = 'clips(talk=1, nod=0.5)\nrender(fps=24)\n' + RIG + FACE + 'w = 0.5-0.5*cos(2*pi*t) if clip=="talk" else 0\nface = morph(_face, jaw=w) | bind(pose(rig, head=20*sin(4*pi*t) if clip=="nod" else 0))\n'
        g, _ = self.glb(src)
        self.assertEqual([a["name"] for a in g.doc["animations"]], ["talk", "nod"])
        self.same(src, "face", [0, 0.25, 0.5], "talk", 0)
        self.same(src, "face", [0.125, 0.25], "nod", 1)
        # What stands still has no track.
        self.assertIsNone(g.value(g.node("face"), "weights", 0, 1))

    def test_parts_with_the_same_shapes_stay_apart(self):
        src = "render(frames=5)\n" + FACE + "a = morph(_face, jaw=t)\nb = morph(_face, jaw=1-t) | move(1,0,0)\nc = morph(_face, smile=t) | move(2,0,0)\n"
        for name in "abc":
            self.same(src, name, [0, 3 / 30])
        merged, _ = self.glb(src, "--merge")
        self.assertEqual(merged.mesh("c")["extras"]["targetNames"], ["smile"])

    def test_a_parameter_with_the_name_of_a_variable(self):
        src = "render(frames=5)\njaw = 8*t\ndef both(p) = p | mirror(x)\ndef _a(jaw=0) = both(box(1,1,1+jaw,at=(2,0,0)))\ndef _b(jaw=0) = both(cyl(1,1+jaw))\na = morph(_a, jaw=jaw)\nb = morph(_b, jaw=jaw) | move(0,0,4)\n"
        for name in "ab":
            self.same(src, name, [0, 3 / 30])

    def test_other_files_have_the_mix(self):
        flat = self.at(FACE + "face = _face(jaw=1)\n", "face", 0)
        self.assertLess(apart(self.at(FACE + "face = morph(_face, jaw=1)\n", "face", 0), flat), 1e-6)

    def test_changed_after(self):
        for op in ("cut(box(1,1,0.2))", "mirror(x)", "decimate(0.5)", "deform(twist, axis=z, angle=30)"):
            g, told = self.glb("render(frames=5)\n" + FACE + f"face = morph(_face, jaw=t) | {op}\n")
            self.assertIn("face: the GLB has it without its shapes", told, op)
            self.assertNotIn("targets", g.mesh("face")["primitives"][0])

    def test_beside_cloth_soft_bodies_and_leaves(self):
        src = "render(frames=9, fps=24)\n" + FACE + """face = morph(_face, jaw=t, smile=0.5)
scarf = plane(1,1,z0=1.1,t=0) | cloth(every=0.1)
jelly = soft(box(0.4,0.4,0.4,at=(1.5,0,0.3)) | leaves("box",size=0.1,count=5), stiffness=0.1)
chin = soft(morph(_face, jaw=t) | move(3,0,0.1), stiffness=0.2, every=0.09)
bush = box(1,1,1,at=(5,0,0.5)) | leaves("ivy",size=0.3,count=5)
floor = box(20,20,0.1,at=(0,0,-0.05))
"""
        g, told = self.glb(src)
        self.assertNotIn("still", told.replace("still moves", "").replace("still moving", ""))
        self.assertNotIn("without its shapes", told)
        self.assertEqual(g.mesh("face")["extras"]["targetNames"], ["jaw", "smile"])
        for name in ("scarf", "jelly", "chin", "leaves-jelly"):
            self.assertEqual(len(g.mesh(name)["primitives"][0]["targets"]), 10, name)
            self.assertEqual(sum(g.weights(name, 5 / 24)), 1, name)
        for name in ("bush", "leaves-bush", "floor"):
            self.assertNotIn("weights", g.mesh(name))
        raw, r = self.run_bob(src, "obj")
        for name in ("face", "scarf", "jelly", "chin", "bush"):
            self.assertLess(apart(g.points(name, 0), obj(raw.decode(), name)), 1e-5, name)
        alone = "\n".join(src.splitlines()[:4])
        self.assertLess(apart(g.points("face", 6 / 24), self.at(alone, "face", 6 / 24)), 1e-6)
        for name, off in (("jelly", 0.1), ("chin", 0.1)):
            # It falls as far as the floor and lies on it.
            low = [min(p[2] for p in g.points(name, f / 24)) for f in range(9)]
            self.assertAlmostEqual(low[0], off, 4)
            self.assertAlmostEqual(low[8], 0, delta=0.03)
        # The leaves stay on what they grow on.
        mean = lambda ps: sum(p[2] for p in ps) / len(ps)
        gap = [mean(g.points("leaves-jelly", t)) - mean(g.points("jelly", t)) for t in (0, 8 / 24)]
        self.assertAlmostEqual(*gap, delta=0.03)
        self.assertLess(mean(g.points("leaves-jelly", 8 / 24)), mean(g.points("leaves-jelly", 0)) - 0.03)

    def test_normals_where_only_the_shape_has_a_crease(self):
        # Flat at rest and folded by 90 degrees in the shape: a point on the fold is one for both sides.
        g, _ = self.glb("def _f(up=0) = mesh([(-1,0,up),(-1,1,up),(0,0,0),(0,1,0),(1,0,up),(1,1,up)],[[0,2,3],[0,3,1],[2,4,5],[2,5,3]])\n"
                        "sheet = morph(_f, up=0)\n")
        prim, = g.mesh("sheet")["primitives"]
        ps, ns = (g.read(prim["attributes"][k]) for k in ("POSITION", "NORMAL"))
        some = 0
        for p, n, d in zip(ps, ns, g.read(prim["targets"][0]["NORMAL"])):
            now = [a + b for a, b in zip(n, d)]
            self.assertAlmostEqual(math.dist(now, (0, 0, 0)), 1, 5)
            if abs(p[0]) < 1e-6:
                some += 1
                self.assertGreater(now[1], 0.9)
        self.assertGreater(some, 0)

    def test_errors(self):
        for line, text in (
                ("face = morph(_face)", "morph: takes a function"),
                ("face = morph(box(1,1,1), blink=1)", "morph: takes a function"),
                ("face = morph(_face, blink=1)", "blink"),
                ("face = morph(_nose, blink=1)", "_nose"),
                ("face = morph(_face, jaw=\"wide\")", "jaw"),
                ("def _n(n=0) = cyl(1,1,segs=int(12+n))\nface = morph(_n, n=1)", "n=1 makes other faces"),
                ("def _n(n=0) = box(1,1,1)\nface = morph(_n, n=1)", "n=1 moves nothing"),
                ("def _n(n=0) = n\nface = morph(_n, n=1)", "morph: takes a function")):
            raw, r = self.run_bob(FACE + line + "\n")
            self.assertNotEqual(r.returncode, 0, line)
            self.assertIn(text, r.stderr, line)
            self.assertIn("line ", r.stderr, line)


if __name__ == "__main__":
    unittest.main()
