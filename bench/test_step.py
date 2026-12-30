"""STEP files, read by a small parser of their own, and by OpenCascade where its bindings are installed."""
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()


class Step:
    """The entities of a file: self[n] is (kind, arguments); a reference is an int, a text a str."""

    def __init__(self, text):
        assert text.startswith("ISO-10303-21;") and text.endswith("END-ISO-10303-21;\n")
        self.all = {}
        for n, body in re.findall(r"#(\d+)=((?:'[^']*'|[^;'])*);", text.split("DATA;", 1)[1]):
            kind, rest = re.match(r"(\w*)\((.*)\)$", body, re.S).groups()
            assert int(n) not in self.all, n
            self.all[int(n)] = (kind, self.args(rest) if kind else rest)

    def args(self, s):
        out, stack = [], []
        for t in re.findall(r"'(?:[^']|'')*'|#\d+|[(),]|[^'#(),]+", s):
            if t == "(":
                stack.append(out)
                out = []
            elif t == ")":
                stack[-1].append(out)
                out = stack.pop()
            elif t != ",":
                out.append(int(t[1:]) if t[0] == "#" else t[1:-1].replace("''", "'") if t[0] == "'" else t)
        return out

    def __getitem__(self, n):
        return self.all[n]

    def of(self, kind):
        return {n: a for n, (k, a) in self.all.items() if k == kind}

    def point(self, n):
        kind, a = self[n]
        if kind == "VERTEX_POINT":
            return self.point(a[1])
        assert all("." in x for x in a[1]), a
        return tuple(float(x) for x in a[1])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def plus(p, *terms):
    return tuple(p[i] + sum(k * v[i] for k, v in terms) for i in range(3))


def frame(s, n):
    """The middle, the axis and two ways across it of a placement."""
    _, at, up, ref = s[n][1]
    at, up = s.point(at), s.point(up)
    assert abs(dot(up, up) - 1) < 1e-6
    if ref == "$":
        x = cross(up, (1, 0, 0) if abs(up[0]) < 0.7 else (0, 1, 0))
        ref = tuple(k / math.hypot(*x) for k in x)
        return at, up, ref, cross(up, ref)
    ref = s.point(ref)
    assert abs(dot(ref, ref) - 1) < 1e-6 and abs(dot(ref, up)) < 0.999
    # Only its part across the axis counts.
    ref = plus(ref, (-dot(ref, up), up))
    ref = tuple(k / math.hypot(*ref) for k in ref)
    return at, up, ref, cross(up, ref)


def walk(s, edge, parts=64):
    """Points along an edge, each with the way to the next times its part of the edge, for Simpson's rule."""
    _, v0, v1, curve, same = s[edge][1]
    assert same == ".T."
    p, q, (kind, a) = s.point(v0), s.point(v1), s[curve]
    if kind == "LINE":
        way = s.point(s[a[2]][1][1])
        length = math.dist(p, q)
        assert math.dist(plus(p, (length, way)), q) < 1e-5 * max(1, length)
        at = lambda t: (plus(p, (length * t, way)), tuple(length * x for x in way))
    else:
        c, _, x, y = frame(s, a[1])
        r, h = float(a[2]), float(a[2 if kind == "CIRCLE" else 3])
        turn = lambda v: math.atan2(dot(plus(v, (-1, c)), y) / h, dot(plus(v, (-1, c)), x) / r)
        first = turn(p)
        round_ = math.tau if v0 == v1 else (turn(q) - first) % math.tau
        def at(t):
            k = first + round_ * t
            return plus(c, (r * math.cos(k), x), (h * math.sin(k), y)), plus((0, 0, 0), (-r * round_ * math.sin(k), x), (h * round_ * math.cos(k), y))
        assert max(math.dist(at(0)[0], p), math.dist(at(1)[0], q)) < 1e-5 * max(1, r), (kind, p, q)
    out = []
    for i in range(parts + 1):
        v, d = at(i / parts)
        k = (1 if i in (0, parts) else 4 if i % 2 else 2) / parts / 3
        out.append((v, tuple(k * x for x in d)))
    return out


def shell_volume(s, shell):
    """The volume in a closed shell, whose faces must fit together and whose edges must lie on them."""
    used, volume = {}, 0
    for face in s[shell][1][1]:
        _, bounds, surface, same = s[face][1]
        kind, a = s[surface]
        at, up, x, y = frame(s, a[1])
        r = float(a[2]) if len(a) > 2 else 0
        k = math.tan(float(a[3])) if kind == "CONICAL_SURFACE" else 0
        assert k > 0 or kind != "CONICAL_SURFACE"
        outer = [s[b][0] for b in bounds].count("FACE_OUTER_BOUND")
        assert outer == (kind == "PLANE")
        turned = 0
        for b in bounds:
            ends, area = [], 0
            for o in s[s[b][1][1]][1][1]:
                edge, way = s[o][1][3], s[o][1][4]
                assert (edge, way) not in used
                used[edge, way] = True
                back = -1 if way == ".F." else 1
                ends.append(s[edge][1][1:3][::back])
                for p, d in walk(s, edge):
                    v = plus(p, (-1, at))
                    z = dot(v, up)
                    if kind == "PLANE":
                        assert abs(z) < 1e-3
                        area += back * dot(cross(v, d), up) / 2
                        continue
                    # On a cylinder what is under the line, on a cone from its tip.
                    cx, cy, wide = dot(v, x), dot(v, y), r + k * z
                    assert abs(math.hypot(cx, cy) - wide) < 1e-5 * max(1, r)
                    if wide > 1e-9 * r:
                        angle = back * (cx * dot(d, y) - cy * dot(d, x)) / wide ** 2
                        under = wide ** 2 / 2 / k if k else r * z
                        volume -= angle * under * (r - k * dot(at, up) + (cx * dot(at, x) + cy * dot(at, y)) / wide) / 3
                        turned -= angle * under
            assert all(a[1] == b[0] for a, b in zip(ends, ends[1:] + ends[:1]))
            if kind == "PLANE":
                assert (area > 0) == (s[b][0] == "FACE_OUTER_BOUND")
                volume += area * dot(at, up) / 3
        assert (turned >= 0) == (same == ".T.")
    assert all((e, ".F." if w == ".T." else ".T.") in used for e, w in used)
    return volume


class StepExport(unittest.TestCase):
    def export(self, script, *opts):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "out.step"
            run = subprocess.run([BOB, "eval", "--scene", *opts, "--out", path, "-"], input=script, text=True,
                                 capture_output=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            data = path.read_bytes()
        self.opencascade(data)
        return Step(data.decode("ascii"))

    def opencascade(self, data):
        try:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
            import OCP  # noqa: F401
            from bob_cad import inspect_step
        except ImportError:
            return
        read = inspect_step(data)
        ours = Step(data.decode("ascii"))
        volumes = sum(shell_volume(ours, n) for n in ours.of("CLOSED_SHELL"))
        self.assertAlmostEqual(sum(b["volume"] for b in read["solids"]) / volumes, 1, places=6)

    def solids(self, s):
        out = {}
        for kind in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS"):
            for a in s.of(kind).values():
                shells = [a[1]] + [s[o][1][2] for o in (a[2] if len(a) > 2 else [])]
                out.setdefault(a[0], []).append([shell_volume(s, x) for x in shells])
        return out

    def test_a_block_has_six_faces(self):
        s = self.export('units("mm"); b = box(2,3,2,at=(0,0,-1)) | add(box(2,3,2,at=(0,0,1)))')
        self.assertEqual(len(s.of("ADVANCED_FACE")), 6)
        self.assertEqual(len(s.of("EDGE_CURVE")), 12)
        self.assertEqual(len(s.of("VERTEX_POINT")), 8)
        self.assertAlmostEqual(self.solids(s)["b"][0][0], 24)
        self.assertFalse(s.of("NEXT_ASSEMBLY_USAGE_OCCURRENCE"))

    def test_holes_are_bounds_of_their_faces(self):
        s = self.export('units("mm"); p = box(20,20,4) | cut(polygon(16,2,9), at=[(-5,0,0),(5,0,0)])')
        self.assertEqual(sorted(len(a[1]) for a in s.of("ADVANCED_FACE").values()), [1] * 36 + [3, 3])
        hole = 16 / 2 * 4 * math.sin(math.tau / 16) * 4
        self.assertAlmostEqual(self.solids(s)["p"][0][0], 1600 - 2 * hole, places=5)

    def test_units_names_colours_and_assembly(self):
        s = self.export('units("in"); red = box(1) | color(1,0,0); half = box(1,1,2,at=(3,0,0)) | color(0,0.5,0)')
        solids = self.solids(s)
        self.assertEqual(set(solids), {"red", "half"})
        self.assertAlmostEqual(solids["red"][0][0], 25.4 ** 3, places=5)
        self.assertAlmostEqual(solids["half"][0][0], 2 * 25.4 ** 3, places=5)
        looks = {}
        for _, (style,), item in s.of("STYLED_ITEM").values():
            while s[style][0] != "COLOUR_RGB":
                style = next(x[0] if isinstance(x, list) else x for x in s[style][1] if isinstance(x, (int, list)))
            looks[s[item][1][0]] = [round(float(x), 2) for x in s[style][1][1:]]
        self.assertEqual(looks, {"red": [1, 0, 0], "half": [0, 0.5, 0]})
        self.assertEqual([a[1] for a in s.of("NEXT_ASSEMBLY_USAGE_OCCURRENCE").values()], ["red", "half"])
        self.assertEqual([a[0] for a in s.of("PRODUCT").values()], ["assembly", "red", "half"])

    def test_hollows_and_pieces(self):
        s = self.export('units("mm"); h = box(10) | cut(box(4)); two = join(box(1,at=(20,0,0)), box(2,at=(30,0,0)))')
        solids = self.solids(s)
        self.assertEqual([[round(v, 6) for v in x] for x in solids["h"]], [[1000, -64]])
        self.assertEqual(sorted(round(x[0], 6) for x in solids["two"]), [1, 8])

    def test_curved_parts_close(self):
        s = self.export('units("mm"); a = torus(10,3) | cut(box(9,9,9,at=(10,0,0))); b = sphere(4,at=(0,0,20)) | add(cyl(r=1,h=12,at=(0,0,20)))')
        self.assertEqual({len(x) for x in self.solids(s).values()}, {1})

    def surfaces(self, s):
        """The kind, radius, axis (a point on it and its way) of each round face."""
        out = []
        for face in s.of("ADVANCED_FACE").values():
            kind, a = s[face[2]]
            if kind != "PLANE":
                out.append((kind, float(a[2]), *frame(s, a[1])[:2]))
        return out

    def round(self, script, volume, *radii, faces=None):
        s = self.export('units("mm"); p = ' + script)
        (solid,), = self.solids(s).values()
        if volume:
            self.assertAlmostEqual(solid[0] / volume, 1, places=7, msg=script)
        found = self.surfaces(s)
        self.assertEqual(sorted(r for kind, r, _, _ in found if kind == "CYLINDRICAL_SURFACE"), sorted(radii), script)
        if faces:
            self.assertEqual(len(s.of("ADVANCED_FACE")), faces, script)
        return s, found

    def test_cylinders_are_round(self):
        pi = math.pi
        self.round("cyl(10,20)", 2000 * pi, 10, faces=3)
        self.round("cyl(10,20,segs=12)", 2000 * pi, 10, faces=3)
        self.round("pipe(10,8,20)", 720 * pi, 8, 10, faces=4)
        self.round("cyl(10,20,z0=0) | add(cyl(6,21,z0=19)) | add(cyl(4,11,z0=39))", (2000 + 720 + 160) * pi, 4, 6, 10, faces=7)
        self.round("cyl(0.01,0.02)", 2e-6 * pi, .01, faces=3)
        self.round("cyl(100000,200000) | cut(cyl(30000,300000))", 1.82e15 * pi, 30000, 100000, faces=4)
        self.round("pipe(3,2,5) | scale(2) | rot(0,90,0)", 200 * pi, 4, 6, faces=4)
        self.round("cyl(30,5) | cut(cyl(3,9,at=(20,0,0)) | radial(6))", (4500 - 270) * pi, 30, *[3] * 6, faces=9)

    def test_cones_are_round(self):
        pi = math.pi
        for script, volume, radii, faces in (
                ("cone(10,5,20)", 3500 * pi / 3, (), 3), ("cone(5,10,20) | rot(20,30,40) | move(5,6,7)", 3500 * pi / 3, (), 3),
                ("cone(6,0,9)", 108 * pi, (), 2), ("cone(10,5,20) | cut(cyl(2,30))", 3260 * pi / 3, (2,), 4),
                ("cone(10,5,20) | bisect(normal=(1,0,0),offset=0)", 1750 * pi / 3, (), 4),
                ("box(30,30,10) | cut(cone(6,3,10))", 9000 - 210 * pi, (), 7),
                ("revolve([(3,0),(8,0),(10,2),(10,8),(8,10),(3,10),(3,0)])", (600 + 976 / 3 - 90) * pi, (3, 10), 6)):
            _, found = self.round(script, volume, *radii, faces=faces)
            self.assertIn("CONICAL_SURFACE", [f[0] for f in found])
        # Only between circles: others stay strips.
        for script in ("cone(10,5,20) | cut(cyl(2,30,axis=x))", "cone(10,5,20) | scale(1,2,1)", "cone(10,5,20,segs=6)"):
            self.assertEqual(self.round(script, None)[1], [])

    def test_many_cones(self):
        holes = "box(300,300,10) | cut(cone(3,2,10), at=[(10*(k%25)-120,10*floor(k/25)-120,0) for k in range(500)])"
        self.assertEqual(len(self.surfaces(self.export('units("mm"); p = ' + holes))), 500)

    def test_the_bore_of_a_gear_is_round(self):
        self.round("gear(16, bore=3)", None, 3)
        self.round("gear(20, module=2, h=8, bore=6) | rot(90,0,0) | move(1,2,3)", None, 6)

    def test_parts_of_cylinders_are_round(self):
        pi = math.pi
        s, _ = self.round("box(20,20,5) | cut(cyl(3,9,at=(10,10,0)))", 2000 - 45 * pi / 4, 3, faces=7)
        self.assertEqual(len(s.of("CIRCLE")), 2)
        self.round("cyl(5,20) | bisect(normal=(1,0,0),offset=0)", 250 * pi, 5, faces=4)
        self.round("cyl(5,20) | intersect(box(10,10,30,at=(5,5,0)))", 125 * pi, 5, faces=5)
        self.round("box(40,20,5) | cut(cyl(3,9,at=(-6,0,0)) + cyl(3,9,at=(6,0,0)) + box(12,6,9))", 4000 - 45 * pi - 360, 3, 3)
        s, _ = self.round("box(20,20,5) | cut(cyl(3,30) | rot(0,20,0))", 2000 - 45 * pi / math.cos(math.radians(20)), 3, faces=7)
        self.assertEqual(len(s.of("ELLIPSE")), 2)

    def test_radius_and_axis_of_a_moved_hole(self):
        _, found = self.round("box(40,30,5) | cut(cyl(3,9,at=(7,-4,0))) | rot(90,0,0) | move(100,-50,7)", 6000 - 45 * math.pi, 3, faces=7)
        (_, _, at, up), = found
        self.assertAlmostEqual(abs(up[1]), 1, places=12)
        self.assertAlmostEqual(at[0], 107, places=8)
        self.assertAlmostEqual(at[2], 3, places=8)

    def test_crossing_cylinders_are_closed(self):
        for script, r in (("cyl(10,40) | cut(cyl(4,40,axis=x))", 10), ("cyl(5,30) + cyl(3,20,axis=x,at=(10,0,0))", 5)):
            s, _ = self.round(script, None, r)
            self.assertGreater(len(s.of("ADVANCED_FACE")), 30)

    def test_chamfered_cylinder_is_round(self):
        self.round("cyl(5,10) | bevel(all,1)", None, 5)

    def test_a_pipe_is_round_on_both_sides_or_none(self):
        """With one side round and the other in strips its wall would be much too thick."""
        s, found = self.round("pipe(12,11.4,9,segs=16)", None)
        self.assertEqual(found, [])
        (solid,), = self.solids(s).values()
        self.assertAlmostEqual(solid[0] / (16 / 2 * math.sin(math.tau / 16) * (144 - 11.4 ** 2) * 9), 1, places=6)

    def test_edges_too_close_to_an_arc(self):
        """An arc between two corners must not run over another edge: these stay strips."""
        self.round("pipe(5,2.5,12,axis=x) | add((cyl(5,17.558,axis=y,at=(0,-8,0)) | rot(0,15,45)))", None)
        self.round("cone(12,6,10,axis=y) | cut(cyl(1.565,10,axis=x,at=(10,2,4),segs=12))", None)

    def test_prisms_stay_prisms(self):
        area = lambda n, r: n / 2 * r * r * math.sin(math.tau / n)
        for script in ("polygon(12,5,10)", "cyl(5,10,segs=12) | flat()", "extrude2d(regpoly2d(12,5),0,10)"):
            self.round(script, area(12, 5) * 10, faces=14)
        self.round("cyl(5,10,segs=6)", area(6, 5) * 10, faces=8)
        self.round("polygon(12,8,10) | cut(cyl(3,20))", area(12, 8) * 10 - 90 * math.pi, 3, faces=15)

    def test_open_parts_are_errors(self):
        with TemporaryDirectory() as folder:
            mesh = Path(folder) / "open.obj"
            mesh.write_text("v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n")
            run = subprocess.run([BOB, "eval", "--out", Path(folder) / "x.stp", "-"], input=f'a = box(1,1,1); p = load("{mesh.as_posix()}")', text=True,
                                 capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 1)
        self.assertIn("STEP: part 'p' is not watertight", run.stderr)


if __name__ == "__main__":
    unittest.main()
