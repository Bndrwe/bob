"""cloth(): what a sheet does, measured on the shapes in the GLB that a film gives.

Run with BOB=bazel-bin/bob python3 bench/test_cloth.py.
"""
import json
import math
import struct
import unittest

from test_physics import bob, film, glb

FILM = "render(frames=91, fps=30)\n"
TABLE = "table = box(0.6,0.4,0.04,z0=0.7)\n"
SHEET = "s = plane(1,0.8,t=0,z0=0.8) | cloth(every=0.04%s)\n"
# Hangs down from z=1.5.
FLAG = "s = plane(1,1,t=0) | rot(90,0,0) | move(0,0,1) | cloth(%severy=0.05)\n"


def cloths(script):
    """For each cloth or soft body its triangles and the places (Z up) of its points in each frame, and what Bob said."""
    data, out = glb(script)
    n = struct.unpack("<I", data[12:16])[0]
    j, b = json.loads(data[20 : 20 + n]), data[28 + n :]

    def read(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        x = struct.unpack_from("<%d%s" % (a["count"] * k, {5126: "f", 5123: "H", 5125: "I"}[a["componentType"]]), b, v.get("byteOffset", 0))
        return [x[i : i + k] for i in range(0, len(x), k)]

    all = {}
    for node in j["nodes"]:
        p = j["meshes"][node["mesh"]]["primitives"][0] if "mesh" in node else {}
        if "targets" not in p:
            continue
        o = node.get("translation", (0, 0, 0))
        rest = [[a + b for a, b in zip(p, o)] for p in read(p["attributes"]["POSITION"])]
        frames = []
        for t in p["targets"]:
            frames.append([(x + a, -(z + c), y + b) for (x, y, z), (a, b, c) in zip(rest, read(t["POSITION"]))])
        ids = [i[0] for i in read(p["indices"])]
        all[node["name"]] = ([ids[i : i + 3] for i in range(0, len(ids), 3)], frames)
    return all, out


def stretch(tris, rest, now):
    """How much longer than at rest the longest edge is that is not across the threads."""
    most = 0
    for t in tris:
        long = [math.dist(rest[t[i]], rest[t[(i + 1) % 3]]) for i in range(3)]
        for i in range(3):
            if long[i] < 1.2 * max(long[(i + 1) % 3], long[(i + 2) % 3]):
                most = max(most, math.dist(now[t[i]], now[t[(i + 1) % 3]]) / long[i] - 1)
    return most


def moved(a, b):
    return max(math.dist(p, q) for p, q in zip(a, b))


def middle(points):
    return [sum(p[k] for p in points) / len(points) for k in range(3)]


class Falls(unittest.TestCase):
    def test_a_tablecloth_lies_on_a_table(self):
        c, out = cloths("render(frames=121, fps=30)\n" + TABLE + SHEET % "")
        tris, frames = c["s"]
        for now in frames[::5] + frames[-1:]:
            # Also in the middle of its triangles and sides.
            for t in tris:
                a, b, c = (now[i] for i in t)
                for p in (a, [(x + y) / 2 for x, y in zip(a, b)], [(x + y + z) / 3 for x, y, z in zip(a, b, c)]):
                    if abs(p[0]) < 0.299 and abs(p[1]) < 0.199 and p[2] > 0.72:
                        self.assertGreater(p[2], 0.74 - 1e-3)
        now = frames[-1]
        self.assertAlmostEqual(max(p[2] for p in now), 0.755, delta=0.015)
        self.assertLess(min(p[2] for p in now), 0.62)
        self.assertGreater(min(p[2] for p in now), 0.4)
        self.assertLess(stretch(tris, frames[0], now), 0.1)
        self.assertLess(moved(frames[-2], now), 1e-3)
        log = " ".join(out["log"])
        self.assertRegex(log, r"cloth s: hits table \(0\.\d+ s\), 529 points, 0 held, stretched by \d\.\d % \(at most \d+\.\d %\), ")
        self.assertNotIn("through", log)

    def test_on_a_ball(self):
        c, out = cloths(FILM + "b = sphere(0.3,z0=0)\n" + SHEET % "")
        for now in c["s"][1][::5]:
            self.assertGreater(min(math.dist(p, (0, 0, 0.3)) for p in now), 0.298)
            self.assertGreater(min(p[2] for p in now), 0)
        self.assertRegex(" ".join(out["log"]), r"at rest after .*hits b .*lies still")

    def test_the_same_each_time(self):
        s = FILM + TABLE + SHEET % ", wind=(2,1,0), gust=0.5"
        self.assertEqual(glb(s)[0], glb(s)[0])

    def test_a_sheet_catches_a_ball(self):
        # film() looks at 121 frames, 60 a second.
        s = 'render(frames=121, fps=60)\ns = plane(1,1,t=0,z0=0.7) | cloth(pin="corners", every=0.04)\nb = sphere(0.12,z0=1.1) | drop(density=300)\n'
        c, out = cloths(s)
        tris, frames = c["s"]
        ways = film(s)[0]["b"][0]
        for at, now in zip(ways[::4], frames[::4]):
            self.assertGreater(min(math.dist(p, at) for p in now), 0.11)
        self.assertGreater(at[2], 0.3)
        self.assertLess(math.hypot(at[0], at[1]), 0.05)
        self.assertLess(stretch(tris, frames[0], now), 0.15)
        self.assertNotIn("through", " ".join(out["log"]))

    def test_silk_folds_more_than_canvas(self):
        low = []
        for k in (0, 1):
            c, _ = cloths(FILM + "b = cyl(0.2,0.8,z0=0)\ns = plane(1,1,t=0,z0=0.82) | cloth(every=0.04, stiffness=%d)\n" % k)
            now = c["s"][1][-1]
            low.append(sum(math.hypot(p[0], p[1]) for p in now) / len(now))
        self.assertLess(low[0], low[1] * 0.95)


class Held(unittest.TestCase):
    def test_pins(self):
        for pin, n in (('"z"', 21), ('"corners"', 4), ("(-0.5,0,1.5)", 1), ("[(-0.5,0,1.5),(0.5,0,1.5)]", 2), ('"-x"', 21)):
            c, out = cloths("render(frames=31, fps=30)\n" + FLAG % f"pin={pin}, ")
            frames = c["s"][1]
            still = [i for i, (a, b) in enumerate(zip(frames[0], frames[-1])) if math.dist(a, b) < 1e-6]
            self.assertEqual(len(still), n, pin)
            self.assertIn(f" {n} held", " ".join(out["log"]))

    def test_it_is_let_go(self):
        c, _ = cloths("render(frames=61, fps=30)\n" + FLAG % 'pin="z" if t < 1 else 0, ')
        top = [max(p[2] for p in f) for f in c["s"][1]]
        self.assertAlmostEqual(top[28], 1.5, delta=1e-3)
        self.assertLess(top[60], 0.2)

    def test_wind(self):
        for wind, way in (("(4,0,0)", 0), ("4", 0), ("(0,4,0)", 1), ("(0,-4,0)", 1)):
            c, _ = cloths("render(frames=61, fps=30)\n" + FLAG % f'pin="z", wind={wind}, gust=0, ')
            by = middle(c["s"][1][-1])[1] if way else 0
            if way:
                self.assertGreater(by * (-1 if "-" in wind else 1), 0.1, wind)
        calm, _ = cloths("render(frames=61, fps=30)\n" + FLAG % 'pin="z", ')
        self.assertLess(abs(middle(calm["s"][1][-1])[1]), 5e-3)

    def test_what_moves_takes_it_along(self):
        s = "render(frames=61, fps=30)\nbar = box(1.1,0.04,0.04,at=(0,0,1.5)) | move(0,0.5*t,0)\npush(bar)\n" + FLAG % "bar, "
        c, out = cloths(s)
        now = c["s"][1][-1]
        self.assertAlmostEqual(max(now, key=lambda p: p[2])[1], 1, delta=0.03)
        self.assertAlmostEqual(middle(now)[1], 1, delta=0.25)
        self.assertIn("cloth s to bar:", " ".join(out["log"]))

    def test_it_holds_what_is_loose(self):
        s = "render(frames=61, fps=30)\nbar = box(1.1,0.04,0.04,at=(0,0,0.5)) | drop(density=100)\n" + FLAG % 'bar, pin="-z", '
        # Held by the bar at its lower side, it falls with that.
        c, _ = cloths(s)
        self.assertLess(max(p[2] for p in c["s"][1][-1]), 1.0)

    def test_what_is_wrong_is_told(self):
        for line, want in (
            (FLAG % "pin=(3,0,0), ", "is where it is to be held"),
            (FLAG % 'pin="left", ', "pin= takes x, -x"),
            ("s = plane(1,1,t=0) | cloth(every=0.001)\n", "too many points"),
            ("s = plane(1,1,t=0) | cloth(stiffness=2)\n", "stiffness= is from 0 (silk, jelly) to 1 (canvas, rubber)"),
            ("s = plane(1,1,t=0) | cloth(nobody)\n", "is 'nobody'"),
            (FLAG % "" + "r = rope([(0,0,3),(0,0,1.5)], s)\n", "nothing can hold on to a rope or cloth"),
        ):
            r = bob(FILM + line)
            self.assertNotEqual(r.returncode, 0, line)
            self.assertIn(want, r.stdout + r.stderr, line)


class Shows(unittest.TestCase):
    def test_a_still_is_at_rest(self):
        out = json.loads(bob(TABLE + SHEET % "", timeout=120).stdout)
        self.assertRegex(" ".join(out["log"]), "at rest after .*lies still")

    def test_what_the_script_moves_pushes_it(self):
        line = "render(frames=61, fps=30)\na = sphere(0.2, at=(-1,0,1)) | move(1.6*t,0,0)\n%ss = plane(1,1,t=0) | rot(90,0,90) | move(0,0,1) | cloth(pin=\"z\", every=0.05)\n"
        far = [max(p[0] for f in cloths(line % x)[0]["s"][1] for p in f) for x in ("push(a)\n", "")]
        self.assertGreater(far[0], 0.5)
        self.assertLess(far[1], 0.05)

    def test_small_cloths_and_all_units_lie_still(self):
        for unit, k, size in (("m", 1, 1), ("cm", 100, 1), ("mm", 1000, 1), ("cm", 100, 0.08)):
            r = size * k / 2
            line = 'units("%s")\na = sphere(%g, at=(0,0,%g))\ns = plane(%g,%g,t=0,z0=%g) | cloth()\n' % (unit, r, r, r * 4, r * 4, r * 2.3)
            out = " ".join(json.loads(bob(line, timeout=60).stdout)["log"])
            self.assertRegex(out, "stretched by [0-5][.][0-9] % .*lies still", line)
            self.assertNotIn("goes through", out)

    def test_a_number_is_no_unit(self):
        r = bob("units(0.05)\na = box(1)")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unknown unit 'a number'", r.stdout + r.stderr)

    def test_glb_has_a_shape_for_each_frame(self):
        data, _ = glb("render(frames=10, fps=30)\n" + SHEET % "")
        n = struct.unpack("<I", data[12:16])[0]
        j = json.loads(data[20 : 20 + n])
        a = j["animations"][0]
        self.assertEqual([c["target"]["path"] for c in a["channels"]], ["weights"])
        p = [m for m in j["meshes"] if "targets" in m["primitives"][0]][0]["primitives"][0]
        self.assertEqual(len(p["targets"]), 11)
        s = a["samplers"][0]
        self.assertEqual(j["accessors"][s["input"]]["count"] * 11, j["accessors"][s["output"]]["count"])


if __name__ == "__main__":
    unittest.main()
