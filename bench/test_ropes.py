"""Springs on hinge() and slider(), and rope(): as the laws of motion say, from the GLB that a film gives.

Run with BOB=bazel-bin/bob python3 bench/test_ropes.py.
"""
import json
import math
import struct
import unittest

import test_joints
from test_joints import FILM, angles, at, crossings
from test_physics import G, bob, film, glb, turned
from test_rig import Glb


def ropes(script):
    """For each rope the places (Z up) of its knots in each of 121 frames, and what Bob said."""
    data, out = glb(script)
    n = struct.unpack("<I", data[12:16])[0]
    j, b = json.loads(data[20 : 20 + n]), data[28 + n :]

    def read(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        x = struct.unpack_from("<%df" % (a["count"] * k), b, v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return [x[i : i + k] for i in range(0, len(x), k)]

    moves = {}
    for c in j["animations"][0]["channels"]:
        s = j["animations"][0]["samplers"][c["sampler"]]
        moves[c["target"]["node"], c["target"]["path"]] = ([t[0] for t in read(s["input"])], read(s["output"]))

    def value(node, path, still, f):
        ts, vs = moves.get((node, path), ([0], [j["nodes"][node].get(path, still)]))
        if len(ts) < 2:
            return vs[0]
        t = min(max(f / 60, ts[0]), ts[-1])
        k = max(i for i in range(len(ts) - 1) if ts[i] <= t)
        x = (t - ts[k]) / (ts[k + 1] - ts[k])
        return [p + (q - p) * x for p, q in zip(vs[k], vs[k + 1])]

    all = {}
    for node in j["nodes"]:
        if "skin" not in node:
            continue
        # The second half of its joints are those that lie between two.
        bones = j["skins"][node["skin"]]["joints"]
        bones = bones[: len(bones) // 2]
        link = j["nodes"][bones[1]]["translation"]
        all[node["name"]] = []
        for f in range(121):
            q, p, ps = (0, 0, 0, 1), (0, 0, 0), []
            for i in bones:
                p = [a + b for a, b in zip(p, turned(q, value(i, "translation", (0, 0, 0), f)))]
                ps.append(p)
                a, b = q, value(i, "rotation", (0, 0, 0, 1), f)
                k = math.hypot(*b)
                q = [x / k for x in (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])]
            ps.append([a + b for a, b in zip(p, turned(q, link))])
            all[node["name"]].append([(x, -z, y) for x, y, z in ps])
    return all, out


def long(ps):
    return sum(math.dist(a, b) for a, b in zip(ps, ps[1:]))


def sag(width, length):
    """How deep a rope hangs between two points as high."""
    lo, hi = 1e-6, 50
    for _ in range(200):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if math.sinh(x) / x < length / width else (lo, x)
    a = width / 2 / x
    return a * (math.cosh(x) - 1)


class Springs(unittest.TestCase):
    def test_a_spring_swings_as_told(self):
        for hz, damp in ((1, 0.1), (2, 0.05), (5, 0.1)):
            paths, _ = film(FILM + f"b = box(0.2) | move(0,0,1)\nslider(b, axis=x, stiffness={hz}, damping={damp})\ndrop(b, speed=(1,0,0))\n")
            xs = [p[0] for p in paths["b"][0]][1:]
            ts = crossings(xs)
            period = 1 / hz / math.sqrt(1 - damp**2)
            self.assertAlmostEqual(2 * (ts[2] - ts[1] if hz < 2 else (ts[-1] - ts[0]) / (len(ts) - 1)), period, delta=0.05 * period)
            tops = [max(abs(x) for x in xs[round(a * 60) : round(b * 60) + 1]) for a, b in zip(ts, ts[1:])]
            # Each half swing is that much smaller.
            fade = math.log(tops[0] / tops[1]) / math.pi
            self.assertAlmostEqual(fade / math.hypot(1, fade), damp, delta=0.03)

    def test_a_door_shuts_itself(self):
        _, out = film("render(frames=121, fps=20)\nframe = box(1.1,0.1,2.1,z0=0) | cut(box(0.92,0.2,4.02))\ndoor = box(0.9,0.04,2,z0=0.005)\nball = sphere(0.14, at=(0.2,-1.4,1.1))\nhinge(door, frame, at=(-0.45,0.02,0), limits=(0,110), stiffness=0.4, damping=0.8)\ndrop(door, density=500)\ndrop(ball, speed=(0,5,1), density=700, gravity=0)\n")
        self.assertRegex(out["log"][-1], r"^hinge door to frame: hits .*ball at .* ends at (0|-?0\.[01]\d*|-?\d[\d.]*e-\d+) degrees$")

    def test_a_spring_goes_to_its_target(self):
        paths, _ = film(FILM + "b = box(0.1) | move(0,0,1)\nslider(b, axis=x, stiffness=3, damping=0.7, target=0.3 if t>0.5 else 0)\n")
        self.assertAlmostEqual(at(paths, "b", 0.4)[0], 0, delta=0.001)
        self.assertAlmostEqual(at(paths, "b", 2)[0], 0.3, delta=0.002)

    def test_no_stiffness_is_too_much(self):
        for hz in (0.001, 300, 1e9):
            for damp in (0, 1, 100):
                paths, _ = film(FILM + f"b = box(0.4,0.02,0.5,at=(0.2,0,1))\nc = sphere(0.1,at=(0.3,-0.5,1))\nhinge(b, at=(0,0,1), stiffness={hz}, damping={damp})\ndrop(c, speed=(0,8,0), density=7000)\n")
                a = angles(paths, "b", 2)
                self.assertTrue(all(math.isfinite(x) for x in a), (hz, damp))
                if hz > 1:
                    self.assertLess(max(map(abs, a)), 25, (hz, damp))


class Ropes(unittest.TestCase):
    def test_rope_skin_weights(self):
        g = Glb("render(frames=3)\ncord = rope([(0,0,2),(0,0,1)], free=true)\n", "--scene")
        node = g.node("cord")
        attrs = g.doc["meshes"][node["mesh"]]["primitives"][0]["attributes"]
        joints, weights = g.data(attrs["JOINTS_0"]), g.data(attrs["WEIGHTS_0"])
        self.assertEqual(len(joints), len(weights))
        blends = 0
        for js, ws in zip(joints, weights):
            self.assertAlmostEqual(sum(ws), 1.0, places=6)
            self.assertTrue(all(w >= 0 for w in ws))
            used = [j for j, w in zip(js, ws) if w > 0]
            self.assertEqual(len(used), len(set(used)))
            if len(used) > 1:
                blends += 1
        self.assertGreater(blends, 0)

    def test_a_rope_hangs_as_a_catenary(self):
        for length in (2.02, 2.6, 5):
            k, _ = ropes(FILM + f"c = rope([(-1,0,3),(1,0,3)], length={length})\nb = sphere(0.1,at=(0,3,1))\ndrop(b)\n")
            for f in (0, 60, 120):
                self.assertAlmostEqual(3 - min(p[2] for p in k["c"][f]), sag(2, length), delta=0.004)
                self.assertAlmostEqual(long(k["c"][f]), length, delta=0.002 * length)

    def test_a_ball_on_a_rope_is_a_pendulum(self):
        for deg in (10, 60):
            s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
            paths, _ = film(FILM + f"b = sphere(0.05,at=({s},0,{2 - c}),segs=48)\nc = rope([(0,0,2),({0.95 * s},0,{2 - 0.95 * c})], to=b, r=0.005)\ndrop(b, density=7800)\n")
            a, b = 1.0, math.cos(math.radians(deg / 2))
            for _ in range(9):
                a, b = (a + b) / 2, math.sqrt(a * b)
            ts = crossings([p[0] for p in paths["b"][0]])
            period = 2 * math.pi * math.sqrt(1 / G) / a
            self.assertAlmostEqual(2 * (ts[1] - ts[0]), period, delta=0.01 * period)

    def test_what_is_very_heavy_does_not_stretch_it(self):
        for density in (1000, 1e7):
            k, out = ropes(FILM + f"b = sphere(0.2,at=(0.6,0,1.2))\nc = rope([(0,0,2),(0.48,0,1.36)], to=b)\ndrop(b, density={density:.0f})\n")
            length = math.hypot(0.48, 0.64)
            for ps in k["c"]:
                self.assertAlmostEqual(long(ps), length, delta=0.01 * length)

    def test_a_rope_with_a_free_end_hangs_down(self):
        out = json.loads(bob("render(frames=200, fps=10)\nc = rope([(0,0,2),(1,0,2)], free=true)\n").stdout)
        # Air slows it a little: after 20 s it hangs down.
        self.assertRegex(out["log"][-1], r"^rope c: ends at 0\.99\d* of 1|^rope c: ends at 1 of 1")

    def test_a_rope_lies_over_a_bar(self):
        k, out = ropes(FILM + "bar = cyl(0.1,0.6,axis=y,at=(0,0,1))\na = sphere(0.1,at=(-0.3,0,0.6))\nb = sphere(0.1,at=(0.3,0,0.6))\nc = rope([(-0.3,0,0.7),(-0.12,0,1.08),(0,0,1.14),(0.12,0,1.08),(0.3,0,0.7)], a, b, r=0.02)\ndrop([a,b])\n")
        self.assertGreater(max(p[2] for p in k["c"][-1]), 1.1)
        self.assertIn("hits bar", " ".join(out["log"]))

    def test_a_chain_has_its_links(self):
        data, out = glb(FILM + "c = rope([(0,0,2),(0,0,1)], link=torus(0.03,0.007)|scale(1.5,1,1), every=0.0625)\nb = sphere(0.1)\ndrop(b)\n")
        n = struct.unpack("<I", data[12:16])[0]
        names = [x.get("name", "") for x in json.loads(data[20 : 20 + n])["nodes"]]
        # And as many joints that lie between two.
        self.assertEqual(sum(x.startswith("link.") for x in names), 2 * 16)
        self.assertEqual(out["parts"]["c"]["watertight"], True)

    def test_millimetres_and_metres_do_the_same(self):
        ends = []
        for k in (1, 1000):
            got, _ = ropes(FILM + ("units(mm)\n" if k > 1 else "") + f"b = sphere({0.1 * k},at=(0,0,{k}))\nc = rope([(0,0,{2 * k}),(0,0,{1.1 * k})], to=b)\ndrop(b, speed=(1,0,0))\n".replace("to=b", f"to=b, r={0.01 * k}"))
            ends.append([[x / k for x in ps[-1]] for ps in got["c"]])
        self.assertGreater(max(p[0] for p in ends[0]), 0.2)
        self.assertLess(max(math.dist(a, b) for a, b in zip(*ends)), 0.002)

    def test_same_bytes(self):
        test_joints.Push().same("""render(frames=20, fps=20, size=(80,60))
b = sphere(0.06,at=(-0.2,0.1,0.3))
c = rope([(0,0,0.8),(-0.2,0.1,0.36)], to=b)
d = box(0.3,0.3,0.1,at=(0.4,0,0.1)) | shell(0.02)
e = box(0.05,at=(0.4,0,0.2))
drop(d, hollow=true, speed=(0.5,0,0))
drop([b,e])
""")

    def test_wrong_input_is_told(self):
        for line, want in (("rope()", "two or more points"), ("rope([(0,0,1)])", "two or more points"), ("rope([(0,0,1),(0,0,1)])", "two or more points"), ("rope([(0,0,1),(0,0,0)], r=0)", "r= and"),
                           ("rope([(0,0,1),(0,0,0)], lenght=2)", "'length'"), ('rope([(0,0,1),(0,0,0)], on="nobody")', "nobody"), ("rope([(0,0,1),(0,0,0)], link=3)", "rope: ")):
            out = json.loads(bob("b = box(1,1,1)\nc = " + line + "\n").stdout)
            self.assertFalse(out["ok"], line)
            self.assertIn(want, out["error"], line)
            self.assertNotRegex(out["error"], r"line (?!2)\d", line)


class Hollow(unittest.TestCase):
    def test_a_drawer_takes_things_along(self):
        for hollow in ("", ", hollow=true"):
            paths, _ = film(FILM + f"d = box(0.45,0.45,0.15,at=(0,0,0.6)) | shell(0.012)\nb = box(0.05,at=(0.1,0,0.57))\ndrop(b)\ndrop(d{hollow})\nslider(d, axis=x, limits=(0,0.6), target=0.4)\n")
            x, _, z = at(paths, "b", 2)
            if hollow:
                self.assertAlmostEqual(z, 0.525 + 0.012 + 0.025, delta=0.002)
                self.assertGreater(x, 0.4)
                self.assertLess(abs(x - 0.4), 0.2)
            else:
                self.assertLess(z, 0.1)

    def test_a_falling_box_keeps_what_is_in_it(self):
        paths, _ = film(FILM + 'c = box(0.4,0.3,0.25,z0=0.4) | shell(0.012)\ninst(sphere(0.035), name="a", at=[(0.1*i-0.05,0.09*k-0.045,0.47+0.08*j) for i in (0,1) for k in (0,1) for j in (0,1)])\ndrop("a")\ndrop(c, hollow=true, spin=(0,40,20))\n')
        box = at(paths, "c", 2)
        for i in range(8):
            p = at(paths, f"a_{i}", 2)
            self.assertLess(math.dist(p[:2], box[:2]), 0.25)
            self.assertAlmostEqual(p[2], 0.047, delta=0.075)
            self.assertGreater(p[2], 0.044)

    def test_a_box_in_a_box(self):
        paths, _ = film(FILM + "a = box(0.4,0.3,0.1,z0=0) | shell(0.012)\nb = box(0.3,0.2,0.08,z0=0.03) | shell(0.012)\nc = sphere(0.03,at=(0.05,0,0.12))\ndrop([a,b], hollow=true)\ndrop(c)\n")
        self.assertAlmostEqual(at(paths, "b", 2)[2], 0.012 + 0.04, delta=0.001)
        self.assertAlmostEqual(at(paths, "c", 2)[2], 0.024 + 0.03, delta=0.001)

    def test_a_rope_tied_to_a_rope_is_told(self):
        rope = "a = rope([(0,0,2),(0,0,1.5)], r=0.01)\n"
        for more in ("b = rope([(0,0,1.5),(0,0,1)], a, r=0.01)\n", "b = box(0.1,at=(0,0,1.4))\nhinge(b, a, at=(0,0,1.5))\n"):
            r = bob(FILM + rope + more)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("nothing can hold on to a rope", r.stdout + r.stderr)

    def test_ropes_joined_to_one_part_are_written(self):
        data, out = glb("a = [rope([(i/10,0,2),(i/10,1,1.5)], r=0.01) for i in range(2)] | join()\n")
        self.assertEqual(data[:4], b"glTF")
        self.assertIn("the GLB has it as a still", out["warnings"][0])


if __name__ == "__main__":
    unittest.main()
