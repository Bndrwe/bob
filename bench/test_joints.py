"""push(), hinge() and slider(): parts that push others, turn about a pin, slide on a rail and are driven, as the laws of motion say.

Films are read back from the GLB that they give. Run with BOB=bazel-bin/bob python3 bench/test_joints.py.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_physics import BOB, G, bob, film, glb, turned

FILM = "render(frames=121, fps=60)\n"


def at(paths, name, second):
    return paths[name][0][round(second * 60)]


class Push(unittest.TestCase):
    def test_a_piston_moves_what_it_hits(self):
        paths, _ = film(FILM + """piston = box(0.4,0.2,0.2,z0=0) | move(-0.6+0.5*min(t,1),0,0)
block = box(0.1,at=(-0.2,0,0.05))
push(piston)
drop(block, bounce=0, friction=0.4)
""")
        # The piston's face goes from -0.4 to 0.1 at 0.5 m/s, and the block lies before it.
        for s in (0.6, 0.8, 1.0):
            self.assertAlmostEqual(at(paths, "block", s)[0], -0.4 + 0.5 * s + 0.05, delta=0.003)
        # Then it slides on as far as friction lets it.
        self.assertAlmostEqual(at(paths, "block", 2)[0], 0.15 + 0.5**2 / (2 * 0.4 * G), delta=0.006)
        self.assertAlmostEqual(at(paths, "block", 2)[2], 0.05, delta=0.002)

    def test_a_bat_sends_a_ball_off_twice_as_fast(self):
        paths, _ = film(FILM + """bat = box(0.1,0.4,0.4) | move(-1+3*t,0,0)
ball = sphere(0.05)
push(bat)
drop(ball, gravity=0, bounce=1, floor=-9)
""")
        v = (at(paths, "ball", 1.5)[0] - at(paths, "ball", 1)[0]) / 0.5
        self.assertAlmostEqual(v, 6, delta=0.06)

    def test_a_lift_carries(self):
        paths, _ = film(FILM + "lift = box(1,1,0.1) | move(0,0,0.05+0.3*t)\nb = box(0.1,at=(0.2,0,0.15))\npush(lift)\ndrop(b)\n")
        for s in (0.5, 1, 1.9):
            self.assertAlmostEqual(at(paths, "b", s)[2], 0.15 + 0.3 * s, delta=0.004)

    def test_a_turntable_carries_round(self):
        # 90 degrees a second at 0.3 m ask for 0.74 m/s2, less than friction gives.
        paths, _ = film(FILM + "disc = cyl(0.5,0.1) | rot(0,0,90*t) | move(0,0,0.05)\nb = box(0.06,at=(0.3,0,0.13))\npush(disc)\ndrop(b)\n")
        x, y, _ = at(paths, "b", 1.9)
        self.assertAlmostEqual(math.hypot(x, y), 0.3, delta=0.02)
        self.assertAlmostEqual(math.degrees(math.atan2(y, x)), 171, delta=5)

    def test_a_ball_rolls_on_what_pushes(self):
        # As on what stands still, and that is near 5/7 of what slides without friction: a ball that rolls is slowed a little.
        ways = []
        for word in ("push(table)", ""):
            paths, _ = film(FILM + "table = box(3,3,0.02,z0=-0.02) | rot(12,0,0)\nball = sphere(0.05,at=(0,1,0.051)) | rot(12,0,0)\n" + word + "\ndrop(ball, density=7800, floor=-9)\n")
            ways.append(math.dist(at(paths, "ball", 0), at(paths, "ball", 1)))
        self.assertAlmostEqual(ways[0], ways[1], delta=5e-4)
        self.assertAlmostEqual(ways[0] / (5 / 7 * G * math.sin(math.radians(12)) / 2), 0.9, delta=0.1)

    def test_a_scoop_that_is_hollow_holds(self):
        paths, _ = film(FILM + "cup = box(0.3,0.3,0.2) | shell(0.02) | move(0.4*t,0,0.1)\nb = sphere(0.04,at=(0,0,0.1))\npush(cup)\ndrop(b)\n")
        x, y, z = at(paths, "b", 2)
        self.assertLess(abs(x - 0.8), 0.13)
        self.assertGreater(z, 0.05)

    def test_a_slow_push_wakes_a_row(self):
        # They sleep when it comes, at 0.1 m/s.
        paths, _ = film(FILM + """p = box(0.1,0.2,0.1,z0=0) | move(-0.11+0.1*max(t-1,0),0,0)
inst(box(0.1), name="b", at=[(0.1*i,0,0.05) for i in range(4)])
push(p)
drop("b")
""")
        self.assertAlmostEqual(at(paths, "b_3", 1)[0], 0.3, delta=0.001)
        self.assertAlmostEqual(at(paths, "b_3", 2)[0], 0.3 + 0.09, delta=0.004)

    def test_without_push_nothing_is_pushed(self):
        paths, _ = film(FILM + "p = box(0.1,0.2,0.1,z0=0) | move(-0.3+t,0,0)\nb = box(0.1,at=(0,0,0.05))\ndrop(b)\n")
        self.assertLess(math.dist(at(paths, "b", 0), at(paths, "b", 2)), 1e-4)

    def test_same_bytes(self):
        script = """render(frames=20, fps=20, size=(80,60))
p = cyl(0.1,0.4,axis=x) | rot(0,0,40*t) | move(-0.6+t,0,0.1)
inst(box(0.1), name="b", at=[(0.11*(i%3),0.11*(i//3),0.05) for i in range(9)])
push(p)
drop("b")
"""
        self.same(script)

    def same(self, script):
        one = glb(script)[0]
        self.assertEqual(one, glb(script)[0])
        self.assertEqual(one, glb(script.replace("60))", "60), threads=1)"))[0])
        with tempfile.TemporaryDirectory() as d:
            # Pictures may be made by several threads, each with a world of its own.
            for n in "1", "4":
                r = bob(script.replace("60))", f"60), spp=1, threads={n})"), "-q", "--render", f"{d}/{n}.png")
                self.assertEqual(r.returncode, 0, r.stdout)
            for k in range(20):
                self.assertEqual((Path(d) / f"1_{k:04}.png").read_bytes(), (Path(d) / f"4_{k:04}.png").read_bytes(), k)

    def test_wrong_input_is_told(self):
        for line, want in (("push()", "push"), ('push("nobody")', "nobody"), ("push(b, speed=2)", "speed"), ("push(g)", "keep its shape")):
            out = json.loads(bob("render(frames=3)\nb = box(1,1,1)\ng = box(1,1,1+t)\na = box(1,1,1,at=(9,0,0))\ndrop(a)\n" + line + "\n").stdout)
            self.assertFalse(out["ok"], line)
            self.assertIn(want, out["error"], line)


def angles(paths, name, axis):
    """How far part `name` has turned about the axis with that number in each frame, in degrees, counted on past 180."""
    out = [0.0]
    for q in paths[name][1]:
        a = math.degrees(2 * math.atan2(q[axis], q[3]))
        out.append(a + 360 * round((out[-1] - a) / 360))
    return out[1:]


def off(paths, name, pin):
    """The most that the point `pin` of the part has left its place."""
    ps, qs = paths[name]
    o = [a - b for a, b in zip(pin, ps[0])]
    return max(math.dist([a + b for a, b in zip(p, turned(q, o))], pin) for p, q in zip(ps, qs))


def crossings(xs):
    """The times at which `xs`, one a frame, goes through zero."""
    return [(i + a / (a - b)) / 60 for i, (a, b) in enumerate(zip(xs, xs[1:])) if a * b < 0]


class Joints(unittest.TestCase):
    def test_same_bytes(self):
        Push().same("""render(frames=20, fps=20, size=(80,60))
p = cyl(0.1,0.4,axis=x) | move(-0.6+t,0,0.2)
door = box(0.5,0.04,0.4,at=(0,0.3,0.25))
b = sphere(0.06,at=(-0.2,0.1,0.3))
push(p)
hinge(door, at=(-0.25,0.3,0), limits=(0,90), target=80 if t>0.3 else 10)
drop(b)
""")

    def test_wrong_input_is_told(self):
        for line, want in (("hinge(b)", "hinge, slider: take at="), ("slider(b, limits=(1,2))", "limits=(least, most)"), ('slider("nobody")', "nobody"), ('slider(b, "nobody")', "nobody"),
                           ("hinge(b, at=(0,0,0), axis=(0,0,0))", "axis must be"), ("hinge(b, at=(0,0,0), sped=2)", "speed"), ("slider()", "no part"),
                           ('inst(b, name="c", at=[(3,0,0),(6,0,0)])\nhinge("c", at=(3,0,0))', "'c'"), ('inst(b, name="c", at=[(3,0,0),(6,0,0)])\nhinge(b, "c", at=(3,0,0))', "'c'")):
            out = json.loads(bob("b = box(1,1,1)\n" + line + "\n").stdout)
            self.assertFalse(out["ok"], line)
            self.assertIn(want, out["error"], line)

    def test_a_flipper_strikes_when_it_is_told(self):
        script = FILM + "f = box(0.2,0.02,0.02,at=(0.1,0,0))\nb = sphere(0.02,at=(0.15,0.09,0))\nhinge(f, at=(0,0,0), limits=(0,50), target=50 if t>=0.5 and t<1 else 0, speed=900)\ndrop(b, gravity=0, floor=-9)\n"
        paths, out = film(script)
        a = angles(paths, "f", 2)
        self.assertLess(max(map(abs, a[:30])), 0.1)
        self.assertAlmostEqual(a[45], 50, delta=0.3)
        self.assertAlmostEqual(a[-1], 0, delta=0.3)
        self.assertAlmostEqual(math.dist(at(paths, "b", 0), at(paths, "b", 0.5)), 0, delta=1e-4)
        self.assertRegex(out["log"][-1], r"^hinge f: .*hits b at 21\.[0-3] degrees \(0\.5\d* s\)")
        # Its middle, 31 degrees up, less what its radius and half the flipper take: asin(30 / 175) is 9.9 degrees. At 0.15 m from the pin
        # 1.2 times as fast as what strikes it, if that is not slowed, and if nothing drives it on, as much less as the ball weighs there.
        v, i, m = math.radians(900) * 0.15 * 1.2, 0.08 * 0.2**2 / 3, 4 / 3 * math.pi * 0.02**3 * 1000 * 0.15**2
        got = math.dist(at(paths, "b", 1), at(paths, "b", 0.8)) / 0.2
        self.assertGreater(got, v * i / (i + m))
        self.assertLess(got, v)

    def test_a_chain_hangs_together(self):
        rows = [f"r{i} = box(0.2,0.03,0.03,at=({0.1+0.2*i},{0.04*(i%2)},2))" for i in range(6)]
        pins = [f"hinge(r{i}{', r%d' % (i - 1) if i else ''}, at=({0.2*i},0,2), axis=y)" for i in range(6)]
        paths, _ = film(FILM + "\n".join(rows + pins) + "\n")
        for f in range(120):
            ends = [[[x + y for x, y in zip(paths[f"r{i}"][0][f], turned(paths[f"r{i}"][1][f], (e, -0.04 * (i % 2), 0)))] for e in (-0.1, 0.1)] for i in range(6)]
            self.assertLess(math.dist(ends[0][0], (0, 0, 2)), 0.002)
            for a, b in zip(ends, ends[1:]):
                self.assertLess(math.dist(a[1], b[0]), 0.002, f)

    def test_a_still_shows_where_it_ends(self):
        out = json.loads(bob("lid = box(0.4,0.3,0.02,at=(0,0,0.5))\nhinge(lid, at=(0,0.15,0.5), axis=x, limits=(-40,40))\nprint(1)\n").stdout)
        self.assertRegex(" ".join(out["log"]), r"hinge lid: hits its limit at -?40 degrees .* ends at -?40 degrees")

    def test_a_door_hung_sideways_swings_like_a_pendulum(self):
        # A flap 0.5 m long on a pin along its upper edge, let go 10 and 80 degrees from where it hangs. Its period is that of a
        # plate, 2 pi sqrt(I / (m g d)), longer for a wide swing by 1 / agm(1, cos(a / 2)).
        for deg in (10, 80):
            paths, _ = film(FILM + f"flap = box(0.4,0.02,0.5,at=(0,0,-0.25)) | rot({deg},0,0) | move(0,0,1)\nhinge(flap, at=(0,0,1), axis=x, force=0)\n")
            a, b = 1.0, math.cos(math.radians(deg / 2))
            for _ in range(9):
                a, b = (a + b) / 2, math.sqrt(a * b)
            period = 2 * math.pi * math.sqrt((0.5**2 / 3 + 0.02**2 / 12) / (G * 0.25)) / a
            swing = [x + deg for x in angles(paths, "flap", 0)]
            ts = crossings(swing)
            self.assertAlmostEqual(2 * (ts[2] - ts[1]), period, delta=0.01 * period)
            # What it loses in a swing without friction, and how far the pin is off.
            self.assertGreater(max(map(abs, swing[60:])), 0.97 * deg)
            self.assertLess(off(paths, "flap", (0, 0, 1)), 0.0005)

    def test_a_motor_turns_as_fast_as_it_is_told(self):
        paths, out = film(FILM + "w = box(0.6,0.1,0.02,at=(0,0,1))\nhinge(w, at=(0,0,1), speed=75)\n")
        a = angles(paths, "w", 2)
        self.assertAlmostEqual(a[120] - a[60], 75, delta=0.1)
        self.assertIn("hinge w: ends at 15", out["log"][-1])
        self.assertIn("still moving 75 degrees a second", out["log"][-1])

    def test_force_turns_a_wheel_and_moves_a_car(self):
        # A wheel of 1 m radius: I = m r2 / 2, and M = 5 N m; a car of 20 kg with 40 N.
        m = 1000 * math.pi * 0.02
        paths, _ = film(FILM + "w = cyl(1,0.02,segs=96) | move(0,0,1)\nhinge(w, at=(0,0,1), speed=9999, force=5)\nc = box(0.2,0.2,0.5) | move(3,0,1)\nslider(c, axis=y, speed=99, force=40)\n")
        self.assertAlmostEqual(math.radians(angles(paths, "w", 2)[60]), 5 / (m / 2) / 2, delta=0.004)
        self.assertAlmostEqual(at(paths, "c", 1)[1], 1, delta=0.02)
        self.assertLess(abs(at(paths, "c", 1)[2] - 1), 1e-3)

    def test_a_lid_stops_at_its_limit(self):
        paths, out = film(FILM + "chest = box(0.4,0.26,0.2,z0=0) | shell(0.015)\nlid = box(0.4,0.26,0.02,z0=0.2)\nhinge(lid, chest, at=(0,0.13,0.2), axis=-x, limits=(0,104), speed=90)\n")
        a = angles(paths, "lid", 0)
        self.assertAlmostEqual(a[-1], -104, delta=0.1)
        self.assertGreater(min(a), -104.3)
        self.assertLess(off(paths, "lid", (0, 0.13, 0.2)), 0.0005)
        self.assertRegex(out["log"][-1], r"^hinge lid to chest: hits its limit at 10(3.9|4) degrees \(1\.1\d* s\), ends at 104 degrees$")

    def test_a_door_hits_its_frame(self):
        # A door on a pin at the middle of its thickness, 40 mm, 10 mm from the jamb: its corner is there at 30 degrees, as sin 30 is 10 / 20.
        paths, out = film(FILM + "frame = box(1.2,0.1,2.1,z0=0) | cut(box(0.92,0.2,4.02))\ndoor = box(0.9,0.04,2,z0=0.005)\nhinge(door, frame, at=(-0.45,0,0), speed=90)\n")
        self.assertAlmostEqual(angles(paths, "door", 2)[-1], 30, delta=0.1)
        self.assertLess(off(paths, "door", (-0.45, 0, 0)), 0.0005)
        self.assertRegex(out["log"][-1], r"hits frame at (30|29.9|30.1) degrees")

    def test_a_drawer_goes_to_its_target(self):
        paths, out = film(FILM + "c = box(0.5,0.5,0.2,z0=0) | cut(box(0.46,0.5,0.16,at=(0,-0.02,0.1)))\nd = box(0.45,0.45,0.15,at=(0,-0.02,0.1))\nslider(d, c, axis=-y, limits=(0,0.4), target=0.3)\n")
        self.assertAlmostEqual(at(paths, "d", 2)[1], -0.32, delta=0.001)
        # On its way at half a metre a second.
        self.assertAlmostEqual(at(paths, "d", 0.4)[1] - at(paths, "d", 0.2)[1], -0.1, delta=0.002)
        self.assertEqual(out["log"][-1], "slider d to c: ends at 0.3")

    def test_a_slide_goes_down_as_its_weight_pulls(self):
        s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
        paths, out = film(FILM + f"b = box(0.1,0.1,0.1) | move(0,0,3)\nslider(b, axis=({c},0,{-s}), force=0, limits=(0,1.5))\n")
        x, _, z = at(paths, "b", 0.5)
        self.assertAlmostEqual(x / c, G * s * 0.5**2 / 2, delta=0.02)
        x, _, z = at(paths, "b", 2)
        self.assertAlmostEqual(math.hypot(x, z - 3), 1.5, delta=0.001)
        self.assertRegex(out["log"][-1], r"hits its limit at 1.\d* \(0\.7\d* s\)")

    def test_a_lift_that_is_too_weak_stays(self):
        # 8 kg weigh 78.5 N.
        for force, up in ((70, False), (100, True)):
            paths, _ = film(FILM + f"b = box(0.2,z0=1)\nslider(b, axis=z, limits=(0,1), speed=0.2, force={force})\nq = box(0.1,at=(4,0,2))\ndrop(q)\n")
            z = at(paths, "b", 2)[2] - 1.1 if "b" in paths else 0
            self.assertAlmostEqual(z, 0.4 if up else 0, delta=0.02)

    def test_two_rods_keep_their_energy(self):
        paths, _ = film(FILM + "a = box(0.5,0.04,0.04,at=(0.25,0,2))\nb = box(0.5,0.04,0.04,at=(0.75,0.05,2))\nhinge(a, at=(0,0,2), axis=y, force=0)\nhinge(b, a, at=(0.5,0,2), axis=y, force=0)\n")
        # For each kilogram, from the places one frame before and after.
        def energy(f):
            e = 0
            for n in "ab":
                p, w = paths[n][0], angles(paths, n, 1)
                v = [(x - y) * 30 for x, y in zip(p[f + 1], p[f - 1])]
                spin = math.radians(w[f + 1] - w[f - 1]) * 30
                e += G * (p[f][2] - 2) + sum(x * x for x in v) / 2 + spin**2 * (0.5**2 + 0.04**2) / 24
            return e
        self.assertLess(max(abs(energy(f)) for f in range(2, 119)), 0.06 * G)
        # The second pin: an end of each.
        for f in range(120):
            ends = [[x + y for x, y in zip(paths[n][0][f], turned(paths[n][1][f], o))] for n, o in (("a", (0.25, 0, 0)), ("b", (-0.25, -0.05, 0)))]
            self.assertLess(math.dist(*ends), 0.001)

    def test_a_flap_on_a_moving_part_goes_with_it(self):
        paths, _ = film(FILM + "car = box(0.4,0.4,0.1) | move(0.5*t,0,1)\nflap = box(0.3,0.02,0.3,at=(0,0.3,0.8))\npush(car)\nhinge(flap, car, at=(0,0.3,0.95), axis=x)\n")
        for s in (0.5, 1, 2):
            self.assertAlmostEqual(at(paths, "flap", s)[0], 0.5 * s, delta=0.001)

    def test_millimetres_and_metres_do_the_same(self):
        ends = []
        for k in (1, 1000):
            paths, _ = film(FILM + ("units(mm)\n" if k > 1 else "") + f"f = box({0.4*k},{0.02*k},{0.5*k},at=(0,0,{0.75*k})) | rot(0,0,0)\nb = sphere({0.05*k},at=({0.05*k},{-0.3*k},{0.6*k}))\nhinge(f, at=(0,0,{k}), axis=x)\ndrop(b, speed=(0,3,0))\n")
            ends.append(angles(paths, "f", 0))
        self.assertGreater(max(map(abs, ends[0])), 15)
        self.assertLess(max(abs(a - b) for a, b in zip(*ends)), 0.5)


if __name__ == "__main__":
    unittest.main()
