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


if __name__ == "__main__":
    unittest.main()
