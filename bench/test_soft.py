"""soft(): what a jelly, a cushion or a rubber ball does, measured on the shapes in the GLB that a film gives.

Run with BOB=bazel-bin/bob python3 bench/test_soft.py.
"""
import math
import unittest

from test_cloth import cloths, middle, moved
from test_physics import bob, film

FILM = "render(frames=%d, fps=30)\n"
BALL = "b = sphere(0.2,z0=0.3) | soft(%s)\n"


def volume(tris, p):
    v = 0
    for i, j, k in tris:
        a, b, c = p[i], p[j], p[k]
        v += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    return v / 6


def tall(p):
    return max(q[2] for q in p) - min(q[2] for q in p)


class Soft(unittest.TestCase):
    def test_a_ball_squashes_and_springs_back(self):
        c, out = cloths(FILM % 151 + BALL % "")
        tris, frames = c["b"]
        for now in frames[::3]:
            self.assertGreater(min(q[2] for q in now), -0.002)
            self.assertAlmostEqual(volume(tris, now) / volume(tris, frames[0]), 1, delta=0.01)
        flat = min(map(tall, frames))
        self.assertLess(flat, 0.32)
        self.assertGreater(tall(frames[-1]), 0.33)
        self.assertGreater(max(map(tall, frames[10:20])), 0.38)
        # It lies still at the end, where it fell.
        self.assertLess(moved(frames[-1], frames[-10]), 0.004)
        self.assertLess(math.hypot(*middle(frames[-1])[:2]), 0.05)
        self.assertIn("soft b: hits the ground (0.23", " ".join(out["log"]))
        self.assertRegex(" ".join(out["log"]), r"squashed by \d+\.\d % \(at most 1\d\.\d %\)")

    def test_stiffness_goes_from_jelly_to_rubber(self):
        flat = [min(map(tall, cloths(FILM % 31 + BALL % x)[0]["b"][1])) for x in ("stiffness=0", "", "stiffness=1")]
        self.assertLess(flat[0], 0.22)
        self.assertLess(flat[0], flat[1] - 0.03)
        self.assertLess(flat[1], flat[2] - 0.05)
        self.assertGreater(flat[2], 0.36)

    def test_a_cushion_carries_a_ball(self):
        s = "render(frames=121, fps=60)\nc = box(0.6,0.6,0.2,z0=0) | bevel(all,0.05,3) | soft()\nb = sphere(0.1,z0=0.3) | drop(density=600)\n"
        c, out = cloths(s)
        at = film(s)[0]["b"][0]
        for a, now in zip(at[::4], c["c"][1][::4]):
            self.assertGreater(min(math.dist(q, a) for q in now), 0.085)
        self.assertGreater(at[-1][2], 0.24)
        self.assertNotIn("through", " ".join(out["log"]))

    def test_it_sticks_to_what_carries_it(self):
        c, out = cloths(FILM % 61 + "p = box(0.6,0.6,0.02,z0=0.5) | move(0.2*sin(3*t),0,0)\nj = box(0.2,z0=0.52) | move(0.2*sin(3*t),0,0) | soft(p, stiffness=0)\n")
        tris, frames = c["j"]
        for now in frames[::5]:
            self.assertAlmostEqual(volume(tris, now) / volume(tris, frames[0]), 1, delta=0.02)
            self.assertGreater(tall(now), 0.1)
        low = [i for i, q in enumerate(frames[0]) if q[2] < 0.521]
        for k in (15, 30, 60):
            x = 0.2 * math.sin(k / 10)
            for i in low:
                self.assertAlmostEqual(frames[k][i][0], frames[0][i][0] + x, delta=0.004)
        # The top lags behind.
        top = [i for i, q in enumerate(frames[0]) if q[2] > 0.719]
        lag = [sum(f[i][0] for i in top) / len(top) - sum(f[i][0] for i in low) / len(low) for f in frames]
        self.assertGreater(max(lag) - min(lag), 0.02)
        self.assertIn("soft j to p", " ".join(out["log"]))

    def test_any_closed_shape_and_unit(self):
        # A cylinder has long thin triangles on its ends: it gets others.
        c, _ = cloths(FILM % 21 + "b = cyl(0.15,0.3,z0=0.1) | soft()\n")
        self.assertLess(len(c["b"][1][0]), 4000)
        c, _ = cloths('units("mm")\n' + FILM % 31 + "b = sphere(200,z0=300) | soft()\n")
        d, _ = cloths(FILM % 31 + BALL % "")
        for p, q in zip(c["b"][1][::5], d["b"][1][::5]):
            self.assertAlmostEqual(tall(p) / 1000, tall(q), delta=0.01)

    def test_each_run_is_the_same(self):
        s = FILM % 21 + BALL % ""
        self.assertEqual(cloths(s)[0], cloths(s)[0])

    def test_errors_say_what_to_do(self):
        for s, say in (
            ("a = plane(1,1,t=0) | soft()", "takes a closed solid, not 'a'"),
            ("a = box(1) | soft(stiffness=2)", "stiffness= is from 0 (silk, jelly) to 1 (canvas, rubber)"),
            ("a = box(1,z0=1) | soft(every=0.001)", "too many points"),
            ("b = box(1)\na = box(1,z0=2) | soft(b)", "nothing of 'a' is where it is to be held"),
        ):
            r = bob(FILM % 5 + s + "\n")
            self.assertIn(say, r.stdout + r.stderr, s)


if __name__ == "__main__":
    unittest.main()
