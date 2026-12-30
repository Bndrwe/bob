#!/usr/bin/env python3
"""A picture is the same on one thread and on several, for which the parts are made apart and then joined."""
from pathlib import Path
import runpy
import unittest

run = runpy.run_path(str(Path(__file__).with_name("test_default_look.py")))["run"]
# Looks with records of their own for every triangle: rounded edges, UVs, the places before a bend, strands; and what is
# told by the number of a material: grain, a glow, many alike.
SCENE = """
render(size=(96,72), spp=2, threads=%d)
top = box(1.6, 0.9, 0.06, z0=0.7) | bevel(all, 0.01, segs=4) | subsurf(3) | mat("walnut")
ball = sphere(0.25, segs=80, at=(0,0,1)) | mat("marble") | fur(length=0.05, density=0.1)
cloth = sheet([[(x*0.05, y*0.05, 0.1*sin(x)) for x in range(40)] for y in range(40)], at=(-1,-1.4,0.3)) | unwrap() | mat("fabric", color="#884422")
rig = skeleton([("a",(0,0,0),(0,0,0.5),0), ("b",0,(0,0,1),"a")])
post = cyl(0.12, 1, z0=0, segs=48) | subsurf(2) | bind(pose(rig, b=(0,40,0))) | move(-1.2,0,0) | mat("oak")
lamp = sphere(0.08, segs=40, at=(1,0,1.2)) | mat("lamp", emissive=(1,0.7,0.4), emission_strength=8)
_peg = cyl(0.03, 0.2, segs=64)
pegs = join([_peg | move(i*0.1-0.8, -0.6, 0.85) for i in range(16)]) | mat("brass")
"""


class Threads(unittest.TestCase):
    def test_same_picture(self):
        one = run(SCENE % 1, "a.png")
        for n in (2, 7):
            self.assertEqual(one, run(SCENE % n, "a.png"), n)


if __name__ == "__main__":
    unittest.main()
