"""Straight slides of closed parts. Run with BOB=/path/to/bob python3 bench/test_slide.py."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
THIN = """a = box(.01,.1,.1)
b = box(.01,.1,.1,at=(.1875,0,0))
"""


class Slide(unittest.TestCase):
    def evaluate(self, script, error=None, cwd=None):
        r = subprocess.run([BOB, "eval", "--json", "-"], input=script, cwd=cwd,
                           capture_output=True, text=True, timeout=30)
        report = json.loads(r.stdout)
        if error is not None:
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(error, report["error"])
        else:
            self.assertEqual(r.returncode, 0, report.get("error", r.stderr))
        return report

    def test_obstacle_between_samples(self):
        # Neither 4/24 nor 5/24 touches the stop.
        doc = self.evaluate(THIN + """
assert slide_clear(a,b) == 0
assert slide_clear(a,b,steps=1) == 0
assert slide_hit(a,b) == .1775
assert slide_hit(b,a,dir=-x) == .1775
assert slide_hit(moving=a,obstacle=b,dir=(-2,0,0),distance=-2) == .08875
""")
        self.assertEqual(set(doc["parts"]), {"a", "b"})

    def test_contact_at_ends_and_zero_motion(self):
        self.evaluate("""a = box(1)
b = box(1,at=(2,0,0))
assert slide_hit(a,b) == 1
assert slide_hit(b,a,dist=-1) == 1
assert slide_hit(a,b,dist=0) == -1
assert slide_hit(a,b,dist=.99999) == -1
assert slide_hit(a,a,dist=0) == 0
assert slide_hit(a,box(1,at=(1,0,0)),dir=-x) == 0
""")

    def test_edge_edge_contact_and_grazing(self):
        self.evaluate("""a = box(.01,1,.02)
b = box(.01,.02,1,at=(.1875,0,0))
assert slide_hit(a,b) == .1775
assert slide_clear(a,b) == 0
c = box(1)
assert slide_hit(c,box(1,at=(1.25,1,1))) == .25
assert slide_hit(c,box(1,at=(1.25,1,0))) == .25
assert slide_hit(c,box(1,at=(1.25,1.000001,0))) == -1
""")

    def test_hole_and_rim(self):
        self.evaluate("""plate = box(.02,.5,.5,at=(.51,0,0)) | cut(box(.2,.12,.12,at=(.51,0,0)))
p = box(.02,.08,.08)
assert slide_hit(p,plate) == -1
assert slide_clear(p,plate) == .02
assert slide_hit(p | move(0,.03,0),plate) == .49
""")

    def test_initial_containment_components_and_cavities(self):
        self.evaluate("""p = box(.1)
solid = box(1)
parts = join(box(.1,at=(2,0,0)),p)
overlap = join(solid,box(1,at=(0,.15,0)))
shell = solid | cut(box(.5))
assert slide_hit(parts,solid) == 0
assert slide_hit(solid,parts) == 0
assert slide_hit(p,overlap) == 0
assert slide_hit(p,shell,dist=0) == -1
assert slide_hit(p,shell) == .2
assert slide_hit(p,box(1) | cut(box(.1000000002)),dist=0) == -1
""")

    def test_negative_travel_and_extended_endpoints(self):
        self.evaluate(THIN + """
assert slide_clear(b,a,dist=-.15,steps=1) > 0
assert slide_clear(b,a,dist=-.15,steps=1,tol=.08) == 0
assert slide_clear(a,b,dist=-1,steps=1,tol=.25) == 0
assert slide_clear(a,b,dist=.15,steps=1,tol=.08) == 0
assert slide_hit(a,b,dist=.15) == -1
""")

    def test_scale_and_long_travel(self):
        self.evaluate("""a = box(.01,at=(10000,0,0))
b = box(.01,at=(10000.21,0,0))
assert slide_hit(a,b,dist=.2) == 1
assert slide_hit(a,b,dist=.199999) == -1
assert slide_hit(box(1),box(1,at=(1,3.01,0)),dir=(1,1,0),dist=1e12) == -1
assert slide_hit(box(5000,1,1),box(1,5000,1,at=(0,0,.9))) == 0
""")

    def test_translated_grazing_contact(self):
        for x in (0, 10000, -10000):
            script = f"""a = box(1,at=({x},0,0))
b = box(1,at=({x + 1.2},-.8,0))
print(slide_hit(a,b,dir=(1,1,0)))
assert slide_clear(a,b,dir=(1,1,0),steps=1) == 0
assert slide_hit(a,box(1,at=({x + 1.2},-.800001,0)),dir=(1,1,0)) == -1
"""
            self.assertAlmostEqual(float(self.evaluate(script)["log"][0]), math.sqrt(2) * .2, delta=1e-10)

    def test_finite_travel_with_large_face_normals(self):
        self.evaluate("""a = box(10)
b = box(10,at=(20,50,0))
assert slide_hit(a,b,dir=(1,1,0),dist=1e308) == -1
assert slide_clear(a,b,dir=(1,1,0),dist=1e308,steps=1) > 0
assert slide_hit(a,box(10,at=(20,20,0)),dir=(1,1,0),dist=1e308) > 0
""")

    def test_resolvable_gaps_at_large_scales(self):
        self.evaluate("""a = box(1)
b = box(1,at=(1e12,1000000000002.01,0))
assert slide_hit(a,b,dir=(1,1,0),dist=2e12) == -1
c = box(1e9,1,1)
d = box(1e9,1,1,at=(1000000000.00005,0,0))
assert slide_hit(c,d,dir=-x) == -1
assert slide_clear(c,d,dir=-x) > 0
""")

    def test_small_gap_far_from_origin(self):
        for x in (0, 1e12, -1e12):
            self.evaluate(f"""a = box(1,at=({x},0,0))
b = box(1,at=({x + 1.000244140625},0,0))
assert slide_hit(a,b,dir=-x) == -1
assert slide_hit(a,b,dir=y) == -1
assert slide_hit(a,b,dist=0) == -1
assert slide_hit(a,b) == .000244140625
assert slide_clear(a,b,dir=-x,steps=1) > 0
""")

    def test_extension_preserves_thin_solids(self):
        self.evaluate(THIN + """
assert slide_clear(a,b,steps=1,tol=1e16) == 0
assert slide_clear(b,a,steps=1,tol=1e16) == 0
assert slide_clear(a,b,dist=-1,steps=1,tol=1e16) == 0
assert slide_clear(a,b,dist=0,steps=1,tol=1e16) == 0
assert slide_clear(a,b,dir=y,steps=1,tol=1e16) > 0
""")

    def test_direction_magnitude_does_not_change_the_slide(self):
        for scale in ("2e-162", "1e-300", "1e300"):
            self.evaluate(f"""a = box(1)
b = box(1,at=(2,0,0))
assert slide_hit(a,b,dir=({scale},0,0)) == 1
assert slide_clear(a,b,dir=({scale},0,0)) == 0
assert slide_hit(b,a,dir=(-{scale},0,0)) == 1
""")

    def test_invalid_inputs(self):
        for args, error in [("a,b,dir=(0,0,0)", "dir"), ("a,b,dir=q", "dir"),
                            ("a,b,dist=1e309", "finite"), ("a,b,steps=4", "steps"),
                            ("a | cut(box(2)),b", "closed solids")]:
            with self.subTest(args=args):
                self.evaluate(THIN + f"print(slide_hit({args}))", error)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "open.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            self.evaluate(THIN + 'print(slide_hit(a,load("open.obj")))', "closed solids", d)

    def test_box_intervals(self):
        # Compare with the analytic slabs of the box expanded by the moving half extents.
        rng = random.Random(246)
        for i in range(80):
            size = [rng.uniform(.05, .8) for _ in range(3)]
            delta = [rng.uniform(-2, 2) for _ in range(3)]
            center = [v * rng.random() + rng.uniform(-.3, .3) for v in delta]
            ranges = [sorted(((c - h) / v, (c + h) / v)) for c, h, v in zip(center, size, delta)]
            start = max(0, *(r[0] for r in ranges))
            end = min(1, *(r[1] for r in ranges))
            want = start if start <= end else -1
            dims = ",".join(map(str, size))
            script = f"""a = box({dims})
b = box({dims}, at={tuple(center)})
print(slide_hit(a,b,dir={tuple(delta)},dist={math.hypot(*delta)}))
"""
            got = float(self.evaluate(script)["log"][-1])
            self.assertAlmostEqual(got, want, delta=1e-9, msg=script)


if __name__ == "__main__":
    unittest.main()
