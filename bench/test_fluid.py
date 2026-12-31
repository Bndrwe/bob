"""fluid(): water keeps its volume, comes to rest level, goes through no wall, carries what is light and is closed in every file.

Run with BOB=bazel-bin/bob python3 bench/test_fluid.py.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from test_physics import BOB, bob

GLASS = "glass = cylinder(0.04,0.1,z0=0) | cut(cylinder(0.039,0.1,z0=0.001))\n"
TANK = "tank = box(0.24,0.24,0.3,z0=0) | cut(box(0.2,0.2,0.3,z0=0.02))\n"
SAID = re.compile(r"(\w+): (\d+) drops, size (\S+), volume (\d+) %, on the ground (\d+) %, left the scene (\d+) %, (at rest|still moving) after (\S+) s")


def said(script, *args):
    """The parts, and (drops, size, volume, on the ground, gone, at rest, after) of each fluid."""
    r = bob(script, *args, timeout=300)
    if r.returncode:
        raise AssertionError(r.stdout + r.stderr)
    j = json.loads(r.stdout)
    all = {}
    for x in j["log"]:
        m = SAID.fullmatch(x)
        if m:
            n, size, volume, ground, gone, rest, after = m.groups()[1:]
            all[m[1]] = (int(n), float(size), int(volume), int(ground), int(gone), rest == "at rest", float(after))
    return j["parts"], all


class Fluids(unittest.TestCase):
    def lies(self, parts, told, volume, lo, hi, level):
        """It lies between `lo` and `hi`, is closed, and has its volume."""
        w = parts["water"]
        n, size, kept, ground, gone, rest, _ = told["water"]
        self.assertTrue(rest and w["watertight"], told)
        self.assertEqual((ground, gone), (0, 0))
        self.assertAlmostEqual(w["volume"] / volume, 1, delta=0.08)
        self.assertAlmostEqual(kept, 100, delta=8)
        for i in range(3):
            self.assertGreater(w["bbox_min"][i], lo[i] - 0.15 * size)
            self.assertLess(w["bbox_max"][i], hi[i] + 0.15 * size)
        # Its rim is up to a drop and a half higher.
        self.assertAlmostEqual(w["bbox_max"][2], level, delta=1.6 * size)

    def test_it_stands_in_a_glass_with_a_thin_wall(self):
        parts, told = said(GLASS + "water = cylinder(0.0385,0.05,z0=0.0015)\nfluid(water, size=0.004)")
        self.lies(parts, told, 3.14159 * 0.0385**2 * 0.05, (-0.039, -0.039, 0.001), (0.039, 0.039, 0.1), 0.0497)

    def test_a_block_falls_into_a_tank(self):
        parts, told = said(TANK + "water = box(0.1,0.19,0.16,z0=0.04) | move(-0.04,0,0)\nfluid(water, size=0.011)")
        self.lies(parts, told, 0.1 * 0.19 * 0.16, (-0.1, -0.1, 0.02), (0.1, 0.1, 0.3), 0.096)

    def test_units_and_threads_change_nothing(self):
        cup = "units('%s')\ncup = box(%g,%g,%g,z0=0) | cut(box(%g,%g,%g,z0=%g))\nwater = box(%g,%g,%g,z0=%g)\nfluid(water, size=%g)\nrender(threads=%d)"
        sizes = (0.05, 0.05, 0.06, 0.046, 0.046, 0.06, 0.002, 0.03, 0.03, 0.03, 0.006, 0.0035)
        with tempfile.TemporaryDirectory() as d:
            files = []
            for i, (unit, k, threads) in enumerate((("m", 1, 1), ("m", 1, 4), ("mm", 1000, 3))):
                f = f"{d}/{i}.stl"
                _, told = said(cup % (unit, *(x * k for x in sizes), threads), "--out", f)
                self.assertEqual(told["water"][3:6], (0, 0, True))
                files.append((Path(f).read_bytes(), told["water"]))
            self.assertEqual(files[0], files[1])
            self.assertEqual(files[0][1][0], files[2][1][0])

    def test_files_are_closed(self):
        with tempfile.TemporaryDirectory() as d:
            for end in ("stl", "obj", "glb", "3mf"):
                f = f"{d}/w.{end}"
                said(GLASS + "water = cylinder(0.03,0.04,z0=0.01)\nfluid(water, size=0.004)", "--out", f)
                r = subprocess.run([BOB, "inspect", "--json", f], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                j = json.loads(r.stdout)
                self.assertEqual([p["watertight"] for p in j["parts"].values()], [True], end)

    def test_a_jug_that_moves_holds_it(self):
        _, told = said("render(frames=60, fps=30)\njug = cylinder(0.04,0.16,z0=0.1) | cut(cylinder(0.0385,0.16,z0=0.1015)) | rot(0,20*sin(4*t),0,origin=(0,0,0.18)) | move(0.05*sin(8*t),0,0)\npush(jug)\nwater = cylinder(0.038,0.05,z0=0.102)\nfluid(water, size=0.005)")
        n, _, _, ground, gone, _, after = told["water"]
        self.assertEqual((ground, gone), (0, 0))
        self.assertGreater(after, 1.9)

    def test_what_is_light_floats(self):
        z = {}
        for density in (300, 3000):
            parts, _ = said(TANK + f"water = box(0.19,0.19,0.1,z0=0.025)\nfluid(water, size=0.012)\nball = sphere(0.035,at=(0.01,0,0.2)) | drop(density={density})")
            z[density] = parts["ball"]["bbox_min"][2]
        self.assertAlmostEqual(z[3000], 0.02, delta=0.003)
        self.assertGreater(z[300], 0.075)

    def test_honey_is_slower_than_water(self):
        block = "render(frames=13, fps=30)\nwater = box(0.1,0.1,0.1,z0=0)\nfluid(water, size=0.01, viscosity=%g)"
        ground = [said(block % v)[1]["water"][3] for v in (0.001, 20)]
        self.assertGreater(ground[0], 2 * ground[1])

    def test_it_flows_for_a_time(self):
        _, told = said("render(frames=31, fps=30)\n" + TANK + "water = cylinder(0.02,0.04,z0=0.25)\nfluid(water, speed=(0,0,-0.8), flow=0.5, size=0.008)")
        n, size, _, ground, gone, _, _ = told["water"]
        # A rod of 0.4 m that is 0.04 m across.
        self.assertAlmostEqual(n * size**3 / (3.14159 * 0.02**2 * 0.4), 1, delta=0.1)
        self.assertEqual((ground, gone), (0, 0))

    def test_all_of_it_may_leave(self):
        _, told = said("render(frames=10, fps=2)\nfloor = box(0.1,0.1,0.02,z0=-0.02)\nwater = box(0.05,0.05,0.05,z0=0.1)\nfluid(water, speed=(8,0,3), size=0.01)")
        self.assertEqual(told["water"][4], 100)

    def test_a_puddle_keeps_together(self):
        parts, told = said("water = box(0.1,0.1,0.06,z0=0.005)\nfluid(water, size=0.006)")
        n, size, volume, ground, gone, rest, _ = told["water"]
        w = parts["water"]
        self.assertTrue(rest and w["watertight"], told)
        self.assertEqual(gone, 0)
        self.assertGreater(volume, 70)
        # One piece without a hole.
        self.assertEqual((w.get("components", 1), w.get("genus", 0)), (1, 0))

    def test_cloth_and_soft_parts_pass_through(self):
        for part in ("plane(0.1,0.1,t=0,z0=0.15) | cloth(every=0.02)", "box(0.05,0.05,0.05,z0=0.13) | soft(every=0.02)"):
            it = TANK + f"it = {part}\n"
            wet, told = said(it + "water = box(0.19,0.19,0.06,z0=0.025)\nfluid(water, size=0.014)")
            self.assertEqual(wet["it"], said(it)[0]["it"])
            # It lies at the bottom.
            self.assertLess(wet["it"]["bbox_min"][2], 0.03)
            self.assertEqual(told["water"][3:5], (0, 0))

    def test_errors(self):
        for script in ("rock = box(1,1,1)\nwater = box(0.2,0.2,0.2,z0=0.2)\nfluid(water)", "water = box(1,1,1,z0=0)\nfluid(water, size=0.002)"):
            r = bob(script)
            self.assertEqual(r.returncode, 1)
            self.assertIn("fluid: no room for drops, or too many", r.stdout + r.stderr)
        r = bob("water = box(1,1,1,z0=0)\nfluid('wine')")
        self.assertEqual(r.returncode, 1)
        self.assertIn("'wine'", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
