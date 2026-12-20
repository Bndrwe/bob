"""Check build-envelope screening against reports from real Bob."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "dist/bob-linux-x86_64")).resolve()
TOOL = ROOT / "tools/bob_bed_fit.py"


def bob(script, fmt="--full"):
    return subprocess.run([str(BOB), "eval", fmt, "-"], input=script,
                          text=True, capture_output=True, timeout=10, check=True).stdout


class BedFit(unittest.TestCase):
    def screen(self, report, bed, unit="mm", *selection):
        args = ["--part", "piece"] if not selection else selection
        return subprocess.run([sys.executable, str(TOOL), "--bed-mm", *map(str, bed),
                               "--model-unit", unit, *args], input=report,
                              text=True, capture_output=True, timeout=10)

    def result(self, report, bed, unit="mm", *selection):
        out = self.screen(report, bed, unit, *selection)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_only_an_orthogonal_rotation_fits_at_exact_limits(self):
        data = self.result(bob('units("mm"); piece=box(75,35,20,at=(42,-5,8))'), (35,75,20))
        self.assertEqual(data["parts"], ["piece"])
        self.assertEqual(data["bed_mm"], [35,75,20])
        self.assertTrue(data["fits"])
        self.assertEqual(len(data["orientations"]), 6)
        self.assertFalse(data["orientations"][0]["fits"])
        self.assertEqual([row for row in data["orientations"] if row["fits"]],
                         [{"axes": "yxz", "size_mm": [35,75,20], "fits": True}])

    def test_near_miss_from_compact_json_rounding_is_not_a_fit(self):
        script = 'units("mm"); piece=box(100.00001,20,5)'
        data = self.result(bob(script), (100,20,5))
        self.assertFalse(data["fits"])
        self.assertGreater(data["orientations"][0]["size_mm"][0], 100)
        out = self.screen(bob(script, "--json"), (100,20,5))
        self.assertEqual(out.returncode, 2)
        self.assertIn("eval --full", out.stderr)

    def test_exact_fit_is_translation_invariant(self):
        for x in (0, 90.8, -90.8):
            with self.subTest(x=x):
                report = bob(f'units("mm"); piece=box(75,35,20,at=({x},0,0))')
                result = self.result(report, (75,35,20))
                self.assertTrue(result["fits"])
                self.assertAlmostEqual(result["orientations"][0]["size_mm"][0], 75)

    def test_translated_part_with_real_overhang_still_does_not_fit(self):
        report = bob('units("mm"); piece=box(75.00001,35,20,at=(90.8,0,0))')
        self.assertFalse(self.result(report, (75,35,20))["fits"])

    def test_model_units_use_millimetres_for_bounds_and_bed(self):
        for unit, size in (("cm", [20,30,40]), ("in", [50.8,76.2,101.6])):
            with self.subTest(unit=unit):
                # Use an asymmetric bed with room for fp scaling of these dimensions.
                data = self.result(bob(f'units("{unit}"); piece=box(2,3,4)'),
                                   [s + 0.001 for s in size], unit)
                self.assertEqual(data["model_unit"], unit)
                self.assertTrue(data["orientations"][0]["fits"])
                for expected, actual in zip(size, data["orientations"][0]["size_mm"]):
                    self.assertAlmostEqual(expected, actual, places=10)

    def test_scene_retains_relative_position_in_rigid_union(self):
        report = bob('units("mm"); left=box(10,12,8,at=(-18,4,6)); '
                     'right=box(8,6,4,at=(21,-5,10))')
        scene = self.result(report, (30,25,20), "mm", "--scene")
        self.assertEqual(scene["parts"], ["left", "right"])
        self.assertEqual(scene["orientations"][0]["size_mm"], [48,18,10])
        self.assertFalse(scene["fits"])
        for name in ("left", "right"):
            self.assertTrue(self.result(report, (30,25,20), "mm", "--part", name)["fits"])

    def test_reports_from_a_file_or_stdin_are_identical(self):
        report = bob('units("mm"); piece=box(2,3,4)')
        expected = self.result(report, (4,4,4))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            path.write_text(report, encoding="utf-8")
            run = subprocess.run([sys.executable, str(TOOL), str(path), "--bed-mm", "4", "4", "4",
                                  "--model-unit", "mm", "--part", "piece"],
                                 text=True, capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), expected)

    def test_rejects_invalid_dimensions_units_and_parts(self):
        report = bob('units("mm"); piece=box(2,3,4)')
        for bed, unit, part, error in (((0,4,4), "mm", "piece", "positive finite"),
                                       ((float("inf"),4,4), "mm", "piece", "positive finite"),
                                       ((4,4,4), "unknown", "piece", "invalid choice"),
                                       ((4,4,4), "mm", "missing", "unknown part")):
            with self.subTest(bed=bed, unit=unit, part=part):
                out = self.screen(report, bed, unit, "--part", part)
                self.assertEqual(out.returncode, 2)
                self.assertIn(error, out.stderr)
                self.assertEqual(out.stdout, "")

    def test_rejects_empty_failed_malformed_and_nonfinite_reports(self):
        valid = json.loads(bob('units("mm"); piece=box(2,3,4)'))
        data = valid["parts"]["piece"]
        cases = [("{bad", "report"), ('{"ok":false}', "report"),
                 (bob("a=1"), "no parts"),
                 (bob("piece=box(1)|cut(box(2))"), "no triangles"),
                 (bob("piece=box(1)") + bob("piece=box(2)"), "report")]
        for hi in ([1], ["3",5,7], [float("inf"),5,7], [1,float("nan"),7],
                   [True,5,7], [-5,5,7], [1e309,5,7]):
            data["bbox_max"] = hi
            cases.append((json.dumps(valid), "bounds"))
        data["bbox_max"] = [1e308, 1, 2]
        data["bbox_min"] = [-1e308, 0, 0]
        cases.append((json.dumps(valid), "bounds"))
        for report, error in cases:
            out = self.screen(report, (4,4,4))
            self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
            self.assertIn(error, out.stderr)
            self.assertEqual(out.stdout, "")
        data["bbox_max"][0] = 10**308
        data["bbox_min"][0] = -10**308
        out = self.screen(json.dumps(valid), (4,4,4), "in")
        self.assertEqual(out.returncode, 2)
        self.assertIn("bounds", out.stderr)


if __name__ == "__main__":
    unittest.main()
