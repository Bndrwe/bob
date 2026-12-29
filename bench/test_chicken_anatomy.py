"""Stage 3 Avian Full Lifecycle & Layered Plumage regression suite.

Verifies:
1. stdlib/fauna_aaa.pipe, stdlib/fauna_head_aaa.pipe, and stdlib/fauna_plumage_aaa.pipe emit 0 top-level parts.
2. `avian_base(age=0.0 / 0.5 / 1.0)` evaluates cleanly with WT=ok on all 12 closed anatomy parts,
   non-empty alpha-cutout plumage layers (alphaMode=MASK, doubleSided=True), strictly grounded feet (`z_min == 0.0`),
   and monotonic chick->pullet->adult height & comb growth.
3. Native `phys_bind` (`soft`, `feather`, `rigid`) exported in GLB `extras.bob_physics`.
4. Standalone `--compact` GLB export for 1 adult hen AND 1 chick (`check_glb == 0` errors).
5. `bench/cases/206_chicken_anatomy_base.pipe` exports full 3-stage lifecycle (`chick_`, `pullet_`, `hen_`)
   with `--compact` GLB and `check_glb == 0` errors.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_206 = Path(__file__).resolve().parent / "cases" / "206_chicken_anatomy_base.pipe"
CASE_207 = Path(__file__).resolve().parent / "cases" / "207_chicken_rooster_flock.pipe"
PART_NAMES = (
    "body",
    "wings",
    "tail",
    "leg_core",
    "leg_scutes",
    "leg_lips",
    "leg_creases",
    "leg_claws",
)
HEAD_PART_NAMES = (
    "head_eyes",
    "head_eyelids",
    "head_beak",
    "head_comb_wattles",
)
PLUMAGE_PART_NAMES = (
    "plumage_body",
    "plumage_neck_head",
    "plumage_wings",
    "plumage_tail",
)
WATERTIGHT_PART_NAMES = PART_NAMES + HEAD_PART_NAMES
ALL_PART_NAMES = WATERTIGHT_PART_NAMES + PLUMAGE_PART_NAMES


def parse_glb_json(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + jlen].decode("utf-8"))


def node_by_name(doc):
    return {n["name"]: n for n in doc.get("nodes", []) if "name" in n}


class ChickenAnatomyTests(unittest.TestCase):
    def run_bob(self, *args, script=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            cwd=ROOT,
            timeout=180,
        )

    def test_stdlib_zero_parts(self):
        for lib in ("stdlib/fauna_aaa.pipe", "stdlib/fauna_head_aaa.pipe", "stdlib/fauna_plumage_aaa.pipe"):
            r = self.run_bob("eval", "--json", "-", script=f'include("{lib}")\n')
            self.assertEqual(r.returncode, 0, f"{lib}: {r.stderr or r.stdout}")
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"], f"{lib}: eval not ok")
            self.assertEqual(rep["parts"], {}, f"{lib} must emit 0 top-level parts")

    def test_age_progression_watertight_plumage_and_compact_glb(self):
        heights = {}
        comb_vols = {}
        for age in (0.0, 0.5, 1.0):
            script = (
                'include("stdlib/fauna_aaa.pipe")\n'
                f"_b = avian_base(age={age}, seed=11)\n"
                + "\n".join(f"{name} = _b[{idx}]" for idx, name in enumerate(ALL_PART_NAMES))
                + "\n"
            )
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / f"bird_{age}.glb"
                r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), "-", script=script)
                self.assertEqual(r.returncode, 0, f"age={age}: {r.stderr or r.stdout}")
                rep = json.loads(r.stdout)
                self.assertTrue(rep["ok"], f"age={age}: eval not ok")
                for name in WATERTIGHT_PART_NAMES:
                    self.assertIn(name, rep["parts"], f"age={age}: missing {name}")
                    p = rep["parts"][name]
                    self.assertTrue(p["watertight"], f"age={age}: {name} not watertight: {p}")
                    self.assertGreater(p["volume"], 0.0, f"age={age}: {name} non-positive volume")
                    self.assertGreater(p["faces"], 0, f"age={age}: {name} empty mesh")
                for name in PLUMAGE_PART_NAMES:
                    self.assertIn(name, rep["parts"], f"age={age}: missing {name}")
                    p = rep["parts"][name]
                    self.assertGreater(p["faces"], 0, f"age={age}: {name} empty plumage layer")

                # Feet must be grounded cleanly at z_min == 0 (0 floating, 0 sunk).
                self.assertAlmostEqual(rep["parts"]["leg_core"]["bbox_min"][2], 0.0, places=4,
                                       msg=f"age={age}: leg_core not grounded at z=0")
                self.assertAlmostEqual(rep["parts"]["leg_claws"]["bbox_min"][2], 0.0, places=4,
                                       msg=f"age={age}: leg_claws not grounded at z=0")
                heights[age] = rep["parts"]["body"]["bbox_max"][2]
                comb_vols[age] = rep["parts"]["head_comb_wattles"]["volume"]

                # Verify standalone --compact GLB validity, MASK alpha-cutout plumage, & extras.bob_physics.
                errs, _ = check_glb(str(glb))
                self.assertEqual(errs, [], f"age={age}: check_glb errors: {errs}")
                doc = parse_glb_json(glb.read_bytes())
                nodes = node_by_name(doc)
                masked_mats = [m for m in doc.get("materials", []) if m.get("alphaMode") == "MASK" and m.get("doubleSided")]
                self.assertGreaterEqual(len(masked_mats), 1, f"age={age}: missing MASK+doubleSided plumage material")
                expected_kinds = {
                    "body": "soft",
                    "wings": "feather",
                    "tail": "feather",
                    "leg_core": "rigid",
                    "leg_scutes": "rigid",
                    "leg_lips": "rigid",
                    "leg_creases": "rigid",
                    "leg_claws": "rigid",
                    "head_eyes": "rigid",
                    "head_eyelids": "soft",
                    "head_beak": "rigid",
                    "head_comb_wattles": "soft",
                    "plumage_body": "feather",
                    "plumage_neck_head": "feather",
                    "plumage_wings": "feather",
                    "plumage_tail": "feather",
                }
                for name, kind in expected_kinds.items():
                    self.assertIn(name, nodes, f"age={age}: node {name} missing in GLB")
                    pb = nodes[name].get("extras", {}).get("bob_physics")
                    self.assertIsNotNone(pb, f"age={age}: {name} missing extras.bob_physics")
                    self.assertEqual(pb["kind"], kind, f"age={age}: {name} wrong phys_bind kind")

        self.assertLess(heights[0.0], heights[0.5], f"chick must be shorter than pullet: {heights}")
        self.assertLess(heights[0.5], heights[1.0], f"pullet must be shorter than adult: {heights}")
        self.assertLess(comb_vols[0.0], comb_vols[0.5], f"comb/wattles must grow from chick to pullet: {comb_vols}")
        self.assertLess(comb_vols[0.5], comb_vols[1.0], f"comb/wattles must grow from pullet to adult: {comb_vols}")

    def test_case_206_compact_glb_and_full_lifecycle(self):
        self.assertTrue(CASE_206.exists(), "missing bench/cases/206_chicken_anatomy_base.pipe")
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "206_compact.glb"
            r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), str(CASE_206))
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            for prefix in ("hen_", "pullet_", "chick_"):
                for name in WATERTIGHT_PART_NAMES:
                    full = prefix + name
                    self.assertIn(full, rep["parts"], f"missing {full}")
                    self.assertTrue(rep["parts"][full]["watertight"], f"{full} not watertight")
                for name in PLUMAGE_PART_NAMES:
                    full = prefix + name
                    self.assertIn(full, rep["parts"], f"missing {full}")
                    self.assertGreater(rep["parts"][full]["faces"], 0, f"{full} empty plumage")
                self.assertAlmostEqual(rep["parts"][prefix + "leg_core"]["bbox_min"][2], 0.0, places=4)
                self.assertAlmostEqual(rep["parts"][prefix + "leg_claws"]["bbox_min"][2], 0.0, places=4)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"206 --compact GLB errors: {errs}")
            doc = parse_glb_json(glb.read_bytes())
            nodes = node_by_name(doc)
            for prefix in ("hen_", "pullet_", "chick_"):
                self.assertEqual(nodes[prefix + "body"]["extras"]["bob_physics"]["kind"], "soft")
                self.assertEqual(nodes[prefix + "plumage_body"]["extras"]["bob_physics"]["kind"], "feather")
                self.assertEqual(nodes[prefix + "plumage_tail"]["extras"]["bob_physics"]["kind"], "feather")
                self.assertEqual(nodes[prefix + "leg_core"]["extras"]["bob_physics"]["kind"], "rigid")

    def test_rooster_sex_spurs_sickle_and_compact_glb_budget(self):
        reps = {}
        sizes = {}
        for sex, max_bytes in (("hen", 1_100_000), ("rooster", 1_200_000)):
            script = (
                'include("stdlib/fauna_aaa.pipe")\n'
                f'_b = avian_base(age=1.0, sex="{sex}", seed=17)\n'
                + "\n".join(f"{name} = _b[{idx}]" for idx, name in enumerate(ALL_PART_NAMES))
                + "\n"
            )
            with tempfile.TemporaryDirectory() as td:
                glb = Path(td) / f"{sex}_compact.glb"
                r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), "-", script=script)
                self.assertEqual(r.returncode, 0, f"sex={sex}: {r.stderr or r.stdout}")
                rep = json.loads(r.stdout)
                self.assertTrue(rep["ok"], f"sex={sex}: eval not ok")
                for name in WATERTIGHT_PART_NAMES:
                    self.assertTrue(rep["parts"][name]["watertight"], f"sex={sex}: {name} not watertight")
                    self.assertGreater(rep["parts"][name]["volume"], 0.0)
                for name in PLUMAGE_PART_NAMES:
                    self.assertGreater(rep["parts"][name]["faces"], 0)
                self.assertAlmostEqual(rep["parts"]["leg_core"]["bbox_min"][2], 0.0, places=4)
                self.assertAlmostEqual(rep["parts"]["leg_claws"]["bbox_min"][2], 0.0, places=4)
                errs, _ = check_glb(str(glb))
                self.assertEqual(errs, [], f"sex={sex}: check_glb errors: {errs}")
                sz = glb.stat().st_size
                self.assertLess(sz, max_bytes, f"{sex}_compact.glb too large: {sz}B >= {max_bytes}B")
                reps[sex] = rep
                sizes[sex] = sz

        # Rooster must be taller, have larger comb/wattles, real tarsal spurs on leg_claws, and taller sickle tail.
        self.assertGreater(reps["rooster"]["parts"]["body"]["bbox_max"][2], reps["hen"]["parts"]["body"]["bbox_max"][2] * 1.12)
        self.assertGreater(reps["rooster"]["parts"]["head_comb_wattles"]["volume"], reps["hen"]["parts"]["head_comb_wattles"]["volume"] * 1.8)
        self.assertGreater(reps["rooster"]["parts"]["leg_claws"]["bbox_max"][2], reps["hen"]["parts"]["leg_claws"]["bbox_max"][2] * 2.0)
        self.assertGreater(reps["rooster"]["parts"]["leg_claws"]["volume"], reps["hen"]["parts"]["leg_claws"]["volume"] * 1.5)
        self.assertGreater(reps["rooster"]["parts"]["plumage_tail"]["bbox_max"][2], reps["hen"]["parts"]["plumage_tail"]["bbox_max"][2] * 1.10)

    def test_case_207_rooster_flock_compact_glb(self):
        self.assertTrue(CASE_207.exists(), "missing bench/cases/207_chicken_rooster_flock.pipe")
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "207_compact.glb"
            r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), str(CASE_207))
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            for prefix in ("rooster_", "hen_", "chick_"):
                for name in WATERTIGHT_PART_NAMES:
                    full = prefix + name
                    self.assertIn(full, rep["parts"], f"missing {full}")
                    self.assertTrue(rep["parts"][full]["watertight"], f"{full} not watertight")
                for name in PLUMAGE_PART_NAMES:
                    full = prefix + name
                    self.assertIn(full, rep["parts"], f"missing {full}")
                    self.assertGreater(rep["parts"][full]["faces"], 0, f"{full} empty plumage")
                self.assertAlmostEqual(rep["parts"][prefix + "leg_core"]["bbox_min"][2], 0.0, places=4)
                self.assertAlmostEqual(rep["parts"][prefix + "leg_claws"]["bbox_min"][2], 0.0, places=4)
            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"207 --compact GLB errors: {errs}")


if __name__ == "__main__":
    unittest.main()
