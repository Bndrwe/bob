"""Stage 1 Avian Anatomy Base regression suite (stdlib/fauna_aaa.pipe + 206_chicken_anatomy_base.pipe).

Verifies:
1. stdlib/fauna_aaa.pipe emits 0 top-level parts (pure `def` macros).
2. `avian_base(age=0.0 / 0.5 / 1.0)` evaluates cleanly with WT=ok on every closed mesh part,
   strictly grounded feet (`z_min == 0.0`, 0 floating), and monotonic chick->pullet->adult height growth.
3. Native `phys_bind` (`soft`, `feather`, `rigid`) exported in GLB `extras.bob_physics`.
4. `bench/cases/206_chicken_anatomy_base.pipe` exports `--compact` GLB with `check_glb == 0` errors.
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
ALL_PART_NAMES = PART_NAMES + HEAD_PART_NAMES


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
        for lib in ("stdlib/fauna_aaa.pipe", "stdlib/fauna_head_aaa.pipe"):
            r = self.run_bob("eval", "--json", "-", script=f'include("{lib}")\n')
            self.assertEqual(r.returncode, 0, f"{lib}: {r.stderr or r.stdout}")
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"], f"{lib}: eval not ok")
            self.assertEqual(rep["parts"], {}, f"{lib} must emit 0 top-level parts")

    def test_age_progression_watertight_grounded_and_phys_bind(self):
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
                for name in ALL_PART_NAMES:
                    self.assertIn(name, rep["parts"], f"age={age}: missing {name}")
                    p = rep["parts"][name]
                    self.assertTrue(p["watertight"], f"age={age}: {name} not watertight: {p}")
                    self.assertGreater(p["volume"], 0.0, f"age={age}: {name} non-positive volume")
                    self.assertGreater(p["faces"], 0, f"age={age}: {name} empty mesh")

                # Feet must be grounded cleanly at z_min == 0 (0 floating, 0 sunk).
                self.assertAlmostEqual(rep["parts"]["leg_core"]["bbox_min"][2], 0.0, places=4,
                                       msg=f"age={age}: leg_core not grounded at z=0")
                self.assertAlmostEqual(rep["parts"]["leg_claws"]["bbox_min"][2], 0.0, places=4,
                                       msg=f"age={age}: leg_claws not grounded at z=0")
                heights[age] = rep["parts"]["body"]["bbox_max"][2]
                comb_vols[age] = rep["parts"]["head_comb_wattles"]["volume"]

                # Verify GLB validity & native phys_bind export in extras.bob_physics.
                errs, _ = check_glb(str(glb))
                self.assertEqual(errs, [], f"age={age}: check_glb errors: {errs}")
                doc = parse_glb_json(glb.read_bytes())
                nodes = node_by_name(doc)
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

    def test_case_206_compact_glb_and_grounded_pair(self):
        self.assertTrue(CASE_206.exists(), "missing bench/cases/206_chicken_anatomy_base.pipe")
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "206_compact.glb"
            r = self.run_bob("eval", "--scene", "--compact", "--json", "--out", str(glb), str(CASE_206))
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            for prefix in ("hen_", "chick_"):
                for name in PART_NAMES:
                    full = prefix + name
                    self.assertIn(full, rep["parts"], f"missing {full}")
                    self.assertTrue(rep["parts"][full]["watertight"], f"{full} not watertight")
                self.assertAlmostEqual(rep["parts"][prefix + "leg_core"]["bbox_min"][2], 0.0, places=4)
                self.assertAlmostEqual(rep["parts"][prefix + "leg_claws"]["bbox_min"][2], 0.0, places=4)

            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"206 --compact GLB errors: {errs}")
            doc = parse_glb_json(glb.read_bytes())
            nodes = node_by_name(doc)
            self.assertEqual(nodes["hen_body"]["extras"]["bob_physics"]["kind"], "soft")
            self.assertEqual(nodes["hen_wings"]["extras"]["bob_physics"]["kind"], "feather")
            self.assertEqual(nodes["hen_tail"]["extras"]["bob_physics"]["kind"], "feather")
            self.assertEqual(nodes["hen_leg_core"]["extras"]["bob_physics"]["kind"], "rigid")
            self.assertEqual(nodes["chick_body"]["extras"]["bob_physics"]["kind"], "soft")
            self.assertEqual(nodes["chick_leg_core"]["extras"]["bob_physics"]["kind"], "rigid")


if __name__ == "__main__":
    unittest.main()
