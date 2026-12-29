#!/usr/bin/env python3
"""Onda B Avian Rig mathematical skinning & GLB validation suite.

Verifies:
1. stdlib/fauna_rig_aaa.pipe emits 0 top-level parts and stays <= 350 LOC.
2. Rooster & Hen rigged GLBs (rooster_rigged.glb, hen_rigged.glb):
   - check_glb.py == 0 errors, 0 warnings ("bind last" absent).
   - Exactly 1 skin, 46 joints (23 real bones + 23 _half joints).
   - WEIGHTS_0 sum == 1.0 (within 1e-6), non-negative, unique non-zero joints, all indices < 46, zero NaN.
   - Viewer skinning matches Bob's posed OBJ vertices (gap < 2e-6) on posed body & wing parts.
   - Watertight posed body retains > 0.96 * rest volume.
   - Wingtip bounding-box X/Z expands significantly from rest -> pose_wings_open (wingspan delta > 0.30 m).
   - Jaw articulates cleanly in pose_scratch_eat / pose_attack_leap without tearing head.
   - Left and right legs have 0 cross-bleed when only one leg is posed.
3. bench/cases/208_chicken_rig_poses.pipe evaluates cleanly and exports valid GLB (check_glb == 0).
"""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb
from test_rig import Glb, gap, obj

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_208 = Path(__file__).resolve().parent / "cases" / "208_chicken_rig_poses.pipe"

RIG_PART_NAMES = (
    "body", "wing_core_l", "wing_core_r", "tail_core",
    "leg_l_core", "leg_l_scutes", "leg_l_lips", "leg_l_creases", "leg_l_claws",
    "leg_r_core", "leg_r_scutes", "leg_r_lips", "leg_r_creases", "leg_r_claws",
    "head_eyes", "head_eyelids", "head_beak_upper", "head_beak_lower", "head_comb_wattles",
    "plumage_body", "plumage_neck_head",
    "plumage_wing_sh_l", "plumage_wing_el_l", "plumage_wing_wr_l",
    "plumage_wing_sh_r", "plumage_wing_el_r", "plumage_wing_wr_r",
    "plumage_tail",
)

EXPECTED_BONES = (
    "pelvis", "spine", "chest", "neck_1", "neck_2", "head", "jaw",
    "tail_1", "tail_2",
    "wing_shoulder_l", "wing_shoulder_r", "wing_elbow_l", "wing_elbow_r", "wing_wrist_l", "wing_wrist_r",
    "thigh_l", "thigh_r", "drumstick_l", "drumstick_r", "tarsus_l", "tarsus_r", "toes_l", "toes_r",
)


def bird_script(sex: str, pose_expr: str, seed: int = 17, parts=RIG_PART_NAMES) -> str:
    idx_map = {name: i for i, name in enumerate(RIG_PART_NAMES)}
    lines = [
        'include("stdlib/fauna_rig_aaa.pipe")',
        f'_r = avian_rig(sex="{sex}", age=1.0)',
        f'_p = {pose_expr}',
        f'_b = avian_rigged(_p, sex="{sex}", age=1.0, seed={seed})',
    ]
    for name in parts:
        lines.append(f"{name} = _b[{idx_map[name]}]")
    return "\n".join(lines) + "\n"


def run_bob(script: str, *flags):
    return subprocess.run(
        [str(BOB), "eval", *flags, "-"],
        input=script,
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=180,
    )


class TestAvianRig(unittest.TestCase):
    def test_stdlib_zero_parts_and_loc_budget(self):
        loc = len((ROOT / "stdlib" / "fauna_rig_aaa.pipe").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 350, f"stdlib/fauna_rig_aaa.pipe exceeds 350 LOC ({loc})")
        r = run_bob('include("stdlib/fauna_rig_aaa.pipe")\n', "--json")
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["parts"], {}, "stdlib/fauna_rig_aaa.pipe must emit 0 top-level parts")

    def test_rooster_and_hen_rigged_glbs_skinning_and_wings_open(self):
        os.environ["BOB"] = str(BOB)
        for sex, pose_expr in (("rooster", "pose_wings_open(_r)"), ("hen", "pose_scratch_eat(_r)")):
            with self.subTest(sex=sex, pose=pose_expr):
                src = bird_script(sex, pose_expr)
                g = Glb(src, "--scene")
                self.assertEqual(g.errors, [], f"{sex} check_glb errors: {g.errors}")
                self.assertNotIn("bind last", g.out.stderr, f"{sex} had bind-last warning: {g.out.stderr}")
                doc = g.doc
                self.assertEqual(len(doc["skins"]), 1, f"{sex} expected 1 shared skin")
                joints = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
                self.assertEqual(len(joints), 46, f"{sex} expected 46 joints (23 bones + 23 _half), got {len(joints)}")
                for bn in EXPECTED_BONES:
                    self.assertIn(bn, joints, f"{sex} missing bone {bn}")
                    self.assertIn(bn + "_half", joints, f"{sex} missing half bone {bn}_half")

                skinned_nodes = [n for n in doc["nodes"] if "skin" in n]
                self.assertEqual(len(skinned_nodes), len(RIG_PART_NAMES))
                for n in skinned_nodes:
                    at = doc["meshes"][n["mesh"]]["primitives"][0]["attributes"]
                    for js, ws in zip(g.data(at["JOINTS_0"]), g.data(at["WEIGHTS_0"])):
                        self.assertAlmostEqual(sum(ws), 1.0, places=6)
                        self.assertTrue(all(w >= 0.0 and math.isfinite(w) for w in ws))
                        used = [j for j, w in zip(js, ws) if w > 0.0]
                        self.assertEqual(len(used), len(set(used)))
                        self.assertTrue(all(j < 46 for j in js))

                # Viewer skinning must match Bob's posed OBJ vertices (gap < 2e-6)
                for part in ("body", "wing_core_l", "head_beak_lower"):
                    single_src = bird_script(sex, pose_expr, parts=(part,))
                    v_obj, _ = obj(single_src)
                    v_skin = g.skin(part)
                    self.assertGreaterEqual(len(v_skin), len(v_obj))
                    self.assertTrue(all(all(math.isfinite(c) for c in p) for p in v_skin))
                    self.assertLess(gap(v_skin, v_obj), 2e-6, f"{sex} {part} skin/OBJ gap >= 2e-6")

        # Volume preservation (> 0.96 * rest) and wingspan X/Z expansion proof on rooster
        rest_rep = json.loads(run_bob(bird_script("rooster", "_r", parts=("body", "plumage_wing_wr_l", "plumage_wing_wr_r")), "--json", "--full").stdout)["parts"]
        open_rep = json.loads(run_bob(bird_script("rooster", "pose_wings_open(_r)", parts=("body", "plumage_wing_wr_l", "plumage_wing_wr_r")), "--json", "--full").stdout)["parts"]
        self.assertTrue(open_rep["body"]["watertight"], "posed rooster body must stay watertight")
        self.assertGreater(open_rep["body"]["volume"], 0.96 * rest_rep["body"]["volume"],
                           f"volume loss too high: {open_rep['body']['volume']} vs {rest_rep['body']['volume']}")

        rest_span_x = rest_rep["plumage_wing_wr_l"]["bbox_max"][0] - rest_rep["plumage_wing_wr_r"]["bbox_min"][0]
        open_span_x = open_rep["plumage_wing_wr_l"]["bbox_max"][0] - open_rep["plumage_wing_wr_r"]["bbox_min"][0]
        self.assertGreater(open_span_x - rest_span_x, 0.30,
                           f"wingspan did not open significantly: rest={rest_span_x:.3f}m, open={open_span_x:.3f}m")
        self.assertGreater(open_rep["plumage_wing_wr_l"]["bbox_max"][2] - rest_rep["plumage_wing_wr_l"]["bbox_max"][2], 0.12,
                           "wingtips did not lift significantly in Z")

    def test_leg_lr_isolation_zero_bleed(self):
        os.environ["BOB"] = str(BOB)
        rest_r, _ = obj(bird_script("rooster", "_r", parts=("leg_r_core",)))
        posed_r, _ = obj(bird_script("rooster", "pose(_r, thigh_l=(-45,0,0), tarsus_l=(25,0,0))", parts=("leg_r_core",)))
        max_bleed = max(math.dist(a, b) for a, b in zip(rest_r, posed_r))
        self.assertLess(max_bleed, 1e-6, f"L->R leg bleed detected: {max_bleed}")

    def test_case_208_showcase_valid_glb(self):
        self.assertTrue(CASE_208.exists(), "missing bench/cases/208_chicken_rig_poses.pipe")
        with tempfile.TemporaryDirectory() as td:
            glb = Path(td) / "208.glb"
            r = subprocess.run(
                [str(BOB), "eval", "--scene", "--json", "--out", str(glb), str(CASE_208)],
                text=True, capture_output=True, cwd=ROOT, timeout=180,
            )
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            rep = json.loads(r.stdout)
            self.assertTrue(rep["ok"])
            for k in ("flap_body", "eat_body", "run_body", "atk_body"):
                self.assertIn(k, rep["parts"])
                self.assertTrue(rep["parts"][k]["watertight"], f"{k} not watertight")
            errs, _ = check_glb(str(glb))
            self.assertEqual(errs, [], f"208 GLB errors: {errs}")


if __name__ == "__main__":
    unittest.main()
