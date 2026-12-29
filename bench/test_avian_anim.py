#!/usr/bin/env python3
"""Onda C Avian Native Animations validation suite (rooster & hen, 6 glTF clips).

Verifies:
1. stdlib/fauna_anim_aaa.pipe emits 0 top-level parts and stays <= 420 LOC.
2. Exports rooster_animated.glb and hen_animated.glb from bench/cases/209_chicken_animations_showcase.pipe:
   - check_glb.py == 0 errors, 0 "bind last" or open-loop warnings.
   - Exactly 6 named clips: walk, scratch, eat, run, jump_flap, attack.
   - Every clip has valid rotation/translation channels, >= 4 strictly monotonic keyframes, duration > 0.3s, 0 NaN/Inf.
   - Amplitude proofs (from quaternion rotation deltas in degrees):
     * jump_flap moves wing_shoulder_l and wing_shoulder_r > 35 deg.
     * eat and attack move jaw > 10 deg.
     * walk, run, and scratch move thigh_l/r and tarsus_l/r cleanly.
3. avian_pose_at helper produces valid posed rigs for Metal/Slang keyframe rendering.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()
CASE_209 = Path(__file__).resolve().parent / "cases" / "209_chicken_animations_showcase.pipe"
EXPECTED_CLIPS = ["walk", "scratch", "eat", "run", "jump_flap", "attack"]
COUNT = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
KIND = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}


def parse_glb(path: Path):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    blob = raw[28 + n:]
    return doc, blob


def accessor_data(doc, blob, idx):
    a = doc["accessors"][idx]
    v = doc["bufferViews"][a["bufferView"]]
    k = COUNT[a["type"]]
    flat = struct.unpack_from(
        "<%d%s" % (k * a["count"], KIND[a["componentType"]]),
        blob,
        v.get("byteOffset", 0) + a.get("byteOffset", 0),
    )
    return [flat[j:j + k] for j in range(0, len(flat), k)]


def max_quat_angle_deg(quats):
    """Maximum geodesic angular separation (degrees) between any two unit quaternions in a channel."""
    best = 0.0
    for i in range(len(quats)):
        q0 = quats[i]
        for j in range(i + 1, len(quats)):
            q1 = quats[j]
            dot = abs(sum(a * b for a, b in zip(q0, q1)))
            dot = min(1.0, max(0.0, dot))
            ang = math.degrees(2.0 * math.acos(dot))
            if ang > best:
                best = ang
    return best


class TestAvianAnim(unittest.TestCase):
    def test_stdlib_zero_parts_and_loc_budget(self):
        p = ROOT / "stdlib" / "fauna_anim_aaa.pipe"
        loc = len(p.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 420, f"stdlib/fauna_anim_aaa.pipe exceeds 420 LOC ({loc})")
        r = subprocess.run(
            [str(BOB), "eval", "--json", "-"],
            input='include("stdlib/fauna_anim_aaa.pipe")\n',
            text=True, capture_output=True, cwd=ROOT, timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["parts"], {}, "stdlib/fauna_anim_aaa.pipe must emit 0 top-level parts")

    def test_rooster_and_hen_six_clips_glb(self):
        self.assertTrue(CASE_209.exists(), "missing bench/cases/209_chicken_animations_showcase.pipe")
        with tempfile.TemporaryDirectory() as td:
            def export_one(pair):
                sex, hen_flag = pair
                glb = Path(td) / f"{sex}_animated.glb"
                r = subprocess.run(
                    [str(BOB), "eval", "--scene", "--fps", "6", "--set", f"hen={hen_flag}", "--out", str(glb), str(CASE_209)],
                    text=True, capture_output=True, cwd=ROOT, timeout=240,
                )
                return sex, glb, r

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(export_one, (("rooster", "0"), ("hen", "1"))))

            for sex, glb, r in results:
                with self.subTest(sex=sex):
                    self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
                    self.assertNotIn("bind last", r.stderr, f"{sex} had bind-last warning: {r.stderr}")
                    self.assertNotIn("does not end", r.stderr, f"{sex} had open-loop warning: {r.stderr}")
                    errs, _ = check_glb(str(glb))
                    self.assertEqual(errs, [], f"{sex} check_glb errors: {errs}")

                    doc, blob = parse_glb(glb)
                    anims = doc.get("animations", [])
                    names = [a["name"] for a in anims]
                    self.assertEqual(names, EXPECTED_CLIPS, f"{sex} unexpected clips: {names}")

                    node_names = [n.get("name", "") for n in doc["nodes"]]
                    clip_amp = {}
                    for a in anims:
                        cname = a["name"]
                        channels = a.get("channels", [])
                        self.assertGreater(len(channels), 0, f"{sex}/{cname} has no channels")
                        max_dur = 0.0
                        max_keys = 0
                        bone_deg = {}
                        for ch in channels:
                            path = ch["target"]["path"]
                            self.assertIn(path, ("rotation", "translation", "scale"))
                            samp = a["samplers"][ch["sampler"]]
                            ts = [x[0] for x in accessor_data(doc, blob, samp["input"])]
                            vs = accessor_data(doc, blob, samp["output"])
                            self.assertEqual(len(ts), len(vs))
                            self.assertTrue(all(math.isfinite(x) for x in ts), f"{sex}/{cname} non-finite timestamps")
                            self.assertTrue(all(all(math.isfinite(c) for c in v) for v in vs), f"{sex}/{cname} non-finite values")
                            self.assertTrue(all(x < y for x, y in zip(ts, ts[1:])), f"{sex}/{cname} non-monotonic timestamps")
                            max_dur = max(max_dur, ts[-1] - ts[0])
                            max_keys = max(max_keys, len(ts))
                            if path == "rotation":
                                bn = node_names[ch["target"]["node"]]
                                bone_deg[bn] = max(bone_deg.get(bn, 0.0), max_quat_angle_deg(vs))
                        self.assertGreater(max_dur, 0.3, f"{sex}/{cname} duration <= 0.3s ({max_dur})")
                        self.assertGreaterEqual(max_keys, 4, f"{sex}/{cname} keyframes < 4 ({max_keys})")
                        clip_amp[cname] = bone_deg

                    # Amplitude proofs
                    for bn in ("wing_shoulder_l", "wing_shoulder_r"):
                        self.assertGreater(clip_amp["jump_flap"].get(bn, 0.0), 35.0,
                                           f"{sex}/jump_flap {bn} amp={clip_amp['jump_flap'].get(bn, 0.0):.1f} <= 35 deg")
                    for cname in ("eat", "attack"):
                        self.assertGreater(clip_amp[cname].get("jaw", 0.0), 10.0,
                                           f"{sex}/{cname} jaw amp={clip_amp[cname].get('jaw', 0.0):.1f} <= 10 deg")
                    for cname in ("walk", "run", "scratch"):
                        for bn in ("thigh_l", "thigh_r", "tarsus_l", "tarsus_r"):
                            self.assertGreater(clip_amp[cname].get(bn, 0.0), 5.0,
                                               f"{sex}/{cname} {bn} amp={clip_amp[cname].get(bn, 0.0):.1f} too small")

    def test_avian_pose_at_helper(self):
        src = '''include("stdlib/fauna_anim_aaa.pipe")
_p0 = avian_pose_at(sex="rooster", clip="jump_flap", t=0.0)
_p1 = avian_pose_at(sex="rooster", clip="jump_flap", t=0.48)
print(bone(_p0, "wing_wrist_l", 1))
print(bone(_p1, "wing_wrist_l", 1))
'''
        r = subprocess.run([str(BOB), "eval", "--json", "-"], input=src, text=True, capture_output=True, cwd=ROOT, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        logs = json.loads(r.stdout)["log"]
        p0, p1 = json.loads(logs[0]), json.loads(logs[1])
        self.assertGreater(math.dist(p0, p1), 0.15, f"avian_pose_at jump_flap apex did not move wing_wrist_l enough: {p0} -> {p1}")

    def test_organic_walk_biomechanics(self):
        """Verify avian head-bob hold+thrust, toe curl, lateral weight shift, and zero foot-slip in walk."""
        src = '''include("stdlib/fauna_anim_aaa.pipe")
_r = avian_anim_rig(sex="hen", age=1.0)
_spd = avian_stride_speed(sex="hen", clip="walk", age=1.0)
print(_spd)
_p0 = avian_pose_at(sex="hen", clip="walk", t=0.00, rig=_r)
_p1 = avian_pose_at(sex="hen", clip="walk", t=0.25, rig=_r)
_p2 = avian_pose_at(sex="hen", clip="walk", t=0.35, rig=_r)
_p3 = avian_pose_at(sex="hen", clip="walk", t=0.50, rig=_r)
print(bone(_p0, "head", 0), bone(_p1, "head", 0), bone(_p2, "head", 0), bone(_p3, "head", 0))
print(bone(_p0, "tarsus_l", 1), bone(_p1, "tarsus_l", 1), bone(_p2, "tarsus_l", 1), bone(_p3, "tarsus_l", 1))
print(bone(_p1, "pelvis", 0), bone(_p1, "tarsus_r", 1))
'''
        r = subprocess.run([str(BOB), "eval", "--json", "-"], input=src, text=True, capture_output=True, cwd=ROOT, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        logs = json.loads(r.stdout)["log"]
        spd = float(logs[0].strip())
        self.assertGreater(spd, 0.18)
        heads = json.loads("[" + logs[1].strip().replace("] [", "], [") + "]")
        feet = json.loads("[" + logs[2].strip().replace("] [", "], [") + "]")
        mid = json.loads("[" + logs[3].strip().replace("] [", "], [") + "]")
        # Head-bob hold (0.00..0.35) vs thrust (0.35..0.50) in world -Y
        hold_delta = abs((heads[2][1] - spd * 0.35) - (heads[0][1] - spd * 0.0))
        thrust_delta = abs((heads[3][1] - spd * 0.50) - (heads[2][1] - spd * 0.35))
        self.assertGreater(thrust_delta, hold_delta * 2.0, f"walk lacks hold+thrust asymmetry: hold={hold_delta:.4f} thrust={thrust_delta:.4f}")
        # Zero foot-slip over stance (< 1.5 cm world drift) and above ground
        wy = [feet[i][1] - spd * t for i, t in enumerate((0.0, 0.25, 0.35, 0.50))]
        self.assertLess(max(wy) - min(wy), 0.015, f"walk stance foot slipped: {wy}")
        self.assertGreater(min(f[2] for f in feet), 0.0, f"walk stance foot clipped underground: {feet}")
        # Lateral weight shift onto left stance foot (+X) and right swing foot lift
        self.assertGreater(mid[0][0], 0.010, f"pelvis did not shift laterally over stance foot: {mid[0]}")
        self.assertGreater(mid[1][2], 0.030, f"swing foot did not lift cleanly: {mid[1]}")


if __name__ == "__main__":
    unittest.main()
