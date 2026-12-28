"""Tests for phys_bind() op and glTF node extras.bob_physics export."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb

BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()


def parse_glb(raw):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20:20 + jlen].decode("utf-8"))


def node_by_name(doc):
    return {n["name"]: n for n in doc.get("nodes", []) if "name" in n}


class PhysBindTests(unittest.TestCase):
    def run_bob(self, *args, script=None):
        return subprocess.run(
            [str(BOB), *args],
            input=script,
            text=True,
            capture_output=True,
            timeout=120,
        )

    def export_glb(self, script, extra_args=()):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.glb"
            res = self.run_bob("eval", "--scene", *extra_args, "--out", str(out), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr)
            errs, _ = check_glb(str(out))
            self.assertEqual(errs, [], f"check_glb errors: {errs}")
            doc = parse_glb(out.read_bytes())
            # Verify watertightness via eval --json
            res_j = self.run_bob("eval", "--json", "-", script=script)
            self.assertEqual(res_j.returncode, 0, res_j.stderr)
            info = json.loads(res_j.stdout)
            self.assertTrue(info["ok"])
            for pname, pinfo in info["parts"].items():
                self.assertTrue(pinfo["watertight"], f"part {pname} not watertight: {pinfo}")
            return doc

    def assert_phys(self, node, kind, stiffness, damping, mass, bone):
        self.assertIn("extras", node, f"node {node.get('name')} missing extras")
        self.assertIn("bob_physics", node["extras"])
        pb = node["extras"]["bob_physics"]
        self.assertEqual(pb["kind"], kind)
        self.assertAlmostEqual(pb["stiffness"], stiffness, places=5)
        self.assertAlmostEqual(pb["damping"], damping, places=5)
        self.assertAlmostEqual(pb["mass"], mass, places=5)
        self.assertEqual(pb["bone"], bone)

    def test_all_kinds_defaults_and_custom(self):
        script = """
plain = box(0.2, 0.2, 0.2, at=(-1, 0, 0))
def_soft = box(0.2, 0.2, 0.2, at=(0, 0, 0)) | phys_bind()
p_soft = box(0.2, 0.2, 0.2, at=(1, 0, 0)) | phys_bind("soft", stiffness=0.65, damping=0.25, mass=2.5, bone="belly")
p_cloth = box(0.2, 0.2, 0.2, at=(2, 0, 0)) | phys_bind(kind="cloth", stiffness=0.35, damping=0.4, mass=0.4, bone="cape")
p_rigid = box(0.2, 0.2, 0.2, at=(3, 0, 0)) | phys_bind("rigid", 1.0, 0.0, 12.0, "shield")
p_feather = box(0.2, 0.2, 0.2, at=(4, 0, 0)) | phys_bind("feather", stiffness=0.5, damping=0.2, mass=0.05, bone="tail_01")
p_override = box(0.2, 0.2, 0.2, at=(5, 0, 0)) | phys_bind("soft", stiffness=0.2) | phys_bind("cloth", stiffness=0.9, damping=0.1, mass=0.75, bone="hem")
"""
        doc = self.export_glb(script)
        by_name = node_by_name(doc)
        self.assertNotIn("extras", by_name["plain"])
        self.assert_phys(by_name["def_soft"], "soft", 0.8, 0.15, 1.0, "")
        self.assert_phys(by_name["p_soft"], "soft", 0.65, 0.25, 2.5, "belly")
        self.assert_phys(by_name["p_cloth"], "cloth", 0.35, 0.4, 0.4, "cape")
        self.assert_phys(by_name["p_rigid"], "rigid", 1.0, 0.0, 12.0, "shield")
        self.assert_phys(by_name["p_feather"], "feather", 0.5, 0.2, 0.05, "tail_01")
        self.assert_phys(by_name["p_override"], "cloth", 0.9, 0.1, 0.75, "hem")

    def test_bone_json_escaping(self):
        # Bob-Pipe string literals are raw between matching quotes; single quotes allow literal ", \, tab, CR and newline.
        bone_val = 'wing\\l"tip\t01\r\nline2'
        script = f"special = sphere(0.15) | phys_bind('feather', stiffness=0.45, damping=0.3, mass=0.12, bone='{bone_val}')\n"
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "escape.pipe"
            out = Path(d) / "escape.glb"
            src.write_bytes(script.encode("utf-8"))
            res = self.run_bob("eval", "--scene", "--out", str(out), str(src))
            self.assertEqual(res.returncode, 0, res.stderr)
            errs, _ = check_glb(str(out))
            self.assertEqual(errs, [], f"check_glb errors: {errs}")
            doc = parse_glb(out.read_bytes())
        by_name = node_by_name(doc)
        self.assert_phys(by_name["special"], "feather", 0.45, 0.3, 0.12, bone_val)

    def test_propagation_mat_smooth_decimate(self):
        script = """
comb = sphere(0.3, segs=24, rings=12) | phys_bind("soft", stiffness=0.7, damping=0.22, mass=1.5, bone="wattle") | mat("rubber", color=(0.8, 0.1, 0.1)) | smooth(60) | decimate(0.6)
"""
        doc = self.export_glb(script)
        by_name = node_by_name(doc)
        self.assert_phys(by_name["comb"], "soft", 0.7, 0.22, 1.5, "wattle")

    def test_propagation_bind_and_take_rest(self):
        script = """
render(frames=4, fps=12)
rig = skeleton("biped", 1.6)
p = pose(rig, hips=(0, 5*sin(2*pi*t), 0), arm_l=(0, -30, 0))
_t = tube([(0,0,0.85),(0,0,1.1),(0,0,1.4)], [0.12, 0.13, 0.11]) | remesh(0.04)
body_pre = _t | phys_bind("soft", stiffness=0.6, damping=0.18, mass=2.2, bone="spine") | bind(p) | smooth(45) | mat("skin")
body_post = _t | bind(p) | phys_bind("cloth", stiffness=0.4, damping=0.3, mass=0.5, bone="chest") | mat("fabric")
"""
        doc = self.export_glb(script)
        by_name = node_by_name(doc)
        self.assertIn("skin", by_name["body_pre"])
        self.assertIn("skin", by_name["body_post"])
        self.assert_phys(by_name["body_pre"], "soft", 0.6, 0.18, 2.2, "spine")
        self.assert_phys(by_name["body_post"], "cloth", 0.4, 0.3, 0.5, "chest")

    def test_propagation_inst(self):
        script = """
_plume = cyl(0.05, 0.3, segs=12) | phys_bind("feather", stiffness=0.55, damping=0.25, mass=0.04, bone="tail") | mat("fabric")
inst(_plume, at=[(0,0,0), (0.5,0,0), (1.0,0,0)], rot=[(0,0,0), (0,0,45), (0,0,90)], name="plume")
"""
        doc = self.export_glb(script)
        by_name = node_by_name(doc)
        meshes = [by_name[f"plume_{i}"]["mesh"] for i in range(3)]
        self.assertEqual(meshes, [0, 0, 0])
        for i in range(3):
            self.assert_phys(by_name[f"plume_{i}"], "feather", 0.55, 0.25, 0.04, "tail")

    def test_propagation_lods(self):
        script = """
bird_part = sphere(0.4, segs=24, rings=14) | phys_bind("soft", stiffness=0.72, damping=0.19, mass=1.3, bone="breast") | mat("fabric") | smooth(45)
"""
        with tempfile.TemporaryDirectory() as d:
            lod0 = Path(d) / "bird.glb"
            lod1 = Path(d) / "bird_lod1.glb"
            lod2 = Path(d) / "bird_lod2.glb"
            res = self.run_bob("eval", "--scene", "--lods", "--out", str(lod0), "-", script=script)
            self.assertEqual(res.returncode, 0, res.stderr)
            for p in (lod0, lod1, lod2):
                self.assertTrue(p.exists(), f"missing {p.name}")
                errs, _ = check_glb(str(p))
                self.assertEqual(errs, [], f"{p.name}: {errs}")
                doc = parse_glb(p.read_bytes())
                by_name = node_by_name(doc)
                self.assert_phys(by_name["bird_part"], "soft", 0.72, 0.19, 1.3, "breast")
                ins = self.run_bob("inspect", "--json", str(p))
                self.assertEqual(ins.returncode, 0, ins.stderr)
                j = json.loads(ins.stdout)
                self.assertTrue(j["ok"])
                for pname, pinfo in j["parts"].items():
                    self.assertTrue(pinfo["watertight"], f"{p.name}/{pname} not watertight")

    def test_invalid_args_rejected(self):
        cases = [
            'a = box(1,1,1) | phys_bind("water")',
            'a = box(1,1,1) | phys_bind("")',
            'a = box(1,1,1) | phys_bind(123)',
            'a = box(1,1,1) | phys_bind("soft", stiffness=-0.1)',
            'a = box(1,1,1) | phys_bind("soft", stiffness=1.01)',
            'a = box(1,1,1) | phys_bind("soft", stiffness="bad")',
            'a = box(1,1,1) | phys_bind("soft", damping=-0.01)',
            'a = box(1,1,1) | phys_bind("soft", damping=1.5)',
            'a = box(1,1,1) | phys_bind("soft", mass=0)',
            'a = box(1,1,1) | phys_bind("soft", mass=-2.0)',
            'a = box(1,1,1) | phys_bind("soft", bone=42)',
        ]
        for src in cases:
            with self.subTest(src=src):
                res = self.run_bob("eval", "--json", "-", script=src)
                self.assertNotEqual(res.returncode, 0, f"expected failure for: {src}")
                self.assertIn("phys_bind", (res.stdout + res.stderr))

    def test_spec_documents_phys_bind(self):
        res = self.run_bob("spec", "phys_bind")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("phys_bind(", res.stdout)
        self.assertIn("extras.bob_physics", res.stdout)


if __name__ == "__main__":
    unittest.main()
