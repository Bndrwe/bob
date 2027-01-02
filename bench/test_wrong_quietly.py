#!/usr/bin/env python3
"""What gave a wrong result and said nothing: the finds of issue 332 that a run showed to be right."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zlib

BOB = str(Path(os.environ.get("BOB", Path(__file__).parents[1] / "bazel-bin/bob")).resolve())


class Quiet(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def bob(self, script, *args, fails=False):
        run = subprocess.run([BOB, "eval", *args, "-"], input=script, capture_output=True, text=True, cwd=self.dir, timeout=60)
        self.assertEqual(run.returncode != 0, fails, run.stdout + run.stderr)
        return run.stdout + run.stderr

    def parts(self, script, *args):
        return json.loads(self.bob(script, "--json", *args))["parts"]

    def glb(self, script, *args):
        self.bob(script, "--scene", "--out", "a.glb", *args)
        data = (self.dir / "a.glb").read_bytes()
        n = struct.unpack_from("<I", data, 12)[0]
        return json.loads(data[20:20 + n]), data[28 + n:]

    def light(self, script):
        """The picture's light, row by row."""
        self.bob(script + "\nrender(size=(64,48),spp=4,denoise=false)", "--render", "a.y4m")
        data = (self.dir / "a.y4m").read_bytes().split(b"FRAME\n")[1]
        return data[:64 * 48]

    def test_a_keyword_that_is_a_parameter_is_no_other_one(self):
        top = lambda s: self.parts("def knob(w=1, r=0.1) = cyl(r, w)\na = " + s)["a"]["bbox_max"]
        self.assertEqual(top("knob(r=0.2)")[2], 0.5)
        self.assertEqual(top("knob(radius=0.2)")[0], 0.2)

    def test_two_parts_that_are_cut_in_turns(self):
        cut = "{0} = {1} | cut(box(1,1,2,at=({2},0,0)))\n"
        script = cut.format("body", "box(4,4,1)", -1) + cut.format("lid", "box(4,4,1,at=(9,0,0))", 8) + cut.format("lid", "lid", 10) + cut.format("body", "body", 1)
        self.assertEqual({k: p["volume"] for k, p in self.parts(script).items()}, {"body": 14, "lid": 14})

    def test_a_camera_without_a_place_frames_the_parts(self):
        mug = 'mug = cyl(0.04,0.1) | mat(emissive=(1,1,1),emission=9)\nworld(color=(0,0,0))\n'
        lit = [sum(x > 128 for x in self.light(mug + s)) for s in ("", "camera(aperture=0)", "camera(roll=90)", "camera(at=(0,-9,0),look=(0,0,0))")]
        self.assertGreater(min(lit[:3]), 300)
        self.assertLess(lit[3], 10)

    def test_follow_takes_all_of_the_part(self):
        chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        rows = b"".join(b"\0" + bytes(255 * ((x // 8 + y // 8) % 2) for x in range(64)) for y in range(64))
        (self.dir / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 64, 64, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        part = '_c = box(0.6) | unwrap() | mat("p",texture="a.png") | pivot((0.3,0,0))\ncamera((2.4,-3.5,2),(2.4,0.4,0),fov=20)\na = _c | '
        one, two = (self.light(part + s) for s in ("follow([(2,0,0),(3,1,0)], 0.5)", "rot(0,0,135) | move(2.5,0.5,0)"))
        self.assertLess(sum(abs(x - y) for x, y in zip(one, two)) / len(one), 0.5)
        node = [n for n in self.glb(part + "follow([(2,0,0),(3,1,0)], 0.5)")[0]["nodes"] if n.get("name") == "a"][0]
        for got, want in zip(node["translation"], (2.5 - 0.3 * 0.5 ** 0.5, 0, -0.5 - 0.3 * 0.5 ** 0.5)):
            self.assertAlmostEqual(got, want, 5)

    def test_a_loaded_file_leaves_the_unit_alone(self):
        self.bob("knob = box(1)", "--scene", "--out", "knob.glb")
        script = 'units("mm")\ncase = box(60,40,20)\nload("knob.glb", parts=true)'
        self.assertEqual({k: p["bbox_max"][0] for k, p in self.parts(script).items()}, {"case": 30, "knob": 500})
        self.assertIn('"scale":[0.001,', json.dumps(self.glb(script)[0], separators=(",", ":")))
        self.assertEqual(self.parts(script.replace('"mm"', '"m"'))["knob"]["bbox_max"][0], 0.5)

    def test_what_a_falling_part_is_made_of_is_not_shown(self):
        for script, tris in (("wheel = box(1)\nw = wheel | move(0,0,3) | drop()", 12), ("wheel = box(1,z0=2)\nwheel | drop()", 12), ("a = box(1,z0=2)\nb = box(1,z0=4)\ndrop([a,b])", 24),
                             ("_a = box(1)\npost = box(0.1,0.1,3)\nlid = _a | move(0.6,0,2) | hinge(post,(0.05,0,2),axis=(0,1,0))", 24)):
            with self.subTest(script):
                said = json.loads(self.bob(script + "\nrender(size=(16,16),spp=1,ground=false)", "--json", "--render", "a.png"))
                self.assertIn("tris=%d " % tris, said["render"])

    def test_the_last_function_of_a_name_counts(self):
        self.assertEqual(self.parts("def leg(h) = cyl(0.1,h)\nb = leg(1)\ndef leg(h) = box(0.1,0.1,h)\na = leg(1)")["a"]["faces"], 6)

    def test_looks(self):
        looks = {m["name"]: m for m in self.glb('a = box(1) | color((1,0,0,0.3)) | mat("x")\nb = box(1) | mat("clamp",color=(1,0,0))\nc = box(1) | mat("semitransparent",color=(1,0,0))\n'
                                                'd = box(1) | mat("headlamp",color=(1,0,0))')[0]["materials"]}
        self.assertAlmostEqual(looks["x"]["pbrMetallicRoughness"]["baseColorFactor"][3], 0.3)
        self.assertEqual([max(looks[k]["emissiveFactor"]) for k in ("clamp", "semitransparent", "headlamp")], [0, 0, 1])

    def test_a_closed_path_that_ends_where_it_starts(self):
        parts = self.parts("_p = [(1,0,0),(0,1,0),(-1,0,0),(0,-1,0)]\n"
                           "a = tube(_p, [0.1,0.2,0.3,0.2], closed=true)\nb = tube(_p+[(1,0,0)], [0.1,0.2,0.3,0.2,0.1], closed=true)")
        self.assertEqual(parts["a"], parts["b"])

    def test_dae_has_each_part_in_its_place(self):
        self.bob("a = box(1)\nb = box(1,at=(5,0,0)) | pivot((5,0,0))", "--scene", "--out", "a.dae")
        self.assertEqual(re.findall("<translate>([^<]*)<", (self.dir / "a.dae").read_text()), ["0 0 0", "5 0 0"])

    def test_a_fall_lasts_as_long_as_the_film(self):
        doc, data = self.glb("render(frames=60,fps=30)\na = box(0.2,at=(0,0,40)) | drop()", "--fps", "10")
        anim = doc["animations"][0]
        for c in anim["channels"]:
            if c["target"]["path"] == "translation":
                acc = doc["accessors"][anim["samplers"][c["sampler"]]["output"]]
                at = doc["bufferViews"][acc["bufferView"]].get("byteOffset", 0) + acc.get("byteOffset", 0)
                self.assertLess(struct.unpack_from("<3f", data, at + 12 * (acc["count"] - 1))[1], 1)

    def test_how_many_frames_there_are(self):
        self.bob("render(frames=24,fps=24)\na = box(1) | move(frame/(frames-1),0,0)", "--out", "a.glb")
        self.assertIn("line 2: division by zero", self.bob("render(frames=24)\na = box(1/0)", fails=True))

    def test_fog_by_its_density(self):
        self.bob("a = box(1)\nfog(density=0.02, height=2)")

    def test_the_newest_part_is_deleted(self):
        self.bob('a = box(1)\ntmp = sphere(1)\ndel("tmp")', "--out", "a.stl")
        self.assertEqual((self.dir / "a.stl").stat().st_size, 84 + 12 * 50)


if __name__ == "__main__":
    unittest.main()
