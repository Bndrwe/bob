"""Leaves and trees: what is open on purpose is told from a leak, and leaves are in renders and GLB as cards with alpha."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from test_fur import apart, picture, pictures

BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
KINDS = "leaf beech oak maple ivy willow box fern palm spruce monstera grass".split()
LOOK = 'render(size=(72,72), spp=16, denoise=false, ground=false, tonemap="none", exposure=0, threads=2)\ncamera((0,-3,0),(0,0,0),fov=30)\nworld(color=(1,1,1), strength=1)\n'


def bob(source, *flags, cwd=None):
    return subprocess.run([BOB, "eval", *flags, "-"], input=source, text=True, capture_output=True, timeout=120, cwd=cwd)


def parts(source, *flags):
    r = bob(source, "--json", *flags)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)["parts"]


def glb(source):
    with TemporaryDirectory() as d:
        r = bob(source, "--scene", "--out", "a.glb", cwd=d)
        assert r.returncode == 0, r.stdout + r.stderr
        data = (Path(d) / "a.glb").read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n]), data[28 + n:]


class Layers(unittest.TestCase):
    def test_layer_is_no_leak(self):
        r = bob("a = plane(1,1,t=0)\nb = sheet(rows=[[(0,0,0),(1,0,0)],[(0,1,0),(1,1,0)]],t=0)\nc = mesh([(0,0,0),(1,0,0),(0,1,0)],[(0,1,2)])")
        lines = r.stdout.splitlines()
        self.assertEqual(lines[:2], ["OK 3 parts F=3 WT=NO", "a +-.5 +-.5 0:0 layer area=1"])
        self.assertIn(" layer ", lines[2])
        self.assertIn("WT=NO", lines[3])
        self.assertIn("B=3", lines[3])

    def test_joined_with_a_leak_it_is_one(self):
        leak = "mesh([(0,0,0),(1,0,0),(0,1,0)],[(0,1,2)])"
        out = bob("a = join(plane(1,1,t=0), %s)\nb = join(%s, plane(1,1,t=0))\nc = join(plane(1,1,t=0), box(1,1,1) | move(3,0,0))" % (leak, leak)).stdout.splitlines()
        self.assertIn("WT=NO", out[1])
        self.assertIn("WT=NO", out[2])
        self.assertIn(" layer ", out[3])

    def test_json(self):
        p = parts("a = plane(1,1,t=0)\nb = box(1,1,1)")
        self.assertIs(p["a"]["watertight"], False)
        self.assertIs(p["a"]["layer"], True)
        self.assertNotIn("boundary_edges", p["a"])
        self.assertNotIn("layer", p["b"])
        self.assertEqual(parts("a = plane(1,1,t=0)", "--full")["a"]["boundary_edges"], 4)


class Leaves(unittest.TestCase):
    def test_every_kind_has_holes_and_colour(self):
        for kind in KINDS:
            with self.subTest(kind):
                p = picture('a = plane(1,1,t=0) | rotate(90,0,0) | mat(texture=leaf("%s"), color="#609030")\n' % kind + LOOK)
                green = sum(g > r + 5 and g > b + 5 for r, g, b in p)
                self.assertGreater(green, 200)
                self.assertGreater(sum(min(q) > 240 for q in p), 1400)

    def test_glb_is_a_masked_card(self):
        j, data = glb('a = sphere(1) | mat("clay") | leaves("oak", size=0.3, count=200)')
        m = next(m for m in j["materials"] if m["name"] == "oak_leaves")
        self.assertEqual((m["alphaMode"], m["alphaCutoff"], m["doubleSided"]), ("MASK", 0.25, True))
        self.assertEqual(len(j["images"]), 1)
        self.assertLess(j["bufferViews"][j["images"][0]["bufferView"]]["byteLength"], 120000)
        self.assertIn("leaves-a", [n["name"] for n in j["nodes"]])

    def test_only_a_glb_has_them(self):
        with TemporaryDirectory() as d:
            r = bob('a = box(1,1,1) | leaves("ivy")', "--out", "a.stl", "--out", "b.stl", cwd=d)
            self.assertIn("only a GLB has the leaves", r.stdout + r.stderr)
            self.assertEqual((Path(d) / "a.stl").stat().st_size, 84 + 12 * 50)

    def test_they_stay_with_the_part(self):
        a = parts('a = sphere(1) | leaves("oak", count=50)')["leaves-a"]
        b = parts('a = sphere(1) | leaves("oak", count=50) | scale(2) | move(5,0,0)')["leaves-a"]
        for x, y, off in zip(a["bbox_max"], b["bbox_max"], (5, 0, 0)):
            self.assertAlmostEqual(2 * x + off, y, 2)

    def test_none_below_the_part(self):
        p = parts('a = box(1,1,1,z0=0) | leaves("ivy", size=0.4)')
        self.assertGreaterEqual(p["leaves-a"]["bbox_min"][2], -0.03)

    def test_cover_and_faces(self):
        p = parts('a = box(3,0.2,3,z0=0) | leaves("ivy", size=0.1, cover=0.4)\nb = box(3,3,1,z0=0) | leaves("fern", size=0.1, faces="top")')
        self.assertLess(p["leaves-a"]["bbox_max"][2], 2.6)
        self.assertGreater(p["leaves-b"]["bbox_min"][2], 0.9)

    def test_copies_share_their_leaves(self):
        j, _ = glb('a = sphere(0.2) | leaves("oak", count=30)\nb = inst(a, at=[(1,0,0),(2,0,0),(3,0,0)])')
        nodes = [n for n in j["nodes"] if n["name"].startswith("leaves-a_")]
        self.assertEqual(len(nodes), 3)
        self.assertEqual(len({n["mesh"] for n in nodes}), 1)

    def test_light_comes_through(self):
        # A card between the sun and the camera is lit on the side that is seen.
        script = 'a = plane(4,4,t=0) | rotate(90,0,0) | mat(color=(0.2,0.6,0.1)%s)\nworld(strength=0)\nlight("sun", dir=(0,-1,0), power=3)\n' + LOOK.split("world")[0]
        for flags in ((), ("--fast",)):
            with self.subTest(flags):
                dark, lit = (pictures(script % s, *flags)[0] for s in ("", ", subsurface=0.5"))
                self.assertGreater(sum(p[1] for p in lit), sum(p[1] for p in dark) + 20 * len(lit))

    def test_colour(self):
        red = picture('a = plane(2,2,z0=0) | leaves("leaf", size=0.4, count=300, color="#c03010")\ncamera((0,0,4),(0,0,0))\n' + LOOK.replace("camera((0,-3,0),(0,0,0),fov=30)\n", ""))
        self.assertGreater(sum(r > 1.5 * g for r, g, b in red), 1000)

    def test_errors(self):
        for source, text in (
            ('a = sphere(1) | leaves("oka")', "one of leaf, beech, oak"),
            ('a = sphere(1) | leaves("oak", count=-2)', "leaves: scatter: count must be"),
            ('a = plane(1,1,t=0) | mat(texture=leaf("oka"))', "line 1 col 34: kind='oka'"),
            ('a = tree("oka")', "line 1 col 5: kind='oka'"),
            ('a = tree("oak", height=0)', "line 1 col 5: tree: "),
            ('a = tree("oak", foo=1)', "unknown keyword 'foo'"),
        ):
            with self.subTest(source):
                r = bob(source)
                self.assertEqual(r.returncode, 1)
                self.assertIn(text, r.stdout + r.stderr)


class Trees(unittest.TestCase):
    def test_trees_and_bushes(self):
        p = parts('a = tree("oak", 6)\nb = tree("spruce", 6, seed=1) | move(9,0,0)\nc = tree("box", 1.4, stems=9) | move(0,9,0)')
        for name, high in (("a", 6), ("b", 6), ("c", 1.4)):
            self.assertIs(p[name]["watertight"], True)
            self.assertIs(p["leaves-" + name]["layer"], True)
            self.assertLess(abs(p["leaves-" + name]["bbox_max"][2] / high - 1.1), 0.35)

    def test_leaves_go_with_a_part_that_others_are_made_from(self):
        source = 'a = box(1) | leaves("oak", count=20)\nb = a | move(3,0,0)'
        j, _ = glb(source)
        self.assertLessEqual({"a", "b", "leaves-a", "leaves-b"}, {n["name"] for n in j["nodes"]})
        # In a render neither a nor its leaves are there.
        alone = 'b = box(1) | leaves("oak", count=20) | move(3,0,0)'
        look = LOOK + "camera((0,-9,0),(0,0,0),fov=60)"
        self.assertLess(apart(picture(source + "\n" + look), picture(alone + "\n" + look)), 0.02)

    def test_a_layer_gives_back_no_more_light_than_it_gets(self):
        # White on both sides in light that is even all round: as bright as that, 0.5, not brighter.
        look = LOOK.replace("strength=1)", "strength=0.5)")
        white = 'a = plane(9,9,t=0) | rotate(90,0,0) | mat(color=(1,1,1), roughness=1, subsurface=%s)\n' + look
        for sss in (0, 0.5, 1):
            p = picture(white % sss)
            mean = sum(sum(x) for x in p) / len(p) / 3
            self.assertLess(abs(mean - 188), 8, sss)

    def test_no_such_list(self):
        r = bob('a = plane(1,1,t=0) | mat(texture="leaf:[1]")', "--fast", "--render", os.devnull)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("can't read the picture leaf:[1]", r.stdout + r.stderr)

    def test_seed(self):
        one, two, three = (bob('a = tree("maple", seed=%d)' % s).stdout for s in (1, 1, 2))
        self.assertEqual(one, two)
        self.assertNotEqual(one, three)

    def test_sway_is_a_clip(self):
        j, _ = glb('render(frames=12, fps=12)\na = tree("oak", 3, sway=5)')
        self.assertEqual(len(j["animations"]), 1)
        skinned = [n for n in j["nodes"] if "skin" in n]
        self.assertEqual(sorted(n["name"] for n in skinned), ["a", "leaves-a"])

    def test_leaves_flutter(self):
        base = 'a = sphere(0.5) | leaves("oak", count=60, size=0.4%s)\n' + LOOK.replace("render(", "render(frames=2, fps=4, ")
        still, blown = (pictures(base % w) for w in ("", ", sway=30"))
        self.assertLess(apart(*still), 0.01)
        self.assertGreater(apart(*blown), 0.5)


if __name__ == "__main__":
    unittest.main()
