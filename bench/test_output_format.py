"""--format selects the mesh format written by --out regardless of its suffix."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")
BOX = "p = box(1)\n"


class OutputFormat(unittest.TestCase):
    def run_bob(self, *args, source=BOX):
        return subprocess.run([BOB, "eval", *args, "-"], input=source, text=True,
                              capture_output=True, timeout=10)

    def test_format_glb_overrides_tmp_suffix(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.glb.tmp"
            result = self.run_bob("--out", str(path), "--format", "glb")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(path.read_bytes()[:4], b"glTF")

    def test_format_stl_overrides_tmp_suffix(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.stl.tmp"
            result = self.run_bob("--out", str(path), "--format", "stl")
            self.assertEqual(result.returncode, 0, result.stderr)
            data = path.read_bytes()
            self.assertIn(b"bob binary stl", data[:80])
            length = struct.unpack_from("<I", data, 80)[0]
            self.assertEqual(length, 12)
            self.assertEqual(len(data), 84 + length * 50)

    def test_format_obj_overrides_tmp_suffix(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.obj.tmp"
            result = self.run_bob("--out", str(path), "--format", "obj")
            self.assertEqual(result.returncode, 0, result.stderr)
            text = path.read_text()
            self.assertTrue(text.startswith("# bob\n"))
            self.assertIn("\nv ", text)

    def test_default_suffix_selection_still_works(self):
        with TemporaryDirectory() as directory:
            for suffix, magic in ((".glb", b"glTF"), (".stl", b"bob binary stl")):
                with self.subTest(suffix=suffix):
                    path = Path(directory) / ("model" + suffix)
                    result = self.run_bob("--out", str(path))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(magic, path.read_bytes()[:80])

    def test_invalid_missing_and_batch_format_errors(self):
        result = self.run_bob("--out", "x.tmp", "--format", "xml")
        self.assertEqual(result.returncode, 1)
        self.assertIn("--format expects one of stl obj glb 3mf step ", result.stderr)

        missing = subprocess.run([BOB, "eval", "--format"], input=BOX, text=True,
                                 capture_output=True, timeout=10)
        self.assertEqual(missing.returncode, 1)
        self.assertIn("--format needs a value", missing.stderr)

        with TemporaryDirectory() as directory:
            batch = self.run_bob("--ext", "glb", "--format", "glb", "--out-dir", directory)
        self.assertEqual(batch.returncode, 1)
        self.assertIn("a batch takes --ext, not --format", batch.stderr)

    def test_errors_are_json_with_json(self):
        with TemporaryDirectory() as directory:
            for args in (("--out", "x.tmp", "--format", "xml"), ("--nonsense",), ("--out", f"{directory}/x.foo"),
                         ("--frames", "0"), ("--out", f"{directory}/none/x.glb"),
                         ("--ext", "glb", "--format", "glb")):
                for flag in ("--json", "--full"):
                    with self.subTest(args=args, flag=flag):
                        result = self.run_bob(flag, *args)
                        self.assertEqual((result.returncode, result.stderr), (1, ""))
                        reply = json.loads(result.stdout)
                        self.assertIs(reply["ok"], False)
                        self.assertTrue(reply["error"])

    def test_ext_with_a_dot(self):
        with TemporaryDirectory() as directory:
            result = self.run_bob("--ext", ".3mf", "--ext", "stl", "--out-dir", directory)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["-.3mf", "-.stl"])

    def test_like_parts_on_one_line(self):
        def line(source):
            result = self.run_bob(source=source)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.split("\n", 1)[1]

        copies = line("".join(f"x_{i} = box(1,2,3,at=({i * 100.1},0,0))\n" for i in range(4)))
        self.assertEqual("x_0..3 -.5:300.8 +-1 +-1.5 vol=6\n", copies)
        sizes = "x_1 = box(1,2,3)\nx_2 = box(3,2,1)\nx_3 = box(2,1,3)\n"
        self.assertEqual(line(sizes), "x_1..3 +-1.5 +-1 +-1.5 sizes vary\n")
        self.assertEqual(line(sizes.rsplit("x_3", 1)[0]), "x_1 +-.5 +-1 +-1.5 vol=6\nx_2 +-1.5 +-1 +-.5 vol=6\n")

    def test_after_40_lines_only_what_leaks(self):
        leak = "mesh([(0,0,0),(1,0,0),(0,1,0)],[(0,1,2)])\n"
        lines = self.run_bob(source="".join(f"p{i} = {leak if i == 41 else 'box(1)' + chr(10)}" for i in range(43))).stdout.splitlines()
        self.assertEqual(lines[0], "OK 43 parts F=253 WT=NO")
        self.assertEqual(len(lines), 43)
        self.assertTrue(lines[41].startswith("p41 ") and "WT=NO" in lines[41], lines[41])
        self.assertTrue(lines[42].startswith("2 more parts, none leaks"), lines[42])

    def test_all_errors_in_one_run(self):
        def said(source):
            result = self.run_bob(source=source)
            self.assertNotEqual(result.returncode, 0)
            return [re.search(r"line (\d+)", l)[1] for l in result.stderr.splitlines() if "line " in l]

        self.assertEqual(said("a = bx(1)\nb = cyl(1, h=2, q=3)\nc = a | cut(b)\nd = sphere(1\ne = tube(3)\n"), ["1", "2", "4", "5"])
        self.assertEqual(said("def f(x) = x+\nb = f(3)\nc = bx(2)\n"), ["2", "3"])
        self.assertEqual(said("_t = bx(1)\ninst(_t, name=\"tile\", at=[(0,0,0)])\ndrop(\"tile\")\ny = by(2)\n"), ["1", "4"])


if __name__ == "__main__":
    unittest.main()
