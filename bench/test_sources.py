"""Bob is written in Rattle: no part of the program is a script of its own, which it would have to read and run first.

Run with python3 bench/test_sources.py. Reads the sources; with BOB=bazel-bin/bob also what errors in ready-made things say.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
# The manual, and fixed text of file formats.
TEXTS = {"spec.txt", "files.txt"}
# Where a script is read: the user's, and a value of --set.
READS = {("lang.rt", "parsed"), ("cli.rt", "set_var")}
# How a file of each kind that Bob writes from a pattern of files.txt starts.
HEADS = {"3mf": "PK", "step": "ISO-10303-21;", "stp": "ISO-10303-21;", "ply": "ply\n", "off": "OFF\n", "amf": "<?xml version=\"1.0\"?>\n<amf ",
         "dae": "<?xml version=\"1.0\"?>\n<COLLADA ", "x3d": "<?xml version=\"1.0\"?>\n<X3D ", "wrl": "#VRML V2.0 utf8\n", "usda": "#usda 1.0\n",
         "usdz": "PK", "svg": "<svg "}


def calls(name):
    """The file and the function of each call of `name`."""
    for f in sorted(SRC.rglob("*.rt")):
        if f.name == "packed.rt":
            continue
        inside = ""
        for line in f.read_text(encoding="utf-8").splitlines():
            code = line.split("//")[0]
            m = re.search(r"\bfn (\w+)", code)
            if m:
                inside = m[1]
                code = code[m.end():]
            if re.search(r"(?<![\w!:])(?:self\.|it\.|lang::|crate::lang::)*%s\(" % name, code):
                yield f.name, inside


class Sources(unittest.TestCase):
    def test_all_is_rattle(self):
        others = {str(f.relative_to(SRC)) for f in SRC.rglob("*") if f.is_file() and f.suffix != ".rt"}
        self.assertEqual(others, TEXTS)

    def test_only_scripts_of_the_user_are_read(self):
        self.assertEqual(set(calls("parse")), READS)
        self.assertEqual([f for f, _ in calls("parsed")], ["cli.rt"])

    def test_packed_texts_are_known_by_name(self):
        """Never by a number, which would point to another text once one is added or taken out."""
        files, lang, text = ((SRC / n).read_text(encoding="utf-8") for n in ("files.rt", "lang.rt", "text.rt"))
        names = [line.split(": ", 1)[0] for line in (SRC / "files.txt").read_text(encoding="utf-8").splitlines()]
        for name in names:
            self.assertRegex(name, r"^[A-Z][A-Z0-9_]*$")
            self.assertNotRegex(files + lang + text, r"\bconst %s\b" % name)
        for call in re.findall(r"\b(?:unpacked|text_start)\(([^,)]*)", files + lang + text) + re.findall(r"self\.(?:add|spot|put)\(([^,)]*)", files):
            self.assertNotRegex(call, r"(?<![\w.])\d+(?![\d.])|\b(?:%s)\b *[-+.]" % "|".join(names))
        # One is reached from another: those of the kinds from PLY on, by their places in the list of kinds.
        kinds = re.search(r'const WRITES: &str = "([^"]*)"', (SRC / "cli.rt").read_text(encoding="utf-8"))[1].upper().split()
        self.assertEqual((kinds.index("PLY"), kinds.index("USDA")), (6, 12))
        self.assertEqual(names[names.index("PLY"):][:7], kinds[6:13])


@unittest.skipUnless(os.environ.get("BOB"), "needs BOB")
class Program(unittest.TestCase):
    def test_each_kind_of_file_has_its_pattern(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind, head in HEADS.items():
                with self.subTest(kind):
                    out = Path(folder, "a." + kind)
                    r = subprocess.run([os.environ["BOB"], "eval", "-q", "--out", out, "-"], input="a = box(1)", capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(out.read_bytes()[:len(head)], head.encode())

    def test_errors_are_at_the_line_of_the_script(self):
        for line, says in [
            ('a = box(1) | leaves("ivy", size="big")', "leaves: argument 'size' must be a number"),
            ('a = box(1) | leaves("ivy", lie=1)', "leaves: argument 'lie' must be (x, y, z)"),
            ('a = tree("oak", height="tall")', "tree: argument 'height' must be a number"),
            ("a = rope([(0, 0, 1)])", "rope: takes two or more points"),
            ('a = sphere(1) | sculpt([("draw", (0, 0, 1), 0.2), ("carve", (0, 0, 1), 0.2)])', "sculpt: stroke 2 is not"),
            ('a = cycle(skeleton([("hips", (0, 0, 1), (0, 0, 2), "")]), "walk")', "cycle: takes a skeleton"),
        ]:
            with self.subTest(line):
                r = subprocess.run([os.environ["BOB"], "eval", "-"], input="b = box(1)\n\n" + line, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertRegex(r.stdout + r.stderr, r"line 3 col \d+: " + re.escape(says))


if __name__ == "__main__":
    unittest.main()
