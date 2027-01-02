"""Whatever Bob computes is in a job that tools/strip/often.py runs, or it might get slow and nobody would see.

Usage: python3 tools/strip/test_jobs.py -v   reads the sources only
"""
from pathlib import Path
import re
import unittest

import often

ROOT = Path(__file__).resolve().parents[2]
# Files of which nothing runs often: the start, and texts.
QUIET = {"main", "packed"}
# What stands for something else in the texts of `bob spec`.
NAMES = {"f", "op", "shape", "part"}
HELP = "add a script to tools/strip/jobs that uses it for long enough, then run tools/strip/often.py"


def listed():
    """The functions of the program in often.txt that have something that runs often."""
    lines = (often.HERE / "often.txt").read_text().splitlines()
    return [x.split("::", 1)[1].split()[0] for x in lines if x.startswith("bob_with_symbols::") and "+" in x]


class Jobs(unittest.TestCase):
    def test_each_source_file_has_a_job(self):
        found = listed()
        files = {"::".join(f.relative_to(ROOT / "src").with_suffix("").parts): f for f in (ROOT / "src").rglob("*.rt")}
        for name, f in sorted(files.items()):
            if name in QUIET or not re.search(r"\b(for|while|loop)\b", f.read_text(encoding="utf-8")):
                continue
            with self.subTest(name):
                self.assertTrue(any(x.startswith(name + "::") for x in found), "%s: %s" % (f.relative_to(ROOT), HELP))

    def test_each_word_of_the_language_has_a_job(self):
        words = set(re.findall(r"\b([a-z][a-z_0-9]*)\(", (ROOT / "src/spec.txt").read_text(encoding="utf-8"))) - NAMES
        self.assertGreater(len(words), 100)
        used = set()
        for _, args in often.jobs():
            for x in args:
                f = often.JOBS / x
                if f.suffix == ".pipe":
                    used.update(re.findall(r"\b([a-z][a-z_0-9]*)\(", re.sub(r"#.*", "", f.read_text(encoding="utf-8"))))
        for word in sorted(words - used):
            with self.subTest(word):
                self.fail("%s(): %s" % (word, HELP))


if __name__ == "__main__":
    unittest.main()
