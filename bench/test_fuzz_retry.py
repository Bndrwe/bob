"""What bench/fuzz.py leaves out when Sculta rejects a line. Needs neither program."""
import unittest
from unittest.mock import patch

import fuzz


class Retries(unittest.TestCase):
    def runs(self, src, *errors):
        """The scripts that Sculta gets when it answers with these errors, and what was dropped."""
        seen, answers = [], [{"ok": False, "error": e} for e in errors] + [{"ok": True}]

        def engine(_, path):
            with open(path) as f:
                seen.append([l for l in f.read().splitlines() if l and not l.startswith("#")])
            return dict(answers[len(seen) - 1])
        with patch.object(fuzz, "HAVE_SCULTA", True), patch.object(fuzz, "run_engine", engine):
            s = fuzz.run_script(src, bob=False)[1]
        return seen, s.get("dropped")

    def test_the_pipes_of_a_part_go_with_it(self):
        src = "body = box(1)\nneck = box(2)\n\n  # join\n  | add(box(1))\n  | mat('walnut')\nhead = box(3)"
        for line in (2, 5, 6):
            with self.subTest(line=line):
                seen, dropped = self.runs(src, f"line {line}: unsupported")
                self.assertEqual(seen[1], ["body = box(1)", "head = box(3)"])
                self.assertEqual(dropped, {"neck": "invalid"})

    def test_a_helper_named_like_a_function_of_sculta(self):
        src = "def rrect(x) = box(x)\na = rrect(1) | mat('rrect')\nb = box(2)"
        seen, dropped = self.runs(src, "line 1: cannot redefine built-in 'rrect'")
        self.assertEqual(seen[1], ["def our_rrect(x) = box(x)", "a = our_rrect(1) | mat('rrect')", "b = box(2)"])
        self.assertIsNone(dropped)

    def test_why_a_part_was_dropped(self):
        seen, dropped = self.runs("a = bad()\nb = a\n | cut(box(1))\nc = b\nd = box(1)", "line 1: self-intersection",
                                  "line 2: unknown identifier 'a'", "line 4: empty result")
        self.assertEqual((seen[-1], dropped), (["d = box(1)"], {"a": "invalid", "b": "invalid", "c": "empty"}))


if __name__ == "__main__":
    unittest.main()
