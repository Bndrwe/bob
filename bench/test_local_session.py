"""Run the real wrapper with BOB=/path/to/bob python3 bench/test_local_session.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = [sys.executable, str(ROOT / "tools/bob_session.py")]
BOB = shutil.which(os.environ.get("BOB", "bob"))


def run_session(requests, *args):
    payload = b"".join((line if isinstance(line, bytes) else json.dumps(line).encode()) + b"\n"
                       for line in requests)
    result = subprocess.run([*WRAPPER, "--trusted", "--bob", BOB, *map(str, args)],
                            input=payload, capture_output=True, check=True, timeout=45)
    return [json.loads(line) for line in result.stdout.splitlines()]


@unittest.skipUnless(BOB, "set BOB to the installed Bob 1.0 CLI")
class LocalSessionTest(unittest.TestCase):
    def test_requires_explicit_trust(self):
        result = subprocess.run([*WRAPPER, "--bob", BOB], input=b"", capture_output=True,
                                timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"--trusted", result.stderr)
        self.assertEqual(result.stdout, b"")
        result = subprocess.run([*WRAPPER, "--trusted", "--no-fs", "--bob", BOB], input=b"",
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"--no-fs", result.stderr)
        self.assertEqual(result.stdout, b"")

    def test_document_replacement_and_failed_edits(self):
        replies = run_session([
            {"op": "inspect"},
            {"op": "eval", "revision": 0, "script": "w=3\nbody=box(w,2,1)"},
            {"op": "eval", "revision": 0, "script": "other=box(9)"},
            {"op": "eval", "revision": 1, "script": "other=box(w)"},
            b'{"op":"inspect","op":"eval"}',
            b'{"op":"eval","script":"\xff"}',
            {"op": "inspect", "revision": 1},
            {"op": "eval", "revision": 1, "script": "other=box(4,2,1)"},
            {"op": "eval", "revision": 2, "script": ""},
        ])
        self.assertEqual([r["revision"] for r in replies], [0, 1, 1, 1, 1, 1, 1, 2, 3])
        self.assertEqual([r["ok"] for r in replies], [True, True, False, False, False, False,
                                                     True, True, True])
        self.assertEqual(replies[0]["parts"], {})
        self.assertEqual(replies[1]["parts"], replies[6]["parts"])
        self.assertEqual(replies[6]["parts"]["body"]["volume"], 6)
        self.assertEqual(set(replies[7]["parts"]), {"other"})
        self.assertEqual(replies[7]["parts"]["other"]["volume"], 8)
        self.assertEqual(replies[8]["parts"], {})

    def test_real_exports_match_original_cli_and_preserve_files_on_failure(self):
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            blocked = temp / "blocked.obj"
            blocked.mkdir()
            for ext in ("glb", "obj", "stl"):
                with self.subTest(ext=ext):
                    official = temp / ("official." + ext)
                    target = temp / ("session." + ext)
                    target.write_bytes(b"previous export")
                    script = "w=3\nbody=box(w,2,1)\ncap=box(1) | move(0,0,2)"
                    run = subprocess.run([BOB, "eval", "--scene", "--full",
                                          "--out", str(official), "-"],
                                         input=script.encode(), capture_output=True, check=True,
                                         timeout=10)
                    answers = run_session([
                        {"op": "eval", "script": script},
                        {"op": "export", "out": str(target)},
                        {"op": "eval", "script": "bad=box(undefined)", "out": str(target)},
                        {"op": "eval", "script": "b=box(7)", "out": str(blocked)},
                        {"op": "export", "out": str(official)},
                        {"op": "inspect"},
                    ], "--out", target, "--out", blocked)
                    self.assertEqual([r["ok"] for r in answers], [True, True, False, False,
                                                                  False, True])
                    self.assertEqual([r["revision"] for r in answers], [1] * 6)
                    self.assertTrue(answers[-1]["export_current"])
                    self.assertEqual(answers[-1]["parts"], json.loads(run.stdout)["parts"])
                    self.assertEqual(target.read_bytes(), official.read_bytes())
                    self.assertEqual(list(blocked.iterdir()), [])

    def test_timeout_leaves_file_and_revision_unchanged(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp, "previous.glb")
            dest.write_bytes(b"previous export")
            slow = (ROOT / "examples/gear_train.pipe").read_text(encoding="utf-8")
            replies = run_session([
                {"op": "eval", "script": slow, "out": str(dest)},
                {"op": "inspect"},
            ], "--out", dest, "--timeout", "0.001")
            self.assertEqual(replies[0], {"ok": False, "revision": 0,
                                          "error": "Bob eval timed out"})
            self.assertEqual(replies[1]["parts"], {})
            self.assertFalse(replies[1]["export_current"])
            self.assertEqual(dest.read_bytes(), b"previous export")
            self.assertEqual(list(Path(temp).iterdir()), [dest])

    def test_oversize_line_does_not_consume_next_request(self):
        replies = run_session([b" " * (4 * 1024 * 1024 + 1), {"op": "inspect"}])
        self.assertEqual([r["ok"] for r in replies], [False, True])
        self.assertEqual([r["revision"] for r in replies], [0, 0])


if __name__ == "__main__":
    unittest.main()
