"""Tests for bob eval --lint (Anti-AI-Slop 3D linter) and stdlib/arch_aaa.pipe."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()
AAA_FIXTURE = ROOT / "bench/cases/185_lint_aaa.pipe"


def run_bob(args, script=None, cwd=ROOT):
    return subprocess.run(
        [str(BOB), *args],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(cwd),
        timeout=60,
    )


def eval_lint_json(script, domain="prop", extra=()):
    r = run_bob(["eval", "--json", "--lint", "--domain", domain, *extra, "-"], script=script)
    if r.returncode != 0:
        raise AssertionError(f"bob failed ({r.returncode}): {r.stderr or r.stdout}")
    return json.loads(r.stdout)


class LintTests(unittest.TestCase):
    def test_no_lint_zero_change(self):
        script = "p = box(0.5, 0.5, 0.5, z0=0) | bevel(all, 0.03) | unwrap()\n"
        rj = run_bob(["eval", "--json", "-"], script=script)
        self.assertEqual(rj.returncode, 0, rj.stderr)
        doc = json.loads(rj.stdout)
        self.assertTrue(doc["ok"])
        self.assertNotIn("lint", doc)

        rt = run_bob(["eval", "-"], script=script)
        self.assertEqual(rt.returncode, 0, rt.stderr)
        self.assertNotIn("LINT", rt.stdout)

    def test_invalid_domain_rejected(self):
        r = run_bob(["eval", "--lint", "--domain", "spaceship", "-"], script="a = box(1,1,1,z0=0)\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--domain", r.stderr)

    def test_check1_ground_contact(self):
        # Floating part (>2mm above z=0) triggers ground_contact.
        doc = eval_lint_json("floater = box(0.4, 0.4, 0.4, z0=0.2) | bevel(all, 0.02) | unwrap()\n")
        self.assertFalse(doc["lint"]["ok"])
        gc = [i for i in doc["lint"]["issues"] if i["code"] == "ground_contact"]
        self.assertEqual(len(gc), 1)
        self.assertEqual(gc[0]["part"], "floater")
        self.assertEqual(gc[0]["fix"], "on(base) or z0=0")

        # Transitive AABB support within 2mm clears ground_contact.
        doc_ok = eval_lint_json(
            "base = box(0.6, 0.6, 0.3, z0=0) | bevel(all, 0.02) | unwrap()\n"
            "mid = box(0.4, 0.4, 0.3, z0=0.301) | bevel(all, 0.02) | unwrap()\n"
            "top = box(0.2, 0.2, 0.2, z0=0.602) | bevel(all, 0.02) | unwrap()\n"
        )
        self.assertEqual([i for i in doc_ok["lint"]["issues"] if i["code"] == "ground_contact"], [])

        # units("mm"): 5mm gap triggers, 1.5mm gap passes.
        doc_mm_bad = eval_lint_json('units("mm")\na = box(200, 200, 200, z0=5) | bevel(all, 10) | unwrap()\n')
        self.assertTrue(any(i["code"] == "ground_contact" for i in doc_mm_bad["lint"]["issues"]))
        doc_mm_ok = eval_lint_json('units("mm")\na = box(200, 200, 200, z0=1.5) | bevel(all, 10) | unwrap()\n')
        self.assertFalse(any(i["code"] == "ground_contact" for i in doc_mm_ok["lint"]["issues"]))

    def test_check2_sharp_edge_slop(self):
        doc_bad = eval_lint_json("raw = box(0.6, 0.6, 0.6, z0=0) | unwrap()\n")
        se = [i for i in doc_bad["lint"]["issues"] if i["code"] == "sharp_edge_slop"]
        self.assertEqual(len(se), 1)
        self.assertEqual(se[0]["part"], "raw")
        self.assertEqual(se[0]["fix"], "bevel()/fillet()")

        doc_ok = eval_lint_json("clean = box(0.6, 0.6, 0.6, z0=0) | bevel(all, 0.03) | unwrap()\n")
        self.assertEqual(doc_ok["lint"]["issues"], [])
        self.assertTrue(doc_ok["lint"]["ok"])

    def test_check3_human_scale_and_cantilever(self):
        # Domain scale bounds: arch requires 1.5-120m & z>=1.8m.
        small = "p = box(0.5, 0.5, 0.5, z0=0) | bevel(all, 0.03) | unwrap()\n"
        self.assertTrue(eval_lint_json(small, domain="prop")["lint"]["ok"])
        self.assertTrue(eval_lint_json(small, domain="furniture")["lint"]["ok"])
        arch_small = eval_lint_json(small, domain="arch")
        self.assertTrue(any(i["code"] == "human_scale_check" for i in arch_small["lint"]["issues"]))

        # Furniture rejects z > 2.8m.
        tall = "p = box(0.6, 0.6, 3.2, z0=0) | bevel(all, 0.03) | unwrap()\n"
        furn_tall = eval_lint_json(tall, domain="furniture")
        self.assertTrue(any(i["code"] == "human_scale_check" for i in furn_tall["lint"]["issues"]))

        # Prop rejects > 4m and < 0.01m.
        huge = "p = box(5.0, 1.0, 1.0, z0=0) | bevel(all, 0.05) | unwrap()\n"
        self.assertTrue(any(i["code"] == "human_scale_check" for i in eval_lint_json(huge, domain="prop")["lint"]["issues"]))
        tiny = "p = box(0.005, 0.005, 0.005, z0=0) | bevel(all, 0.001) | unwrap()\n"
        self.assertTrue(any(i["code"] == "human_scale_check" for i in eval_lint_json(tiny, domain="prop")["lint"]["issues"]))

        # Unsupported XY cantilever >50% of span over supporter.
        cant = eval_lint_json(
            "pillar = box(0.2, 0.2, 0.6, z0=0) | bevel(all, 0.015) | unwrap()\n"
            "beam = box(1.2, 0.2, 0.12, z0=0.6, at=(0.5, 0, 0)) | bevel(all, 0.015) | unwrap()\n"
        )
        hs = [i for i in cant["lint"]["issues"] if i["code"] == "human_scale_check" and i["part"] == "beam"]
        self.assertEqual(len(hs), 1)
        self.assertIn("cantilever=", hs[0]["metric"])
        self.assertEqual(hs[0]["fix"], "check units()/add support")

    def test_check4_silhouette_depth(self):
        doc_bad = eval_lint_json("slop = box(0.8, 0.8, 0.8, z0=0) | unwrap()\n")
        sd = [i for i in doc_bad["lint"]["issues"] if i["code"] == "silhouette_depth"]
        self.assertEqual(len(sd), 1)
        self.assertEqual(sd[0]["part"], "slop")
        self.assertEqual(sd[0]["fix"], "add inset(), trim, recessed_window() or quoins()")

        # Small box <= 0.1m is exempt from silhouette_depth.
        doc_small = eval_lint_json("tiny = box(0.08, 0.08, 0.08, z0=0) | unwrap()\n")
        self.assertFalse(any(i["code"] == "silhouette_depth" for i in doc_small["lint"]["issues"]))

        # Inset adds silhouette depth (>12 faces).
        doc_inset = eval_lint_json("detailed = box(0.8, 0.8, 0.8, z0=0) | inset(front, 0.15, depth=-0.08) | unwrap()\n")
        self.assertFalse(any(i["code"] == "silhouette_depth" for i in doc_inset["lint"]["issues"]))

    def test_check5_game_budget(self):
        # Empty UVs warning.
        doc_uv = eval_lint_json("no_uv = box(0.5, 0.5, 0.5, z0=0) | bevel(all, 0.03)\n")
        self.assertTrue(any(i["code"] == "game_budget" and "UV" in i["metric"] for i in doc_uv["lint"]["issues"]))

        # Non-watertight open mesh triggers game_budget error (WT=NO, B>0).
        with TemporaryDirectory() as tmp:
            obj = Path(tmp) / "open.obj"
            obj.write_text("v 0 0 0\nv 0.5 0 0\nv 0 0.5 0\nf 1 2 3\n", encoding="utf-8")
            doc_open = eval_lint_json(f'sheet = load("{obj}") | unwrap()\n')
            self.assertTrue(any(i["code"] == "game_budget" and "WT=NO" in i["metric"] for i in doc_open["lint"]["issues"]))

        # fur(export=false) triggers game_budget warning; export=true clears it.
        doc_fur_bad = eval_lint_json("p = box(0.5, 0.5, 0.5, z0=0) | bevel(all, 0.03) | unwrap() | fur(export=0)\n")
        self.assertTrue(any(i["code"] == "game_budget" and "export=false" in i["metric"] for i in doc_fur_bad["lint"]["issues"]))
        doc_fur_ok = eval_lint_json("p = box(0.5, 0.5, 0.5, z0=0) | bevel(all, 0.03) | unwrap() | fur(export=true)\n")
        self.assertFalse(any(i["code"] == "game_budget" and "export=false" in i["metric"] for i in doc_fur_ok["lint"]["issues"]))

        # Triangle ceiling: icosphere(0.5, 5) has 20,480 tris -> fails prop (15k), passes furniture (25k).
        hi = "s = icosphere(0.5, 5, z0=0) | unwrap()\n"
        self.assertTrue(any(i["code"] == "game_budget" and "tris=" in i["metric"] for i in eval_lint_json(hi, domain="prop")["lint"]["issues"]))
        self.assertFalse(any(i["code"] == "game_budget" and "tris=" in i["metric"] for i in eval_lint_json(hi, domain="furniture")["lint"]["issues"]))

    def test_stdlib_pure_and_include_depth(self):
        # Including stdlib/arch_aaa.pipe alone emits 0 parts.
        r = run_bob(["eval", "--json", "-"], script='include("stdlib/arch_aaa.pipe")\n')
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(r.stdout)
        self.assertEqual(doc["parts"], {})

        # Depth > 4 is rejected cleanly.
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for k in range(5):
                (p / f"i{k}.pipe").write_text(f'include("i{k + 1}.pipe")\n', encoding="utf-8")
            (p / "i5.pipe").write_text("a = box(1, 1, 1, z0=0)\n", encoding="utf-8")
            r_deep = run_bob(["eval", "--json", str(p / "i0.pipe")])
            self.assertNotEqual(r_deep.returncode, 0)
            self.assertIn("include depth exceeds 4", r_deep.stdout + r_deep.stderr)

    def test_include_path_traversal_blocked(self):
        # Absolute paths, parent traversal, backslashes, drive letters and non-.pipe files must fail without reading.
        bad_paths = [
            "/etc/hosts",
            "../../etc/hosts",
            "foo.txt",
            "../stdlib/arch_aaa.pipe",
            "stdlib\\arch_aaa.pipe",
            "C:/Windows/win.pipe",
        ]
        for bad in bad_paths:
            with self.subTest(path=bad):
                r = run_bob(["eval", "--json", "-"], script=f'include("{bad}")\na = box(1,1,1,z0=0)\n')
                self.assertNotEqual(r.returncode, 0, f"should reject {bad}")
                combined = r.stdout + r.stderr
                self.assertIn("unsafe include path", combined)
                self.assertNotIn("localhost", combined)
                self.assertNotIn("127.0.0.1", combined)

    def test_aaa_fixture_clean_and_deterministic(self):
        r1 = run_bob(["eval", "--json", "--lint", "--domain", "arch", str(AAA_FIXTURE)])
        r2 = run_bob(["eval", "--json", "--lint", "--domain", "arch", str(AAA_FIXTURE)])
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        d1, d2 = json.loads(r1.stdout), json.loads(r2.stdout)
        self.assertEqual(d1["lint"], {"domain": "arch", "ok": True, "issues": []})
        self.assertEqual(d1["lint"], d2["lint"])

        rt1 = run_bob(["eval", "--lint", "--domain", "arch", str(AAA_FIXTURE)])
        rt2 = run_bob(["eval", "--lint", "--domain", "arch", str(AAA_FIXTURE)])
        self.assertEqual(rt1.returncode, 0, rt1.stderr)
        lint_lines1 = [l for l in rt1.stdout.splitlines() if l.startswith("LINT")]
        lint_lines2 = [l for l in rt2.stdout.splitlines() if l.startswith("LINT")]
        self.assertEqual(lint_lines1, ["LINT summary: 0 issue(s) (domain=arch)"])
        self.assertEqual(lint_lines1, lint_lines2)

    def test_sorting_determinism_json_and_text(self):
        script = (
            "z_box = box(0.6, 0.6, 0.6, z0=0.5)\n"
            "a_box = box(0.6, 0.6, 0.6, z0=0.5)\n"
        )
        d1 = eval_lint_json(script)
        d2 = eval_lint_json(script)
        self.assertEqual(d1["lint"], d2["lint"])
        keys = [(i["part"], i["code"]) for i in d1["lint"]["issues"]]
        self.assertEqual(keys, sorted(keys))

        rt = run_bob(["eval", "--lint", "-"], script=script)
        self.assertEqual(rt.returncode, 0, rt.stderr)
        lines = [l for l in rt.stdout.splitlines() if l.startswith("LINT [")]
        self.assertEqual(len(lines), len(d1["lint"]["issues"]))
        self.assertIn(f"LINT summary: {len(lines)} issue(s) (domain=prop)", rt.stdout)

    def test_overhead_under_5ms(self):
        # Interleaved wall-clock median on AAA fixture to verify --lint overhead < 5ms.
        base_args = ["eval", "--json", str(AAA_FIXTURE)]
        lint_args = ["eval", "--json", "--lint", "--domain", "arch", str(AAA_FIXTURE)]
        # Warmup.
        self.assertEqual(run_bob(base_args).returncode, 0)
        self.assertEqual(run_bob(lint_args).returncode, 0)
        t_base, t_lint = [], []
        for _ in range(7):
            t0 = time.perf_counter()
            self.assertEqual(run_bob(base_args).returncode, 0)
            t_base.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            self.assertEqual(run_bob(lint_args).returncode, 0)
            t_lint.append((time.perf_counter() - t0) * 1000.0)
        overhead_ms = median(t_lint) - median(t_base)
        self.assertLess(overhead_ms, 5.0, f"--lint overhead too high: {overhead_ms:.2f}ms (base={median(t_base):.2f}ms, lint={median(t_lint):.2f}ms)")


if __name__ == "__main__":
    unittest.main()
