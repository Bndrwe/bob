#!/usr/bin/env python3
"""End-to-end verification suite for Onda 5.3: stdlib/organic_aaa.pipe + craft_pipeline.py."""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import unittest
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target/bob-metal")).resolve()
CRAFT = ROOT / "tools/craft/craft_pipeline.py"
CASE_194 = ROOT / "bench/cases/194_organic_stdlib.pipe"
WORK = Path("/tmp/bob-runs/onda-5-3/test-craft")


def _make_png(path: Path, w: int, h: int, pixel_fn, rgba: bool = False) -> None:
    """Writes a minimal valid PNG using Python stdlib (zlib + struct)."""
    ctype = 6 if rgba else 0
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            v = pixel_fn(x, y, w, h)
            if rgba:
                rows.extend(bytes(v))
            else:
                rows.append(max(0, min(255, int(v))))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _glb_tri_count(path: Path) -> int:
    raw = path.read_bytes()
    assert raw[:4] == b"glTF", f"{path.name}: invalid GLB magic"
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    return sum(doc["accessors"][p["indices"]]["count"] // 3 for m in doc.get("meshes", []) for p in m.get("primitives", []))


def _run_bob(args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(BOB), *args], input=stdin, text=True, capture_output=True, cwd=str(ROOT), timeout=120)


def _run_craft(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CRAFT), "--bob", str(BOB), *args], text=True, capture_output=True, cwd=str(ROOT), timeout=180)


class CraftPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True, exist_ok=True)
        cls.hmap_png = WORK / "terrain_hmap.png"
        _make_png(cls.hmap_png, 32, 32, lambda x, y, w, h: 255 * math.exp(-(((x / (w - 1) - 0.5) ** 2 + (y / (h - 1) - 0.5) ** 2) / 0.12)), rgba=False)
        cls.art_png = WORK / "vase_front.png"
        _make_png(cls.art_png, 32, 32, lambda x, y, w, h: ((40, 40, 40, 255) if abs(x / (w - 1) - 0.5) <= (0.18 + 0.16 * math.sin(math.pi * y / (h - 1))) else (255, 255, 255, 0)), rgba=True)

    @classmethod
    def tearDownClass(cls) -> None:
        base = Path("/tmp/bob-runs/onda-5-3")
        if base.exists():
            shutil.rmtree(base)

    def _assert_craft_bundle(self, out_dir: Path, expected_domain: str) -> dict:
        rep_path = out_dir / "report.json"
        self.assertTrue(rep_path.is_file(), f"missing {rep_path}")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"], f"craft failed: {rep}")
        self.assertEqual(rep["domain"], expected_domain)
        self.assertTrue(rep["watertight_all"], f"non-watertight parts: {rep['parts']}")
        self.assertEqual(rep["lint"].get("issues"), [], f"lint issues remain: {rep['lint']}")
        self.assertLess(rep["recipe_bytes"], 5120, f"recipe too large: {rep['recipe_bytes']}B")
        self.assertIn("report.json", rep["outputs"])
        self.assertGreater(rep["outputs"]["report.json"]["bytes"], 0)

        for fname in ("model.glb", "model_lod1.glb", "model_lod2.glb", "model.usdz", "preview.png", "recipe.pipe"):
            fp = out_dir / fname
            self.assertTrue(fp.is_file(), f"missing output {fp}")
            self.assertGreater(fp.stat().st_size, 0, f"empty output {fp}")

        t0, t1, t2 = _glb_tri_count(out_dir / "model.glb"), _glb_tri_count(out_dir / "model_lod1.glb"), _glb_tri_count(out_dir / "model_lod2.glb")
        self.assertGreater(t0, 0)
        self.assertLessEqual(t1, t0)
        self.assertLessEqual(t2, t1)

        with zipfile.ZipFile(out_dir / "model.usdz") as zf:
            self.assertIsNone(zf.testzip())
            self.assertIn("model.usda", zf.namelist())
        self.assertEqual((out_dir / "preview.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        return rep

    def test_01_stdlib_zero_top_level_parts(self) -> None:
        r = _run_bob(["eval", "--json", "-"], stdin='include("stdlib/organic_aaa.pipe")\n')
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(r.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["parts"], {}, f"stdlib emitted top-level parts: {doc['parts']}")

    def test_02_case_194_organic_stdlib_lint_and_visibility(self) -> None:
        r = _run_bob(["eval", "--json", "--lint", "--domain", "prop", "--visibility", str(CASE_194)])
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(r.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["lint"], {"domain": "prop", "ok": True, "issues": []})
        for name in ("ground_patch", "boulder", "oak", "beast", "hero"):
            self.assertIn(name, doc["parts"])
            self.assertTrue(doc["parts"][name]["watertight"], f"{name} not WT")
            self.assertGreater(doc["visibility"]["parts"][name]["visible_pixels"], 0, f"{name} invisible")
        self.assertEqual(doc["parts"]["hero"].get("components", 1), 3, "draped_hero expected collider + 2 cloth layers")

    def test_03_e2e_medieval_hero_tree_and_rock(self) -> None:
        """'hero' in 3D means hero-asset: 'medieval organic hero tree and rock' must emit trunk + canopy + rock, NOT draped_hero."""
        out = WORK / "e2e_hero_tree_rock"
        r = _run_craft(["--prompt", "medieval organic hero tree and rock", "--domain", "prop", "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "prop")
        for expected in ("tree_trunk", "tree_canopy", "rock"):
            self.assertIn(expected, rep["parts"], rep["parts"])
        self.assertNotIn("hero", rep["parts"])
        self.assertNotIn("hero_cloak", rep["parts"])
        self.assertEqual(rep["parts"]["tree_trunk"].get("material"), "walnut")
        self.assertEqual(rep["parts"]["tree_canopy"].get("material"), "leaf")
        self.assertEqual(rep["parts"]["rock"].get("material"), "concrete")

    def test_04_e2e_arch_aaa_and_long_inline_brief(self) -> None:
        out = WORK / "e2e_arch"
        inline_brief = json.dumps({"prompt": "AAA stone and timber pavilion", "domain": "arch", "notes": "x" * 300})
        self.assertGreater(len(inline_brief), 255)
        r = _run_craft(["--brief", inline_brief, "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "arch")
        self.assertIn("plinth", rep["parts"])
        self.assertIn("walls", rep["parts"])

    def test_05_e2e_heightmap_terrain_png(self) -> None:
        out = WORK / "e2e_heightmap"
        r = _run_craft(["--prompt", "topographic highland terrain", "--heightmap", str(self.hmap_png), "--domain", "prop", "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "prop")
        self.assertIn("terrain_map", rep["parts"])
        self.assertAlmostEqual(rep["parts"]["terrain_map"]["bbox_min"][2], 0.0, delta=0.002)

    def test_06_e2e_draped_hero_nedo_separate_materials(self) -> None:
        out = WORK / "e2e_hero"
        r = _run_craft(["--prompt", "hero statue with NeDO draped cape", "--domain", "prop", "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "prop")
        for part in ("hero_pedestal", "hero_statue", "hero_cloak"):
            self.assertIn(part, rep["parts"])
        self.assertEqual(rep["parts"]["hero_cloak"].get("components", 1), 2)
        self.assertEqual(rep["parts"]["hero_statue"].get("material"), "brass")
        self.assertEqual(rep["parts"]["hero_cloak"].get("material"), "fabric")
        # Verify pedestal, bronze statue, and crimson shoulder cloak are ALL visible without --scene.
        vis = _run_bob(["eval", "--json", "--visibility", str(out / "recipe.pipe")])
        self.assertEqual(vis.returncode, 0, vis.stderr)
        vparts = json.loads(vis.stdout)["visibility"]["parts"]
        for part in ("hero_pedestal", "hero_statue", "hero_cloak"):
            self.assertGreater(vparts[part]["visible_pixels"], 0, f"{part} hidden without --scene")

    def test_07_e2e_art_silhouette_png(self) -> None:
        out = WORK / "e2e_art"
        r = _run_craft(["--prompt", "sculpted ceramic vessel", "--art", str(self.art_png), "--domain", "prop", "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "prop")
        self.assertIn("sculpture", rep["parts"])

    def test_08_closed_loop_auto_repair_slop(self) -> None:
        slop = WORK / "slop.pipe"
        slop.write_text(
            'raw_slop = box(5.2, 2.0, 2.0, z0=0.45) | mat("concrete", color="#888888")\n'
            'camera((6.0, -7.0, 4.0), (0, 0, 1.0), fov=38)\n'
            'render(size=(320, 240), spp=8)\n',
            encoding="utf-8",
        )
        pre = _run_bob(["eval", "--json", "--lint", "--domain", "prop", str(slop)])
        self.assertEqual(pre.returncode, 0, pre.stderr)
        pre_codes = {i["code"] for i in json.loads(pre.stdout)["lint"]["issues"]}
        self.assertTrue({"ground_contact", "sharp_edge_slop", "silhouette_depth", "game_budget", "human_scale_check"}.issubset(pre_codes), pre_codes)

        out = WORK / "e2e_repaired"
        r = _run_craft(["--recipe", str(slop), "--domain", "prop", "--out-dir", str(out)])
        self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
        rep = self._assert_craft_bundle(out, "prop")
        self.assertGreaterEqual(rep["repair_iterations"], 1)
        self.assertLessEqual(rep["repair_iterations"], 3)


if __name__ == "__main__":
    unittest.main()
