#!/usr/bin/env python3
"""Automated validation suite for Bob .mat.pipe Industrial Compiler & Bekker-Wong Physics (MIT)."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SURFACE_POC_DIR = TESTS_DIR.parent
MAT_PIPE_DIR = SURFACE_POC_DIR / "mat_pipe"
CATALOG_DIR = MAT_PIPE_DIR / "catalog"
DEFORM_SLANG = MAT_PIPE_DIR / "deform_stamp.slang"
MAT_PIPE_PY = MAT_PIPE_DIR / "mat_pipe.py"

sys.path.insert(0, str(MAT_PIPE_DIR))
import mat_pipe  # noqa: E402


def _find_slangc() -> str:
    found = shutil.which("slangc")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "slangc"
    if local.is_file():
        return str(local)
    raise RuntimeError("slangc not found on PATH or ~/.local/bin/slangc")


def _png_is_non_black(png_path: Path) -> bool:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png_path}"
    pos, idat = 8, bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    sample = raw[1::97]
    return (sum(sample) / max(len(sample), 1)) > 12.0


def _load_contract(rel_path: str) -> dict:
    return mat_pipe.validate_recipe(
        mat_pipe.parse_mat_pipe((CATALOG_DIR / rel_path).read_text(encoding="utf-8"))
    )


class TestMatPipeCatalogAndBekkerWong(unittest.TestCase):
    def test_catalog_structure_and_file_sizes(self) -> None:
        expected = {"biomes": 17, "rooms": 12, "wearables": 8}
        total = 0
        for sub, count in expected.items():
            d = CATALOG_DIR / sub
            self.assertTrue(d.is_dir(), f"Missing catalog subdir: {d}")
            files = sorted(d.glob("*.mat.pipe"))
            self.assertEqual(len(files), count, f"{sub} expected {count} recipes, got {len(files)}")
            self.assertLessEqual(len(list(d.iterdir())), 25, f"{sub} exceeds MAX_FILES_PER_DIR=25")
            for f in files:
                self.assertLess(f.stat().st_size, 1024, f"{f.name} exceeds 1 KB")
            total += len(files)
        self.assertEqual(total, 37)

    def test_all_37_recipes_parse_validate_and_emit(self) -> None:
        files = sorted(CATALOG_DIR.rglob("*.mat.pipe"))
        self.assertEqual(len(files), 37)
        seen: set[str] = set()
        for f in files:
            rec = mat_pipe.parse_mat_pipe(f.read_text(encoding="utf-8"))
            self.assertNotIn(rec.name, seen)
            seen.add(rec.name)
            contract = mat_pipe.validate_recipe(rec)
            self.assertEqual(contract["schema"], "bob.material_dynamic_contract.v1")
            self.assertIn(contract["deform"]["regime"], ("rigid", "elastic", "granular", "cohesive"))
            self.assertGreater(contract["deform"]["yield_stress_kpa"], 0.0)
            self.assertGreater(contract["deform"]["stiffness_kpa"], 0.0)
            self.assertGreaterEqual(contract["deform"]["angle_of_repose_deg"], 20.0)
            wrapper = mat_pipe.emit_slang_wrapper(rec, contract)
            self.assertIn("evalMatPipeRecipe", wrapper)
            self.assertLessEqual(len(wrapper.splitlines()), 85)

    def test_r2_rigid_zero_sinkage_under_110kg(self) -> None:
        """(a) 110 kg warrior on granite/ceramic/brick MUST sink 0.0 mm exact."""
        for rel in (
            "biomes/paredao_basalto_escuro.mat.pipe",
            "rooms/bancada_granito_polido.mat.pipe",
            "rooms/sala_porcelanato_acetinado.mat.pipe",
            "rooms/loft_tijolinho_aparente.mat.pipe",
        ):
            c = _load_contract(rel)
            self.assertEqual(c["deform"]["regime"], "rigid", rel)
            sink_110, rim_110 = mat_pipe.compute_sinkage_mm(c, 110.0, 220.0, 1.35)
            sink_wheel, _ = mat_pipe.compute_sinkage_mm(c, 400.0, 65.0, 1.15)
            self.assertEqual(sink_110, 0.0, rel)
            self.assertEqual(rim_110, 0.0, rel)
            self.assertEqual(sink_wheel, 0.0, rel)

    def test_r2_heavy_sinks_more_than_light(self) -> None:
        """(b) 110 kg sinks strictly deeper than 30 kg on snow, sand, and mud."""
        for rel in (
            "biomes/neve_alpina_pegadas.mat.pipe",
            "biomes/duna_areia_pegadas.mat.pipe",
            "biomes/trilha_carroca_umida.mat.pipe",
        ):
            c = _load_contract(rel)
            s30, r30 = mat_pipe.compute_sinkage_mm(c, 30.0, 220.0, 1.35)
            s110, r110 = mat_pipe.compute_sinkage_mm(c, 110.0, 220.0, 1.35)
            self.assertGreater(s110, s30, f"{rel}: 110kg ({s110}mm) must exceed 30kg ({s30}mm)")
            self.assertGreater(r110, r30, f"{rel}: rim 110kg ({r110}mm) must exceed 30kg ({r30}mm)")

    def test_r2_wet_soil_sinks_more_than_dry_soil(self) -> None:
        """(c) Wet porous soil sinks strictly deeper than dry soil under identical load."""
        dry_src = (
            'material("soil_dry") |> base("dirt_gravel") |> weather(wetness=0.0, puddle=0.0, porosity=0.84) '
            '|> deform(regime="cohesive", yield_stress_kpa=38.0, stiffness_kpa=95.0, plasticity=0.85, max_indent_mm=60.0, rim_volume_ratio=0.35, recovery_rate=0.02, compact_darken=0.72)'
        )
        wet_src = dry_src.replace('material("soil_dry")', 'material("soil_wet")').replace("wetness=0.0", "wetness=0.75")
        c_dry = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(dry_src))
        c_wet = mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(wet_src))
        s_dry, _ = mat_pipe.compute_sinkage_mm(c_dry, 110.0, 220.0, 1.35)
        s_wet, _ = mat_pipe.compute_sinkage_mm(c_wet, 110.0, 220.0, 1.35)
        self.assertGreater(s_wet, s_dry * 1.5, f"wet ({s_wet}mm) should be >1.5x dry ({s_dry}mm)")

    def test_r2_elastic_moss_vs_plastic_mud_and_wetness_dust(self) -> None:
        """(d) Elastic moss recovery_rate > 0.5 vs plastic mud < 0.05; wetness suppresses dust."""
        moss = _load_contract("biomes/rocha_granito_musgo.mat.pipe")
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        sand = _load_contract("biomes/duna_areia_pegadas.mat.pipe")
        self.assertEqual(moss["deform"]["regime"], "elastic")
        self.assertGreater(moss["deform"]["recovery_rate"], 0.5)
        self.assertEqual(mud["deform"]["regime"], "cohesive")
        self.assertLess(mud["deform"]["recovery_rate"], 0.05)
        self.assertGreater(sand["particles"]["effective_loose"], mud["particles"]["effective_loose"])

    def test_r3_angle_of_repose_temporal_recovery_and_foliage_recipes(self) -> None:
        """R3: sand < snow < mud angle of repose; age_s recovery; Foliage recipes valid."""
        sand = _load_contract("biomes/duna_areia_pegadas.mat.pipe")
        snow = _load_contract("biomes/neve_alpina_pegadas.mat.pipe")
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        log = _load_contract("biomes/fallen_log_mossy.mat.pipe")
        boulder = _load_contract("biomes/forest_boulder_lichen.mat.pipe")

        self.assertLess(sand["deform"]["angle_of_repose_deg"], snow["deform"]["angle_of_repose_deg"])
        self.assertLess(snow["deform"]["angle_of_repose_deg"], mud["deform"]["angle_of_repose_deg"])
        self.assertEqual(log["base"]["archetype"], "tree_bark")
        self.assertEqual(log["overlay"]["archetype"], "moss_groundcover")
        self.assertEqual(boulder["base"]["archetype"], "granite")
        self.assertEqual(boulder["deform"]["regime"], "rigid")

        # Temporal recovery via age_s: elastic moss rebounds rapidly, cohesive mud persists
        log_t0, _ = mat_pipe.compute_sinkage_mm(log, 110.0, 220.0, 1.35, age_s=0.0)
        log_t10, _ = mat_pipe.compute_sinkage_mm(log, 110.0, 220.0, 1.35, age_s=10.0)
        mud_t0, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35, age_s=0.0)
        mud_t10, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35, age_s=10.0)
        self.assertLess(log_t10 / max(log_t0, 1e-6), 0.25)
        self.assertGreater(mud_t10 / max(mud_t0, 1e-6), 0.90)

    def test_r4_realistic_depths_and_sand_wind_exposure(self) -> None:
        """R4: Realistic world-scale depths + 3 environment-driven sand recipes."""
        mud = _load_contract("biomes/trilha_carroca_umida.mat.pipe")
        snow = _load_contract("biomes/neve_alpina_pegadas.mat.pipe")
        desert = _load_contract("biomes/duna_areia_deserto.mat.pipe")
        beach = _load_contract("biomes/areia_praia_umida.mat.pipe")
        pile = _load_contract("biomes/monte_areia_solta.mat.pipe")

        mud_boot, _ = mat_pipe.compute_sinkage_mm(mud, 110.0, 220.0, 1.35)
        mud_wheel, _ = mat_pipe.compute_sinkage_mm(mud, 400.0, 65.0, 1.15)
        snow_30, _ = mat_pipe.compute_sinkage_mm(snow, 30.0, 220.0, 1.35)
        snow_110, _ = mat_pipe.compute_sinkage_mm(snow, 110.0, 220.0, 1.35)
        sand_110, _ = mat_pipe.compute_sinkage_mm(desert, 110.0, 220.0, 1.35)

        self.assertTrue(12.0 <= mud_boot <= 18.0, f"mud boot={mud_boot}mm")
        self.assertTrue(18.0 <= mud_wheel <= 26.0, f"mud wheel={mud_wheel}mm")
        self.assertTrue(5.0 <= snow_30 <= 8.0, f"snow 30kg={snow_30}mm")
        self.assertTrue(22.0 <= snow_110 <= 32.0, f"snow 110kg={snow_110}mm")
        self.assertTrue(14.0 <= sand_110 <= 22.0, f"sand 110kg={sand_110}mm")

        self.assertAlmostEqual(desert["env"]["wind_exposure"], 0.95, places=2)
        self.assertAlmostEqual(beach["env"]["wind_exposure"], 0.10, places=2)
        self.assertAlmostEqual(pile["env"]["wind_exposure"], 0.0, places=2)
        self.assertIn("ds_apply_wind_exposure_sand", mat_pipe.emit_slang_wrapper(mat_pipe.parse_mat_pipe((CATALOG_DIR / "biomes/monte_areia_solta.mat.pipe").read_text(encoding="utf-8")), pile))

    def test_r5_photoreal_footprints_and_contact_stamp_abi(self) -> None:
        """R5: Directional fractured clods (no uniform donut), suction tear, 2048px micro-grain & 48B ContactStamp ABI."""
        src = DEFORM_SLANG.read_text(encoding="utf-8")
        # Preserve canonical 48B ContactStamp ABI and Foliage ds_eval_contact_buffer signature
        for token in (
            "struct ContactStamp {",
            "float3 world_pos;",
            "uint   sole_type;",
            "float  mass_kg;",
            "float  contact_area_cm2;",
            "float  impact_factor;",
            "float  heading;",
            "float  age_s;",
            "float  _pad0;",
            "float  _pad1;",
            "float  _pad2;",
            "void ds_eval_contact_buffer(inout MaterialEvalOut m, float3 world_pos, DeformParams p, StructuredBuffer<ContactStamp> stamps, uint stamp_count, float tile_m)",
        ):
            self.assertIn(token, src, f"Missing ABI token: {token}")
        # Verify photorealistic footprint physics helpers (no smooth uniform donut)
        for token in ("ds_rim_clods", "ds_micro_grain", "suction_tear", "heel_push", "toe_push", "perim_teeth"):
            self.assertIn(token, src, f"Missing photoreal footprint token: {token}")

    def test_cloth_wearables_and_invalid_rejection(self) -> None:
        checks = {
            "tunica_linho_leve": (0.25, 170.0, None),
            "capa_la_pesada": (0.45, 380.0, 0.75),
            "veludo_real_bordo": (0.30, 310.0, 0.92),
            "cota_couro_batido": (0.82, 880.0, None),
            "bota_couro_envelhecido": (0.88, 950.0, None),
            "manto_seda_fluida": (0.08, 65.0, None),
            "penugem_base_aveludada": (0.15, 90.0, 0.95),
            "tecido_saco_rustico": (0.55, 420.0, None),
        }
        for name, (bend, gsm, fuzz) in checks.items():
            c = _load_contract(f"wearables/{name}.mat.pipe")
            self.assertTrue(c["cloth"]["active"], name)
            self.assertAlmostEqual(c["cloth"]["bend_stiffness"], bend, places=4)
            self.assertAlmostEqual(c["cloth"]["density_gsm"], gsm, places=2)
            if fuzz is not None:
                self.assertAlmostEqual(c["cloth"]["fuzz_sheen"], fuzz, places=4)

        for bad in (
            'material("bad_arch") |> base("unknown_mat")',
            'material("bad_regime") |> base("granite") |> deform(regime="plasma", yield_stress_kpa=10.0, stiffness_kpa=20.0)',
            'material("bad_cloth") |> base("fabric_weave") |> cloth(bend_stiffness=0.5, density_gsm=0.0)',
        ):
            with self.assertRaises(ValueError):
                mat_pipe.validate_recipe(mat_pipe.parse_mat_pipe(bad))


class TestDeformStampAndRenderSpeed(unittest.TestCase):
    def test_deform_stamp_compiles_metal_spirv_hlsl(self) -> None:
        slangc = _find_slangc()
        tmp = Path("/tmp/bob-runs/test-mat-pipe-slang")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            for label, flags in (
                ("metal", ["-target", "metal", "-o", str(tmp / "ds.metal")]),
                ("spirv", ["-target", "spirv", "-o", str(tmp / "ds.spv")]),
                ("hlsl", ["-target", "hlsl", "-profile", "cs_6_0", "-o", str(tmp / "ds.hlsl")]),
            ):
                r = subprocess.run([slangc, str(DEFORM_SLANG), "-I", str(SURFACE_POC_DIR), "-entry", "evalDeformStampBatch", *flags], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"slangc {label} failed:\n{r.stderr}\n{r.stdout}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_render_speed_under_3s_and_non_black(self) -> None:
        tmp = Path("/tmp/bob-runs/test-mat-pipe-render")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            for rel in ("biomes/neve_alpina_pegadas.mat.pipe", "biomes/paredao_basalto_escuro.mat.pipe"):
                rec_path = CATALOG_DIR / rel
                res = mat_pipe.render_recipe(rec_path, tmp / rec_path.stem, skip_vps=True)
                self.assertLess(res["total_wall_time_s"], 3.0)
                closeup = Path(res["renders"]["closeup"])
                self.assertTrue(closeup.is_file() and _png_is_non_black(closeup))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
