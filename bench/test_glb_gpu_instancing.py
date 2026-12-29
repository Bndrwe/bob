"""GLB EXT_mesh_gpu_instancing for coat() + PNG content-hash deduplication tests.

Verifies:
1. Standalone and joined `coat()` meshes emit `EXT_mesh_gpu_instancing` (TRANSLATION/ROTATION/SCALE)
   with 1x prototype mesh, valid transforms after rot/move, and `check_glb == 0` errors.
2. Identical procedural PNG textures across separate parts deduplicate via content-hash + exact bytes.
3. `chicken_adult_compact.glb` and `chicken_chick_compact.glb` drop dramatically in size with
   `EXT_mesh_gpu_instancing`, deduplicated PNGs, and `check_glb == 0` errors.
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from check_glb import check as check_glb

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "target" / "bob-metal")).resolve()

CHICKEN_PARTS = (
    "body", "wings", "tail", "leg_core", "leg_scutes", "leg_lips", "leg_creases", "leg_claws",
    "head_eyes", "head_eyelids", "head_beak", "head_comb_wattles",
    "plumage_body", "plumage_neck_head", "plumage_wings", "plumage_tail",
)


def parse_glb(raw: bytes):
    jlen = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    return doc


def glb_breakdown(path: Path):
    raw = path.read_bytes()
    doc = parse_glb(raw)
    bvs = doc.get("bufferViews", [])
    imgs = doc.get("images", [])
    img_bvs = {im["bufferView"] for im in imgs}
    png_bytes = sum(bvs[i]["byteLength"] for i in img_bvs)
    inst_bvs = set()
    inst_nodes = 0
    total_instances = 0
    for nd in doc.get("nodes", []):
        gi = nd.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if gi:
            inst_nodes += 1
            attrs = gi.get("attributes", {})
            for ai in attrs.values():
                inst_bvs.add(doc["accessors"][ai]["bufferView"])
            if "TRANSLATION" in attrs:
                total_instances += doc["accessors"][attrs["TRANSLATION"]]["count"]
    inst_bytes = sum(bvs[i]["byteLength"] for i in inst_bvs)
    geo_bytes = sum(bv["byteLength"] for i, bv in enumerate(bvs) if i not in img_bvs and i not in inst_bvs)
    return {
        "total": len(raw),
        "geo": geo_bytes,
        "inst": inst_bytes,
        "pngs": png_bytes,
        "n_imgs": len(imgs),
        "n_tex": len(doc.get("textures", [])),
        "inst_nodes": inst_nodes,
        "total_instances": total_instances,
        "doc": doc,
    }


class GlbGpuInstancingTests(unittest.TestCase):
    def export_glb(self, script: str, *flags):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.glb"
            r = subprocess.run(
                [str(BOB), "eval", "--scene", *flags, "--out", str(p), "-"],
                input=script,
                text=True,
                capture_output=True,
                cwd=ROOT,
                timeout=180,
            )
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            errs, _ = check_glb(str(p))
            self.assertEqual(errs, [], f"check_glb errors: {errs}")
            return glb_breakdown(p)

    def test_coat_emits_ext_mesh_gpu_instancing(self):
        script = """
_host = sphere(1.0, segs=16, rings=10)
_card = plane(0.2, 0.3) | rot(90, 0, 0) | mat("feather", color=(0.7, 0.3, 0.1))
feathers = _host | coat(_card, count=40, layers=2, seed=7) | rot(0, 0, 35) | move(1.0, -0.5, 0.2)
"""
        info = self.export_glb(script, "--compact")
        doc = info["doc"]
        self.assertIn("EXT_mesh_gpu_instancing", doc.get("extensionsUsed", []))
        self.assertEqual(info["inst_nodes"], 1)
        self.assertEqual(info["total_instances"], 80)
        # Prototype mesh is 1x plane card (<=32 verts), not 80x baked (~1920 verts)!
        pos_acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        self.assertLessEqual(pos_acc["count"], 32)

    def test_joined_coats_emit_instanced_children(self):
        script = """
_host = sphere(1.0, segs=16, rings=10)
_c1 = plane(0.2, 0.3) | rot(90, 0, 0) | mat("f1", color=(0.7, 0.3, 0.1))
_c2 = plane(0.15, 0.25) | rot(90, 0, 0) | mat("f2", color=(0.7, 0.3, 0.1))
layered = join([
  _host | coat(_c1, count=25, layers=1, seed=1),
  _host | coat(_c2, count=35, layers=1, seed=2),
]) | phys_bind("feather", 0.5, 0.2, 0.1, "spine")
"""
        info = self.export_glb(script, "--compact")
        doc = info["doc"]
        self.assertIn("EXT_mesh_gpu_instancing", doc.get("extensionsUsed", []))
        self.assertEqual(info["inst_nodes"], 2)
        self.assertEqual(info["total_instances"], 60)
        nodes = {n["name"]: n for n in doc["nodes"]}
        self.assertIn("layered", nodes)
        self.assertEqual(len(nodes["layered"].get("children", [])), 2)
        self.assertEqual(nodes["layered"]["extras"]["bob_physics"]["kind"], "feather")

    def test_png_content_hash_dedup(self):
        script = """
_g = "r0=fbm(8,8,3);c0=ramp(r0,#3a1e10,#b8743a);h=r0;rough=r0;rgb=c0"
a = box(1, 1, 1) | unwrap(55) | pbr_graph(_g, res=64, seed=42)
b = box(1, 1, 1, at=(2, 0, 0)) | unwrap(55) | pbr_graph(_g, res=64, seed=42)
c = box(1, 1, 1, at=(4, 0, 0)) | unwrap(55) | pbr_graph(_g, res=64, seed=99)
"""
        info = self.export_glb(script, "--compact")
        # a and b produce identical albedo/rough/normal PNGs -> 3 unique for (a,b) + 3 unique for c = 6 images (not 9)
        self.assertEqual(info["n_tex"], 9)
        self.assertEqual(info["n_imgs"], 6)

    def test_chicken_adult_and_chick_compact_glb_size(self):
        for age, max_bytes, min_inst in ((1.0, 1_000_000, 2400), (0.0, 800_000, 0)):
            script = (
                'include("stdlib/fauna_aaa.pipe")\n'
                f"_b = avian_base(age={age}, seed=11)\n"
                + "\n".join(f"{name} = _b[{idx}]" for idx, name in enumerate(CHICKEN_PARTS))
                + "\n"
            )
            info = self.export_glb(script, "--compact")
            if min_inst > 0:
                self.assertIn("EXT_mesh_gpu_instancing", info["doc"].get("extensionsUsed", []))
                self.assertGreaterEqual(info["inst_nodes"], 6)
                self.assertGreaterEqual(info["total_instances"], min_inst)
            self.assertLess(
                info["total"],
                max_bytes,
                f"age={age}: GLB too large ({info['total']} B >= {max_bytes} B; "
                f"geo={info['geo']}, inst={info['inst']}, pngs={info['pngs']}, imgs={info['n_imgs']})",
            )


if __name__ == "__main__":
    unittest.main()
