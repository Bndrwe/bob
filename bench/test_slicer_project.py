"""Test the file-to-file slicer formatter with a synthetic, standards-only 3MF."""
import os
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

TOOL = Path(__file__).resolve().parents[1] / "tools/bob_slicer_project.py"
CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
MODEL = "3D/3dmodel.model"
THUMB = "Metadata/thumbnail.png"
SETTINGS = {"slots": {"red": 1, "blue": 2}, "modifiers": {"dense": 85}, "layer": 0.25, "nozzle": 0.5}


def fixture(path, transform=None):
    model = ET.Element("model", xmlns=CORE[1:-1], unit="millimeter")
    resources = ET.SubElement(model, "resources")
    base = ET.SubElement(resources, "basematerials", id="9")
    for color in ("#FF0000", "#0000FF", "#FFFFFF"):
        ET.SubElement(base, "base", name=color, displaycolor=color)
    build = ET.SubElement(model, "build")
    for i, (name, x, size) in enumerate((("red", 0, 10), ("blue", 10, 10), ("dense", 1, 2))):
        ident = str(i + 2)
        obj = ET.SubElement(resources, "object", name=name, id=ident, type="model", pid="9", pindex=str(i))
        mesh = ET.SubElement(obj, "mesh")
        points = ET.SubElement(mesh, "vertices")
        for dx, dy, dz in [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]:
            ET.SubElement(points, "vertex", x=str(x + dx * size), y=str(dy * size), z=str(dz * size))
        tris = ET.SubElement(mesh, "triangles")
        for a, b, c in [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
                        (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]:
            ET.SubElement(tris, "triangle", v1=str(a), v2=str(b), v3=str(c))
        item = ET.SubElement(build, "item", objectid=ident)
        if transform and i == 1:
            item.set("transform", transform)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as out:
        out.writestr(MODEL, ET.tostring(model))
        out.writestr("_rels/.rels", f'<Relationships xmlns="{REL}"><Relationship Target="/{MODEL}" '
                     'Id="model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        out.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')


class SlicerProject(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "flat.3mf"
        self.dest = Path(folder.name) / "project.3mf"
        fixture(self.source)

    def run_tool(self, settings=SETTINGS):
        return subprocess.run([sys.executable, TOOL, self.source, self.dest,
                               "--settings", json.dumps(settings)], text=True,
                              capture_output=True, timeout=10)

    def test_projects_preserve_geometry_slots_and_modifier(self):
        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        stats = json.loads(proc.stdout)
        self.assertEqual(stats["colors"], ["#FF0000", "#0000FF"])
        self.assertEqual(stats["estimated_swaps"], 40)
        self.assertAlmostEqual(stats["estimated_purge_g"], 4.96)
        with ZipFile(self.dest) as archive:
            self.assertIsNone(archive.testzip())
            model = ET.fromstring(archive.read(MODEL))
            self.assertEqual(model.get("unit"), "millimeter")
            self.assertEqual(len(model.findall(".//" + CORE + "triangle")), 36)
            bounds = [float(v.get("x")) for v in model.findall(".//" + CORE + "vertex")]
            self.assertEqual((min(bounds), max(bounds)), (0, 20))
            resource_ids = [r.get("id") for r in model.find(CORE + "resources")]
            self.assertEqual(len(resource_ids), len(set(resource_ids)))
            config = ET.fromstring(archive.read("Metadata/Slic3r_PE_model.config"))
            parts = config.findall("object/volume")
            self.assertEqual([(p.get("firstid"), p.get("lastid")) for p in parts],
                             [("0", "11"), ("12", "23"), ("24", "35")])
            faces = model.findall(".//" + CORE + "triangle")
            self.assertEqual([int(faces[i].get("p1")) for i in (0, 12, 24)], [0, 1, 2])
        self.assertEqual(parts[1].find("metadata[@key='extruder']").get("value"), "2")
        self.assertIsNotNone(parts[2].find("metadata[@value='85%']"))

    @unittest.skipUnless(os.environ.get("PRUSA_SLICER"), "Set PRUSA_SLICER for a real slicer round trip")
    def test_prusaslicer_reopens_settings_and_slices_two_filaments(self):
        proc = self.run_tool()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        root = self.dest.parent
        saved = root / "slicer.ini"
        reopened = root / "reopened.3mf"
        output = root / "sliced.gcode"
        args = [os.environ["PRUSA_SLICER"], self.dest, "--datadir", root / "prefs"]
        proc = subprocess.run(args + ["--save", saved, "--info", "--export-3mf", "--output", reopened],
                              text=True, capture_output=True, timeout=45)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for line in ("size_x = 20.000000", "size_y = 10.000000", "size_z = 10.000000", "manifold = yes"):
            self.assertIn(line, proc.stdout.splitlines())
        settings = set(saved.read_text().splitlines())
        self.assertEqual({line for line in settings if line.startswith("layer_height = ")},
                         {"layer_height = 0.25"})
        self.assertIn("first_layer_height = 0.25", settings)
        self.assertIn("nozzle_diameter = 0.5,0.5", settings)
        self.assertIn("filament_colour = #FF0000;#0000FF", settings)
        self.assertIn("single_extruder_multi_material = 1", settings)
        with ZipFile(reopened) as archive:
            config = ET.fromstring(archive.read("Metadata/Slic3r_PE_model.config"))
        parts = config.findall("object/volume")
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0].find("metadata[@key='extruder']").get("value"), "1")
        self.assertEqual(parts[1].find("metadata[@key='extruder']").get("value"), "2")
        self.assertEqual(parts[2].find("metadata[@key='volume_type']").get("value"), "ParameterModifier")
        self.assertEqual(parts[2].find("metadata[@key='fill_density']").get("value"), "85%")
        proc = subprocess.run(args + ["--export-gcode", "--output", output], text=True,
                              capture_output=True, timeout=45)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        commands = output.read_text().splitlines()
        self.assertIn("T0", commands)
        self.assertIn("T1", commands)

    def test_refuses_to_drop_a_build_transform(self):
        fixture(self.source, "1 0 0 0 1 0 0 0 1 10 0 0")
        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("build transform", proc.stderr)
        self.assertFalse(self.dest.exists())

    def test_refuses_conflicting_slot_and_preserves_existing_output(self):
        proc = self.run_tool({"slots": {"red": True}})
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Expected slots", proc.stderr)
        self.assertFalse(self.dest.exists())
        self.dest.write_text("prior bytes")
        proc = self.run_tool()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("exists", proc.stderr)  # Windows words this differently
        self.assertEqual(self.dest.read_text(), "prior bytes")


if __name__ == "__main__":
    unittest.main()
