"""Convert stock Bob GLB meshes to a flat core 3MF (standard library only)."""

import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import struct
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

MM = {"m": 1000, "cm": 10, "mm": 1, "um": 0.001, "in": 25.4, "ft": 304.8}
LIMIT = 64 * 1024 * 1024
TRIANGLES = 100_000
IDENTITY_3X3 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
TYPES = """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""
RELS = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Target="/3D/3dmodel.model" Id="model"
Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(n):
    require(type(n) is int and n >= 0, "expected a nonnegative GLB index or size")
    return n


def finite(values, count):
    return len(values) == count and all(type(v) in (int, float) and math.isfinite(v) for v in values)


def glb(data):
    require(28 <= len(data) <= LIMIT, "expected a GLB file of at most 64 MiB")
    require(struct.unpack_from("<4sII", data) == (b"glTF", 2, len(data)), "invalid GLB 2.0 header")
    n, kind = struct.unpack_from("<I4s", data, 12)
    end = 20 + n
    require(kind == b"JSON" and n % 4 == 0 and end <= len(data), "invalid GLB JSON chunk")
    require(end + 8 <= len(data), "no GLB binary chunk (an empty scene has none)")
    size, kind = struct.unpack_from("<I4s", data, end)
    require(kind == b"BIN\0" and size % 4 == 0 and end + 8 + size == len(data),
            "expected one GLB binary chunk")
    doc = json.loads(data[20:end].decode("utf-8"))
    require(doc.get("asset") == {"version": "2.0", "generator": "bob"},
            "expected a GLB produced by Bob")
    require(not any(doc.get(k) for k in ("skins", "animations", "extensionsRequired")),
            "animated, skinned, or extension-dependent meshes are unsupported")
    buffer, = doc["buffers"]
    length = number(buffer["byteLength"])
    require("uri" not in buffer and 0 <= size - length <= 3, "invalid embedded GLB buffer")
    return doc, memoryview(data)[end + 8:end + 8 + length]


def read(doc, data, index, layout):
    shape, kind, fmt = layout
    a = doc["accessors"][number(index)]
    view = doc["bufferViews"][number(a["bufferView"])]
    require(a["type"] == shape and a["componentType"] == kind
            and not any(k in a for k in ("sparse", "normalized", "extensions"))
            and view["buffer"] == 0 and "byteStride" not in view,
            "unsupported packed Bob GLB accessor")
    start = number(view.get("byteOffset", 0))
    end = start + number(view["byteLength"])
    pos = start + number(a.get("byteOffset", 0))
    count = number(a["count"])
    stop = pos + count * struct.calcsize(fmt)
    require(0 < count <= TRIANGLES * 3 and start <= pos <= stop <= end <= len(data),
            "GLB accessor outside its buffer or over the triangle budget")
    return struct.iter_unpack(fmt, data[pos:stop])


def offset(node):
    require(not any(k in node for k in ("rotation", "scale", "weights", "skin", "extensions")),
            "only translation-only Bob mesh and group nodes are supported")
    if "matrix" in node:
        m = node["matrix"]
        require("translation" not in node and finite(m, 16)
                and m[:12] == IDENTITY_3X3 and m[15] == 1,
                "only translation-only Bob instance matrices are supported")
        return m[12:15]
    t = node.get("translation", [0, 0, 0])
    require(finite(t, 3), "invalid Bob node translation")
    return t


def parts(doc):
    scene, = doc["scenes"]
    require(doc.get("scene", 0) == 0, "expected one Bob scene")
    roots = list(reversed(scene.get("nodes", [])))
    pending = [(i, (0, 0, 0)) for i in roots]
    seen = set()
    while pending:
        i, parent = pending.pop()
        node = doc["nodes"][number(i)]
        require(i not in seen, "repeated or cyclic Bob scene node")
        seen.add(i)
        children = node.get("children", [])
        if "mesh" not in node and not children:
            continue  # Bob's empty parts, cameras and lights are leaf nodes.
        t = tuple(a + b for a, b in zip(parent, offset(node)))
        if "mesh" in node:
            yield node, t
        pending.extend((c, t) for c in reversed(children))


def srgb(doc, primitive):
    mat = (doc["materials"][number(primitive["material"])]
           if "material" in primitive else {})
    rgba = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
    require(finite(rgba, 4), "nonfinite Bob base colour")

    def byte(linear):
        v = min(1, max(0, linear))
        encoded = v * 12.92 if v <= .0031308 else 1.055 * v ** (1 / 2.4) - .055
        return int(encoded * 255 + .5)

    return "#" + "".join(f"{byte(v):02X}" for v in rgba[:3])


def mesh(doc, data, primitive, t, scale, budget):
    attrs = primitive["attributes"]
    require(primitive.get("mode", 4) == 4 and "targets" not in primitive
            and "extensions" not in primitive and set(attrs) <= {"POSITION", "NORMAL"},
            "expected Bob's single indexed triangle primitive")
    positions = list(read(doc, data, attrs["POSITION"], ("VEC3", 5126, "<fff")))
    index = number(primitive["indices"])
    accessor = doc["accessors"][index]
    kind = number(accessor["componentType"])
    require(kind in (5123, 5125), "unsupported Bob GLB index component type")
    triangles = read(doc, data, index, ("SCALAR", kind, "<H" if kind == 5123 else "<I"))
    count = accessor["count"]
    require(count % 3 == 0, "Bob triangle index count must be divisible by three")
    require(count // 3 <= budget, "mesh exceeds the triangle budget")
    unique, vertices, faces = {}, [], []
    edges = Counter()
    volume = 0.0
    for row in zip(triangles, triangles, triangles):
        ids = []
        for (i,) in row:
            p = positions[i]
            if p not in unique:
                x, y, z = (a + b for a, b in zip(p, t))
                point = x * scale, -z * scale, y * scale  # Bob GLB: (x, z, -y)
                require(all(math.isfinite(c) for c in point), "nonfinite coordinates")
                require(all(abs(c) <= 1_000_000 for c in point), "coordinates exceed 1000000 mm")
                unique[p] = len(vertices)
                vertices.append(point)
            ids.append(unique[p])
        a, b, c = ids
        p, q, r = (vertices[i] for i in ids)
        u = [j - i for i, j in zip(p, q)]
        v = [j - i for i, j in zip(p, r)]
        normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        require(any(normal), "degenerate triangle after exact-coordinate welding")
        volume += sum((x - origin) * n for x, origin, n in zip(p, vertices[0], normal))
        faces.append(ids)
        edges.update(((a,b), (b,c), (c,a)))
    require(all(n == 1 for n in edges.values()), "ambiguous coincident edges after exact-coordinate welding")
    require(all((b,a) in edges for a,b in edges), "Bob mesh is not consistently wound and closed")
    require(math.isfinite(volume) and volume > 0, "Bob mesh must have positive signed volume")
    return vertices, faces


def convert(data, unit):
    doc, data = glb(data)
    root = ET.Element("model", unit="millimeter", xmlns=CORE)
    resources = ET.SubElement(root, "resources")
    base = ET.SubElement(resources, "basematerials", id="1")
    build = ET.SubElement(root, "build")
    names = set()
    remaining = TRIANGLES
    for node, translation in parts(doc):
        name = node.get("name")
        require(isinstance(name, str) and name.isprintable() and name not in names,
                "Bob mesh nodes need distinct printable names")
        primitive, = doc["meshes"][number(node["mesh"])]["primitives"]
        points, faces = mesh(doc, data, primitive, translation, MM[unit], remaining)
        remaining -= len(faces)
        ident = str(len(names) + 2)
        obj = ET.SubElement(resources, "object", id=ident, name=name, type="model",
                            pid="1", pindex=str(len(names)))
        ET.SubElement(base, "base", name=name, displaycolor=srgb(doc, primitive))
        element = ET.SubElement(obj, "mesh")
        verts = ET.SubElement(element, "vertices")
        for x, y, z in points:
            ET.SubElement(verts, "vertex", x=repr(x), y=repr(y), z=repr(z))
        tris = ET.SubElement(element, "triangles")
        for a, b, c in faces:
            ET.SubElement(tris, "triangle", v1=str(a), v2=str(b), v3=str(c))
        ET.SubElement(build, "item", objectid=ident)
        names.add(name)
    require(names, "Bob scene has no printable mesh")
    model = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    require(len(model) <= LIMIT, "3MF model exceeds 64 MiB")
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        for name, payload in (("[Content_Types].xml", TYPES), ("_rels/.rels", RELS),
                              ("3D/3dmodel.model", model)):
            archive.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path, help="local GLB exported by Bob")
    parser.add_argument("output", type=Path, help="new 3MF file (no overwrite)")
    parser.add_argument("--model-unit", choices=MM, required=True, help="unit used in the Bob script")
    args = parser.parse_args()
    try:
        with args.glb.open("rb") as source:
            result = convert(source.read(LIMIT + 1), args.model_unit)
        with args.output.open("xb") as out:
            out.write(result)
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, RecursionError,
            TypeError, ValueError, struct.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
