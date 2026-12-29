#!/usr/bin/env python3
"""Offline Blender/MaterialX procedural shader graph to Bob Slang transpiler (MIT License).

Pure Python 3 stdlib (+ optional ``bpy`` via ``blender -b file.blend -P tools/blend_to_slang.py``).
Emits parametric Slang (scale, weathering, moisture, seed) targeting ``shader_nodes.slang``
plus optional MaterialX (.mtlx) export for Apple Reality Composer Pro.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET


class TranspileError(ValueError):
    """Base error for shader graph validation or transpilation failures."""


class CycleError(TranspileError):
    """Raised when the input shader node graph contains a cycle."""


class UnsupportedNodeError(TranspileError):
    """Raised when a node bl_idname is not supported by the transpiler."""


SUPPORTED_NODES = frozenset({
    "ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexNoise", "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave", "ShaderNodeTexBrick", "ShaderNodeValToRGB", "ShaderNodeMapRange",
    "ShaderNodeMath", "ShaderNodeMix", "ShaderNodeMixRGB", "ShaderNodeBump",
    "ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial",
    "BobNodeDomainWarp", "BobNodeHeightBlend", "BobNodeSdfShape2D",
})
BLEND_MODES = {
    "MIX": 0, "MULTIPLY": 1, "ADD": 2, "SUBTRACT": 3, "SCREEN": 4,
    "OVERLAY": 5, "DARKEN": 6, "LIGHTEN": 7, "SOFT_LIGHT": 8, "LINEAR_LIGHT": 9,
}
VORONOI_FEATURES = {"F1": 0, "SMOOTH_F1": 1, "F2": 2, "DISTANCE_TO_EDGE": 3, "N_SPHERE_RADIUS": 4}
WAVE_TYPES, WAVE_DIRS, WAVE_PROFILES = {"BANDS": 0, "RINGS": 1}, {"X": 0, "Y": 1, "Z": 2, "DIAGONAL": 3}, {"SIN": 0, "SAW": 1, "TRI": 2}
BPY_PROPS = (
    "operation", "use_clamp", "clamp", "interpolation_type", "data_type", "blend_type",
    "clamp_factor", "clamp_result", "invert", "feature", "distance", "wave_type",
    "bands_direction", "wave_profile", "offset", "offset_frequency", "squash", "squash_frequency",
)


def _ident(name: str, prefix: str = "n_") -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", name.strip()) or "node"
    return f"{prefix}{'_' if cleaned[0].isdigit() else ''}{cleaned}"


def _fmt_f(val: Any) -> str:
    s = f"{float(val):.6g}"
    return f"{s}f" if ("." in s or "e" in s or "E" in s) else f"{s}.0f"


def _fmt_v3(val: Any) -> str:
    if isinstance(val, (int, float)):
        v = _fmt_f(val)
        return f"float3({v}, {v}, {v})"
    seq = list(val) + [0.0, 0.0, 0.0]
    return f"float3({_fmt_f(seq[0])}, {_fmt_f(seq[1])}, {_fmt_f(seq[2])})"


def _normalize_inputs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    out: dict[str, Any] = {}
    seen: dict[str, int] = {}
    for item in (raw if isinstance(raw, list) else ()):
        base = str(item.get("name", "Value"))
        idx = seen.get(base, 0)
        seen[base] = idx + 1
        out[base if idx == 0 else f"{base}_{idx:03d}"] = item.get("default_value", 0.0)
    return out


def load_from_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "nodes" not in data or "links" not in data:
        raise TranspileError(f"Invalid node_tree JSON (missing nodes/links): {path}")
    return data


def load_from_bpy(material_name: str | None = None) -> dict[str, Any]:
    try:
        import bpy  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TranspileError("bpy unavailable; run via `blender -b file.blend -P tools/blend_to_slang.py`.") from exc
    mats = bpy.data.materials
    mat = mats.get(material_name) if material_name else next((m for m in mats if m.use_nodes), None)
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        raise TranspileError(f"Blender material with node_tree not found: {material_name!r}")
    nodes_out: list[dict[str, Any]] = []
    for n in mat.node_tree.nodes:
        props = {a: getattr(n, a) for a in BPY_PROPS if hasattr(n, a)}
        if getattr(n, "color_ramp", None) is not None:
            props["color_ramp"] = {"elements": [{"position": float(e.position), "color": [float(c) for c in e.color]} for e in n.color_ramp.elements]}
        inputs: dict[str, Any] = {}
        seen: dict[str, int] = {}
        for sock in n.inputs:
            idx = seen.get(sock.name, 0)
            seen[sock.name] = idx + 1
            if hasattr(sock, "default_value"):
                dv = sock.default_value
                inputs[sock.name if idx == 0 else f"{sock.name}_{idx:03d}"] = [float(x) for x in dv] if hasattr(dv, "__len__") else float(dv)
        nodes_out.append({"name": n.name, "bl_idname": n.bl_idname, "properties": props, "inputs": inputs})
    links_out = [
        {"from_node": lk.from_node.name, "from_socket": lk.from_socket.name, "to_node": lk.to_node.name, "to_socket": lk.to_socket.name}
        for lk in mat.node_tree.links if getattr(lk, "is_valid", True)
    ]
    return {"schema": "blender.node_tree.v1", "license": "CC0-1.0", "material": mat.name, "nodes": nodes_out, "links": links_out}


def _parse_mtlx_val(val_str: str | None, typ: str) -> Any:
    if not val_str:
        return [0.0, 0.0, 0.0] if typ in ("color3", "vector3") else 0.0
    parts = [float(x.strip()) for x in val_str.split(",") if x.strip()]
    return parts[:3] if typ in ("color3", "vector3") else (parts[0] if parts else 0.0)


def load_from_mtlx(path: Path) -> dict[str, Any]:
    """Parse a simplified MaterialX XML document into the canonical node_tree IR."""
    root = ET.parse(path).getroot()
    if root.tag != "materialx":
        raise TranspileError(f"Expected <materialx> root element in {path}")
    nodes: list[dict[str, Any]] = [{"name": "TexCoord", "bl_idname": "ShaderNodeTexCoord", "properties": {}, "inputs": {}}]
    links: list[dict[str, str]] = []
    mat_name = path.stem
    mtlx_map = {"noise3d": "ShaderNodeTexNoise", "worleynoise3d": "ShaderNodeTexVoronoi", "remap": "ShaderNodeMapRange",
                "mix": "ShaderNodeMix", "bump": "ShaderNodeBump", "multiply": "ShaderNodeMath", "add": "ShaderNodeMath"}
    sock_map = {"in": "Value", "in1": "Value", "in2": "Value_001", "bg": "A", "fg": "B", "mix": "Factor", "scale": "Scale",
                "inlow": "From Min", "inhigh": "From Max", "outlow": "To Min", "outhigh": "To Max", "height": "Height"}
    ng_outputs: dict[str, str] = {}
    for ng in root.findall("nodegraph"):
        for elem in ng:
            if elem.tag == "output":
                ng_outputs[elem.attrib["name"]] = elem.attrib.get("nodename", "")
                continue
            bl_id = mtlx_map.get(elem.tag)
            if bl_id is None:
                continue
            name, props, inputs = elem.attrib["name"], {}, {}
            if elem.tag in ("multiply", "add"):
                props["operation"] = elem.tag.upper()
            elif elem.tag == "mix":
                props.update({"data_type": "RGBA" if elem.attrib.get("type") == "color3" else "FLOAT", "blend_type": "MIX"})
            for inp in elem.findall("input"):
                to_sock = sock_map.get(inp.attrib["name"], inp.attrib["name"].capitalize())
                if "nodename" in inp.attrib:
                    links.append({"from_node": inp.attrib["nodename"], "from_socket": "Fac", "to_node": name, "to_socket": to_sock})
                elif "value" in inp.attrib:
                    inputs[to_sock] = _parse_mtlx_val(inp.attrib["value"], inp.attrib.get("type", "float"))
            if bl_id in ("ShaderNodeTexNoise", "ShaderNodeTexVoronoi"):
                links.append({"from_node": "TexCoord", "from_socket": "Object", "to_node": name, "to_socket": "Vector"})
            nodes.append({"name": name, "bl_idname": bl_id, "properties": props, "inputs": inputs})
    bsdf_in: dict[str, Any] = {"Base Color": [0.5, 0.5, 0.5], "Roughness": 0.5, "Metallic": 0.0}
    surf_map = {"diffuseColor": "Base Color", "base_color": "Base Color", "roughness": "Roughness",
                "specular_roughness": "Roughness", "metallic": "Metallic", "metalness": "Metallic", "normal": "Normal"}
    for surf_tag in ("UsdPreviewSurface", "standard_surface"):
        surf = root.find(surf_tag)
        if surf is None:
            continue
        mat_name = surf.attrib.get("name", mat_name)
        for inp in surf.findall("input"):
            to_sock = surf_map.get(inp.attrib["name"])
            if not to_sock:
                continue
            if "output" in inp.attrib and inp.attrib["output"] in ng_outputs:
                links.append({"from_node": ng_outputs[inp.attrib["output"]], "from_socket": "Color", "to_node": "PrincipledBSDF", "to_socket": to_sock})
            elif "value" in inp.attrib:
                bsdf_in[to_sock] = _parse_mtlx_val(inp.attrib["value"], inp.attrib.get("type", "float"))
    nodes.extend([
        {"name": "PrincipledBSDF", "bl_idname": "ShaderNodeBsdfPrincipled", "properties": {}, "inputs": bsdf_in},
        {"name": "MaterialOutput", "bl_idname": "ShaderNodeOutputMaterial", "properties": {}, "inputs": {}},
    ])
    links.append({"from_node": "PrincipledBSDF", "from_socket": "BSDF", "to_node": "MaterialOutput", "to_socket": "Surface"})
    return {"schema": "blender.node_tree.v1", "license": "CC0-1.0", "material": mat_name, "nodes": nodes, "links": links}


def topo_sort(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate node support and DAG acyclicity, returning nodes in topological order."""
    nodes, links = graph.get("nodes", []), graph.get("links", [])
    by_name: dict[str, dict[str, Any]] = {}
    for node in nodes:
        name, bl_id = node["name"], node["bl_idname"]
        if bl_id not in SUPPORTED_NODES:
            raise UnsupportedNodeError(f"Unsupported Blender node '{name}' ({bl_id})")
        if name in by_name:
            raise TranspileError(f"Duplicate node name: '{name}'")
        by_name[name] = node
    adj: dict[str, list[str]] = {n["name"]: [] for n in nodes}
    indeg: dict[str, int] = {n["name"]: 0 for n in nodes}
    for lk in links:
        u, v = lk["from_node"], lk["to_node"]
        if u not in by_name or v not in by_name:
            raise TranspileError(f"Link references unknown node: {u!r} -> {v!r}")
        if u == v:
            raise CycleError(f"Self-loop cycle detected on node '{u}'")
        adj[u].append(v)
        indeg[v] += 1
    q = deque(n["name"] for n in nodes if indeg[n["name"]] == 0)
    ordered: list[dict[str, Any]] = []
    while q:
        cur = q.popleft()
        ordered.append(by_name[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if len(ordered) != len(nodes):
        cyclic = sorted(k for k, deg in indeg.items() if deg > 0)
        raise CycleError(f"Cycle detected in shader DAG involving nodes: {', '.join(cyclic)}")
    return ordered


def _emit_ramp(var: str, fac: str, elements: list[dict[str, Any]]) -> str:
    stops = sorted(elements, key=lambda e: float(e["position"])) or [
        {"position": 0.0, "color": [0.0, 0.0, 0.0]}, {"position": 1.0, "color": [1.0, 1.0, 1.0]}
    ]
    while len(stops) < 3:
        stops.append(stops[-1])
    fn = "sn_color_ramp_3" if len(stops) == 3 else "sn_color_ramp_4"
    args = ", ".join(f"{_fmt_v3(s['color'])}, {_fmt_f(s['position'])}" for s in stops[:4])
    return f"    float3 {var} = {fn}({fac}, {args});"


def _emit_math(var: str, op: str, a: str, b: str, c: str, use_clamp: bool) -> str:
    exprs = {
        "ADD": f"({a} + {b})", "SUBTRACT": f"({a} - {b})", "MULTIPLY": f"({a} * {b})",
        "DIVIDE": f"({a} / max(abs({b}), 1e-6f))", "POWER": f"pow(max({a}, 1e-6f), {b})",
        "MINIMUM": f"min({a}, {b})", "MAXIMUM": f"max({a}, {b})", "MULTIPLY_ADD": f"({a} * {b} + {c})",
        "LESS_THAN": f"({a} < {b} ? 1.0f : 0.0f)", "GREATER_THAN": f"({a} > {b} ? 1.0f : 0.0f)",
        "SINE": f"sin({a})", "COSINE": f"cos({a})", "ABS": f"abs({a})", "FRACT": f"frac({a})",
        "BIAS_GAIN": f"sn_shaping_bias_gain({a}, {b}, {c})",
    }
    if op not in exprs:
        raise TranspileError(f"Unsupported ShaderNodeMath operation: {op}")
    return f"    float {var} = {'saturate(' + exprs[op] + ')' if use_clamp else exprs[op]};"


def transpile_to_slang(graph: dict[str, Any], fn_name: str | None = None, module_name: str | None = None) -> str:
    """Transpile a validated node_tree graph into Bob Slang targeting shader_nodes.slang."""
    ordered = topo_sort(graph)
    mat_name = str(graph.get("material", "procedural_mat"))
    fn = _ident(fn_name or f"eval_mat_{mat_name}", prefix="")
    mod = _ident(module_name or fn, prefix="")
    incoming = {(lk["to_node"], lk["to_socket"]): (lk["from_node"], lk["from_socket"]) for lk in graph.get("links", [])}
    outputs: dict[tuple[str, str], tuple[str, str]] = {}

    def get_in(node: dict[str, Any], sock: str, kind: str, default: Any, aliases: tuple[str, ...] = ()) -> str:
        for cand in (sock, *aliases):
            if (node["name"], cand) in incoming:
                fn_node, fn_sock = incoming[(node["name"], cand)]
                expr, src_kind = outputs.get((fn_node, fn_sock), outputs[(fn_node, "*")])
                if kind == "float" and src_kind == "float3":
                    return f"dot({expr}, float3(0.2126f, 0.7152f, 0.0722f))"
                return f"float3({expr}, {expr}, {expr})" if (kind == "float3" and src_kind == "float") else expr
        in_map = _normalize_inputs(node.get("inputs", {}))
        for cand in (sock, *aliases):
            if cand in in_map:
                return _fmt_v3(in_map[cand]) if kind == "float3" else _fmt_f(in_map[cand])
        return _fmt_v3(default) if kind == "float3" else _fmt_f(default)

    lines = [
        "// Auto-generated by tools/blend_to_slang.py (MIT License). Zero PNG textures.",
        f"// Source material: {mat_name} (License: {graph.get('license', 'CC0-1.0')})",
        f"module {mod};", "", "import shader_nodes;", "",
        f"public ShaderNodeOut {fn}(",
        "    float3 p, float3 n_geom, float scale = 1.0f,",
        "    float weathering = 0.0f, float moisture = 0.0f, uint seed = 0u",
        ") {",
    ]
    last_height, bsdf_out = "0.5f", None
    for idx, node in enumerate(ordered):
        name, bl_id, props = node["name"], node["bl_idname"], node.get("properties", {})
        v, n_seed = _ident(name), f"(seed + {idx * 1013}u)"
        if bl_id == "ShaderNodeTexCoord":
            lines.append(f"    float3 {v}_obj = p * scale;")
            outputs[(name, "Object")] = outputs[(name, "Generated")] = outputs[(name, "*")] = (f"{v}_obj", "float3")
            outputs[(name, "Normal")], outputs[(name, "UV")] = ("n_geom", "float3"), (f"float3({v}_obj.x, {v}_obj.y, 0.0f)", "float3")
        elif bl_id == "ShaderNodeMapping":
            lines.append(f"    float3 {v} = sn_mapping_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Location', 'float3', [0, 0, 0])}, {get_in(node, 'Rotation', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float3', [1, 1, 1])});")
            outputs[(name, "Vector")] = outputs[(name, "*")] = (v, "float3")
        elif bl_id == "BobNodeDomainWarp":
            lines.append(f"    float3 {v} = sn_domain_warp_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float', 2.0)}, {get_in(node, 'Strength', 'float', 0.25)}, {n_seed});")
            outputs[(name, "Vector")] = outputs[(name, "*")] = (v, "float3")
        elif bl_id == "ShaderNodeTexNoise":
            args = [get_in(node, "Vector", "float3", [0, 0, 0]), get_in(node, "Scale", "float", 5.0), get_in(node, "Detail", "float", 4.0),
                    get_in(node, "Roughness", "float", 0.5), get_in(node, "Lacunarity", "float", 2.0), get_in(node, "Distortion", "float", 0.0), n_seed]
            lines.append(f"    float4 {v} = sn_noise_3d_fp({', '.join(args)});")
            outputs[(name, "Fac")] = outputs[(name, "*")] = (f"{v}.x", "float")
            outputs[(name, "Color")], last_height = (f"{v}.yzw", "float3"), f"{v}.x"
        elif bl_id == "ShaderNodeTexVoronoi":
            feat = VORONOI_FEATURES.get(str(props.get("feature", "F1")), 0)
            lines.append(f"    float4 {v} = sn_voronoi_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float', 5.0)}, {get_in(node, 'Randomness', 'float', 1.0)}, {feat}u, {n_seed});")
            outputs[(name, "Distance")] = outputs[(name, "Fac")] = outputs[(name, "*")] = (f"{v}.x", "float")
            outputs[(name, "Color")] = outputs[(name, "Position")] = (f"{v}.yzw", "float3")
            last_height = f"{v}.x"
        elif bl_id == "ShaderNodeTexWave":
            wt, wd, wp = WAVE_TYPES.get(str(props.get("wave_type", "BANDS")), 0), WAVE_DIRS.get(str(props.get("bands_direction", "X")), 0), WAVE_PROFILES.get(str(props.get("wave_profile", "SIN")), 0)
            args = [get_in(node, "Vector", "float3", [0, 0, 0]), get_in(node, "Scale", "float", 5.0), get_in(node, "Distortion", "float", 0.0),
                    get_in(node, "Detail", "float", 2.0), get_in(node, "Detail Scale", "float", 1.0), get_in(node, "Detail Roughness", "float", 0.5),
                    get_in(node, "Phase Offset", "float", 0.0), f"{wt}u", f"{wd}u", f"{wp}u", n_seed]
            lines.append(f"    float4 {v} = sn_wave_3d({', '.join(args)});")
            outputs[(name, "Fac")] = outputs[(name, "*")] = (f"{v}.x", "float")
            outputs[(name, "Color")], last_height = (f"{v}.yzw", "float3"), f"{v}.x"
        elif bl_id == "ShaderNodeTexBrick":
            c1, c2, mc = get_in(node, "Color1", "float3", [0.8, 0.3, 0.2]), get_in(node, "Color2", "float3", [0.4, 0.15, 0.1]), get_in(node, "Mortar", "float3", [0.15, 0.14, 0.13])
            args = [f"{get_in(node, 'Vector', 'float3', [0, 0, 0])}.xy", get_in(node, "Scale", "float", 5.0), get_in(node, "Brick Width", "float", 0.5),
                    get_in(node, "Row Height", "float", 0.25), get_in(node, "Mortar Size", "float", 0.02), get_in(node, "Mortar Smooth", "float", 0.1),
                    _fmt_f(props.get("offset", 0.5)), get_in(node, "Bias", "float", 0.0), n_seed]
            lines.append(f"    float4 {v} = sn_brick_2d({', '.join(args)});")
            lines.append(f"    float3 {v}_col = sn_mix_color(0u, {mc}, sn_mix_color(0u, {c1}, {c2}, {v}.y), 1.0f - {v}.x);")
            outputs[(name, "Fac")], outputs[(name, "Color")] = (f"{v}.x", "float"), (f"{v}_col", "float3")
            outputs[(name, "*")], last_height = (f"{v}_col", "float3"), f"{v}.z"
        elif bl_id == "BobNodeSdfShape2D":
            lines.append(f"    float {v} = sn_sdf_shape_2d({get_in(node, 'Vector', 'float3', [0, 0, 0])}.xy, {int(props.get('shape', 0))}u, {get_in(node, 'Radius', 'float', 0.35)});")
            outputs[(name, "Distance")] = outputs[(name, "Fac")] = outputs[(name, "*")] = (v, "float")
        elif bl_id == "ShaderNodeValToRGB":
            lines.append(_emit_ramp(v, get_in(node, "Fac", "float", 0.5), props.get("color_ramp", {}).get("elements", [])))
            outputs[(name, "Color")] = outputs[(name, "*")] = (v, "float3")
            outputs[(name, "Alpha")] = ("1.0f", "float")
        elif bl_id == "ShaderNodeMapRange":
            args = [get_in(node, "Value", "float", 0.5), get_in(node, "From Min", "float", 0.0), get_in(node, "From Max", "float", 1.0),
                    get_in(node, "To Min", "float", 0.0), get_in(node, "To Max", "float", 1.0), "true" if props.get("clamp", True) else "false"]
            lines.append(f"    float {v} = sn_map_range({', '.join(args)});")
            outputs[(name, "Result")] = outputs[(name, "*")] = (v, "float")
        elif bl_id == "ShaderNodeMath":
            lines.append(_emit_math(v, str(props.get("operation", "ADD")), get_in(node, "Value", "float", 0.5),
                                    get_in(node, "Value_001", "float", 0.5, ("B",)), get_in(node, "Value_002", "float", 0.5, ("C",)), bool(props.get("use_clamp", False))))
            outputs[(name, "Value")] = outputs[(name, "*")] = (v, "float")
        elif bl_id in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            fac = get_in(node, "Factor", "float", 0.5, ("Fac",))
            if str(props.get("data_type", "RGBA")) == "FLOAT":
                lines.append(f"    float {v} = lerp({get_in(node, 'A', 'float', 0.0)}, {get_in(node, 'B', 'float', 1.0)}, saturate({fac}));")
                outputs[(name, "Result")] = outputs[(name, "*")] = (v, "float")
            else:
                bmode = BLEND_MODES.get(str(props.get("blend_type", "MIX")), 0)
                lines.append(f"    float3 {v} = sn_mix_color({bmode}u, {get_in(node, 'A', 'float3', [0.5, 0.5, 0.5], ('Color1',))}, {get_in(node, 'B', 'float3', [0.5, 0.5, 0.5], ('Color2',))}, saturate({fac}));")
                outputs[(name, "Result")] = outputs[(name, "Color")] = outputs[(name, "*")] = (v, "float3")
        elif bl_id == "BobNodeHeightBlend":
            lines.append(f"    float {v} = sn_height_blend({get_in(node, 'Height1', 'float', 0.5)}, {get_in(node, 'Height2', 'float', 0.5)}, {get_in(node, 'Factor', 'float', 0.5)}, {get_in(node, 'Contrast', 'float', 0.2)});")
            outputs[(name, "Factor")] = outputs[(name, "*")] = (v, "float")
        elif bl_id == "ShaderNodeBump":
            ht = get_in(node, "Height", "float", 0.5)
            n_in = get_in(node, "Normal", "float3", [0, 0, 1]) if (name, "Normal") in incoming else "n_geom"
            lines.append(f"    float3 {v} = sn_bump_3d({n_in}, p, {ht}, {get_in(node, 'Strength', 'float', 1.0)}, {get_in(node, 'Distance', 'float', 0.1)}, {'true' if props.get('invert', False) else 'false'});")
            outputs[(name, "Normal")] = outputs[(name, "*")] = (v, "float3")
            last_height = ht
        elif bl_id == "ShaderNodeBsdfPrincipled":
            albedo = get_in(node, "Base Color", "float3", [0.8, 0.8, 0.8])
            bsdf_out = {"albedo": albedo, "roughness": get_in(node, "Roughness", "float", 0.5), "metallic": get_in(node, "Metallic", "float", 0.0),
                        "normal": get_in(node, "Normal", "float3", [0, 0, 1]) if (name, "Normal") in incoming else "n_geom"}
            outputs[(name, "BSDF")] = outputs[(name, "*")] = (albedo, "float3")
        elif bl_id == "ShaderNodeOutputMaterial" and (name, "Displacement") in incoming:
            last_height = get_in(node, "Displacement", "float", 0.5)

    if bsdf_out is None:
        raise TranspileError("Shader graph is missing a ShaderNodeBsdfPrincipled node.")
    lines.extend([
        f"    float cavity = sn_slope_cavity_mask(n_geom, {last_height});",
        f"    float3 base_col = sn_mix_color(1u, {bsdf_out['albedo']}, float3(0.65f, 0.62f, 0.58f), saturate(weathering * cavity));",
        "    base_col = base_col * lerp(1.0f, 0.62f, saturate(moisture));",
        f"    float rough = saturate({bsdf_out['roughness']} + weathering * 0.18f * cavity - moisture * 0.35f);",
        "    ShaderNodeOut out;",
        "    out.albedo = max(base_col, float3(0.005f, 0.005f, 0.005f));",
        f"    out.normal = normalize({bsdf_out['normal']});",
        "    out.roughness = clamp(rough, 0.04f, 0.99f);",
        f"    out.metallic = saturate({bsdf_out['metallic']});",
        "    out.ao = saturate(1.0f - weathering * 0.35f * cavity);",
        f"    out.height = saturate({last_height});",
        "    return out;", "}", "",
    ])
    return "\n".join(lines)


def emit_mtlx(graph: dict[str, Any], material_name: str | None = None) -> str:
    """Emit a Reality Composer Pro compatible MaterialX 1.38 XML skeleton."""
    ordered = topo_sort(graph)
    mat = _ident(material_name or str(graph.get("material", "Material")), prefix="")
    root = ET.Element("materialx", {"version": "1.38", "colorspace": "lin_rec709"})
    ng_name = f"NG_{mat}"
    ng = ET.SubElement(root, "nodegraph", {"name": ng_name})
    incoming = {(lk["to_node"], lk["to_socket"]): lk["from_node"] for lk in graph.get("links", [])}
    bsdf_node, emitted = None, {}
    for node in ordered:
        name, bl_id = node["name"], node["bl_idname"]
        n_id, in_map = _ident(name, prefix="mtlx_"), _normalize_inputs(node.get("inputs", {}))
        if bl_id in ("ShaderNodeTexNoise", "ShaderNodeTexWave", "ShaderNodeTexBrick"):
            el = ET.SubElement(ng, "noise3d", {"name": n_id, "type": "float"})
            ET.SubElement(el, "input", {"name": "amplitude", "type": "float", "value": "1.0"})
            emitted[name] = n_id
        elif bl_id == "ShaderNodeTexVoronoi":
            el = ET.SubElement(ng, "worleynoise3d", {"name": n_id, "type": "float"})
            ET.SubElement(el, "input", {"name": "jitter", "type": "float", "value": str(in_map.get("Randomness", 1.0))})
            emitted[name] = n_id
        elif bl_id == "ShaderNodeMapRange":
            el = ET.SubElement(ng, "remap", {"name": n_id, "type": "float"})
            for k, mk in (("From Min", "inlow"), ("From Max", "inhigh"), ("To Min", "outlow"), ("To Max", "outhigh")):
                if k in in_map:
                    ET.SubElement(el, "input", {"name": mk, "type": "float", "value": str(in_map[k])})
            if (name, "Value") in incoming and incoming[(name, "Value")] in emitted:
                ET.SubElement(el, "input", {"name": "in", "type": "float", "nodename": emitted[incoming[(name, "Value")]]})
            emitted[name] = n_id
        elif bl_id == "ShaderNodeValToRGB":
            elems = node.get("properties", {}).get("color_ramp", {}).get("elements", [])
            c0, c1 = (elems[0]["color"][:3], elems[-1]["color"][:3]) if elems else ([0.2, 0.2, 0.2], [0.8, 0.8, 0.8])
            el = ET.SubElement(ng, "mix", {"name": n_id, "type": "color3"})
            ET.SubElement(el, "input", {"name": "bg", "type": "color3", "value": ", ".join(map(str, c0))})
            ET.SubElement(el, "input", {"name": "fg", "type": "color3", "value": ", ".join(map(str, c1))})
            if (name, "Fac") in incoming and incoming[(name, "Fac")] in emitted:
                ET.SubElement(el, "input", {"name": "mix", "type": "float", "nodename": emitted[incoming[(name, "Fac")]]})
            emitted[name] = n_id
        elif bl_id in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            ET.SubElement(ng, "mix", {"name": n_id, "type": "color3" if node.get("properties", {}).get("data_type", "RGBA") != "FLOAT" else "float"})
            emitted[name] = n_id
        elif bl_id == "ShaderNodeBump":
            el = ET.SubElement(ng, "bump", {"name": n_id, "type": "vector3"})
            ET.SubElement(el, "input", {"name": "scale", "type": "float", "value": str(in_map.get("Strength", 1.0))})
            if (name, "Height") in incoming and incoming[(name, "Height")] in emitted:
                ET.SubElement(el, "input", {"name": "height", "type": "float", "nodename": emitted[incoming[(name, "Height")]]})
            emitted[name] = n_id
        elif bl_id == "ShaderNodeBsdfPrincipled":
            bsdf_node = node
    surf = ET.SubElement(root, "UsdPreviewSurface", {"name": f"SR_{mat}", "type": "surfaceshader"})
    if bsdf_node is not None:
        bname, in_map = bsdf_node["name"], _normalize_inputs(bsdf_node.get("inputs", {}))
        for b_sock, m_inp, m_typ, default in (
            ("Base Color", "diffuseColor", "color3", "0.5, 0.5, 0.5"), ("Roughness", "roughness", "float", "0.5"),
            ("Metallic", "metallic", "float", "0.0"), ("Normal", "normal", "vector3", "0.0, 0.0, 1.0"),
        ):
            if (bname, b_sock) in incoming and incoming[(bname, b_sock)] in emitted:
                out_name = f"out_{m_inp}"
                ET.SubElement(ng, "output", {"name": out_name, "type": m_typ, "nodename": emitted[incoming[(bname, b_sock)]]})
                ET.SubElement(surf, "input", {"name": m_inp, "type": m_typ, "nodegraph": ng_name, "output": out_name})
            else:
                dv = in_map.get(b_sock)
                val = ", ".join(map(str, dv[:3])) if isinstance(dv, list) else (str(dv) if dv is not None else default)
                ET.SubElement(surf, "input", {"name": m_inp, "type": m_typ, "value": val})
    sm = ET.SubElement(root, "surfacematerial", {"name": mat, "type": "material"})
    ET.SubElement(sm, "input", {"name": "surfaceshader", "type": "surfaceshader", "nodename": f"SR_{mat}"})
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        raw = raw[raw.index("--") + 1:]
    p = argparse.ArgumentParser(description="Transpile Blender/MaterialX procedural graphs to Bob Slang.")
    p.add_argument("--in", dest="in_path", type=Path, help="Input node_tree .json or .mtlx file.")
    p.add_argument("--material", help="Blender material name (when running via blender -b ... -P).")
    p.add_argument("--out", dest="out_path", type=Path, help="Output .slang file path.")
    p.add_argument("--fn", dest="fn_name", help="Generated Slang function name.")
    p.add_argument("--module", dest="module_name", help="Generated Slang module name.")
    p.add_argument("--emit-mtlx", dest="mtlx_path", type=Path, help="Optional MaterialX .mtlx export path.")
    p.add_argument("--dump-json", dest="json_path", type=Path, help="Optional normalized node_tree JSON dump.")
    args = p.parse_args(raw)
    graph = (load_from_mtlx(args.in_path) if args.in_path.suffix.lower() == ".mtlx" else load_from_json(args.in_path)) if args.in_path else load_from_bpy(args.material)
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    slang_src = transpile_to_slang(graph, fn_name=args.fn_name, module_name=args.module_name or (args.out_path.stem if args.out_path else None))
    if args.out_path is not None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        args.out_path.write_text(slang_src, encoding="utf-8")
    else:
        sys.stdout.write(slang_src)
    if args.mtlx_path is not None:
        args.mtlx_path.parent.mkdir(parents=True, exist_ok=True)
        args.mtlx_path.write_text(emit_mtlx(graph, material_name=args.material), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
