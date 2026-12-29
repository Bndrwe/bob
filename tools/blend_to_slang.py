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
    "MIX": 0, "MULTIPLY": 1, "ADD": 2, "OVERLAY": 3, "SCREEN": 4,
    "SUBTRACT": 0, "DARKEN": 1, "LIGHTEN": 4, "SOFT_LIGHT": 3, "LINEAR_LIGHT": 2,
}
VORONOI_FEATURES = {"F1": 0, "SMOOTH_F1": 1, "DISTANCE_TO_EDGE": 2, "F2": 0, "N_SPHERE_RADIUS": 0}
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
    if isinstance(val, (int, float)): v = _fmt_f(val); return f"float3({v}, {v}, {v})"
    seq = list(val) + [0.0, 0.0, 0.0]
    return f"float3({_fmt_f(seq[0])}, {_fmt_f(seq[1])}, {_fmt_f(seq[2])})"

def _normalize_inputs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict): return dict(raw)
    out, seen = {}, {}
    for item in (raw if isinstance(raw, list) else ()):
        base = str(item.get("name", "Value"))
        idx = seen.get(base, 0); seen[base] = idx + 1
        out[base if idx == 0 else f"{base}_{idx:03d}"] = item.get("default_value", 0.0)
    return out

def load_from_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "nodes" not in data or "links" not in data: raise TranspileError(f"Invalid node_tree JSON (missing nodes/links): {path}")
    return data

def load_from_bpy(material_name: str | None = None) -> dict[str, Any]:
    try: import bpy  # type: ignore[import-not-found]
    except ImportError as exc: raise TranspileError("bpy unavailable; run via `blender -b file.blend -P tools/blend_to_slang.py`.") from exc
    mats = bpy.data.materials
    mat = mats.get(material_name) if material_name else next((m for m in mats if m.use_nodes), None)
    if mat is None or not mat.use_nodes or mat.node_tree is None: raise TranspileError(f"Blender material with node_tree not found: {material_name!r}")
    nodes_out: list[dict[str, Any]] = []
    for n in mat.node_tree.nodes:
        props = {a: getattr(n, a) for a in BPY_PROPS if hasattr(n, a)}
        if getattr(n, "color_ramp", None) is not None:
            props["color_ramp"] = {"elements": [{"position": float(e.position), "color": [float(c) for c in e.color]} for e in n.color_ramp.elements]}
        inputs, seen = {}, {}
        for sock in n.inputs:
            idx = seen.get(sock.name, 0); seen[sock.name] = idx + 1
            if hasattr(sock, "default_value"):
                dv = sock.default_value
                inputs[sock.name if idx == 0 else f"{sock.name}_{idx:03d}"] = [float(x) for x in dv] if hasattr(dv, "__len__") else float(dv)
        nodes_out.append({"name": n.name, "bl_idname": n.bl_idname, "properties": props, "inputs": inputs})
    links_out = [{"from_node": lk.from_node.name, "from_socket": lk.from_socket.name, "to_node": lk.to_node.name, "to_socket": lk.to_socket.name}
                 for lk in mat.node_tree.links if getattr(lk, "is_valid", True)]
    return {"schema": "blender.node_tree.v1", "license": "CC0-1.0", "material": mat.name, "nodes": nodes_out, "links": links_out}

def _parse_mtlx_val(val_str: str | None, typ: str) -> Any:
    if not val_str: return [0.0, 0.0, 0.0] if typ in ("color3", "vector3") else 0.0
    parts = [float(x.strip()) for x in val_str.split(",") if x.strip()]
    return parts[:3] if typ in ("color3", "vector3") else (parts[0] if parts else 0.0)


def load_from_mtlx(path: Path) -> dict[str, Any]:
    """Parse a simplified MaterialX XML document into the canonical node_tree IR."""
    root = ET.parse(path).getroot()
    if root.tag != "materialx":
        raise TranspileError(f"Expected <materialx> root element in {path}")
    nodes: list[dict[str, Any]] = [{"name": "TexCoord", "bl_idname": "ShaderNodeTexCoord", "properties": {}, "inputs": {}}]
    links: list[dict[str, str]] = []
    mat_name, ng_outputs = path.stem, {}
    mtlx_map = {"noise3d": "ShaderNodeTexNoise", "worleynoise3d": "ShaderNodeTexVoronoi", "remap": "ShaderNodeMapRange",
                "mix": "ShaderNodeMix", "bump": "ShaderNodeBump", "multiply": "ShaderNodeMath", "add": "ShaderNodeMath"}
    sock_map = {"in": "Value", "in1": "Value", "in2": "Value_001", "bg": "A", "fg": "B", "mix": "Factor", "scale": "Scale",
                "inlow": "From Min", "inhigh": "From Max", "outlow": "To Min", "outhigh": "To Max", "height": "Height"}
    for ng in root.findall("nodegraph"):
        for elem in ng:
            if elem.tag == "output":
                ng_outputs[elem.attrib["name"]] = elem.attrib.get("nodename", "")
                continue
            if (bl_id := mtlx_map.get(elem.tag)) is None:
                continue
            name, props, inputs = elem.attrib["name"], {}, {}
            if elem.tag in ("multiply", "add"): props["operation"] = elem.tag.upper()
            elif elem.tag == "mix": props.update({"data_type": "RGBA" if elem.attrib.get("type") == "color3" else "FLOAT", "blend_type": "MIX"})
            for inp in elem.findall("input"):
                to_sock = sock_map.get(inp.attrib["name"], inp.attrib["name"].capitalize())
                if "nodename" in inp.attrib: links.append({"from_node": inp.attrib["nodename"], "from_socket": "Fac", "to_node": name, "to_socket": to_sock})
                elif "value" in inp.attrib: inputs[to_sock] = _parse_mtlx_val(inp.attrib["value"], inp.attrib.get("type", "float"))
            if bl_id in ("ShaderNodeTexNoise", "ShaderNodeTexVoronoi"):
                links.append({"from_node": "TexCoord", "from_socket": "Object", "to_node": name, "to_socket": "Vector"})
            nodes.append({"name": name, "bl_idname": bl_id, "properties": props, "inputs": inputs})
    bsdf_in: dict[str, Any] = {"Base Color": [0.5, 0.5, 0.5], "Roughness": 0.5, "Metallic": 0.0}
    surf_map = {"diffuseColor": "Base Color", "base_color": "Base Color", "roughness": "Roughness",
                "specular_roughness": "Roughness", "metallic": "Metallic", "metalness": "Metallic", "normal": "Normal"}
    for surf in (s for tag in ("UsdPreviewSurface", "standard_surface") if (s := root.find(tag)) is not None):
        mat_name = surf.attrib.get("name", mat_name)
        for inp in surf.findall("input"):
            if not (to_sock := surf_map.get(inp.attrib["name"])): continue
            if "output" in inp.attrib and inp.attrib["output"] in ng_outputs:
                links.append({"from_node": ng_outputs[inp.attrib["output"]], "from_socket": "Color", "to_node": "PrincipledBSDF", "to_socket": to_sock})
            elif "value" in inp.attrib: bsdf_in[to_sock] = _parse_mtlx_val(inp.attrib["value"], inp.attrib.get("type", "float"))
    nodes.extend([{"name": "PrincipledBSDF", "bl_idname": "ShaderNodeBsdfPrincipled", "properties": {}, "inputs": bsdf_in},
                  {"name": "MaterialOutput", "bl_idname": "ShaderNodeOutputMaterial", "properties": {}, "inputs": {}}])
    links.append({"from_node": "PrincipledBSDF", "from_socket": "BSDF", "to_node": "MaterialOutput", "to_socket": "Surface"})
    return {"schema": "blender.node_tree.v1", "license": "CC0-1.0", "material": mat_name, "nodes": nodes, "links": links}


def topo_sort(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate node support and DAG acyclicity, returning nodes in topological order."""
    nodes, links, by_name = graph.get("nodes", []), graph.get("links", []), {}
    for node in nodes:
        name, bl_id = node["name"], node["bl_idname"]
        if bl_id not in SUPPORTED_NODES: raise UnsupportedNodeError(f"Unsupported Blender node '{name}' ({bl_id})")
        if name in by_name: raise TranspileError(f"Duplicate node name: '{name}'")
        by_name[name] = node
    adj, indeg = {n["name"]: [] for n in nodes}, {n["name"]: 0 for n in nodes}
    for lk in links:
        u, v = lk["from_node"], lk["to_node"]
        if u not in by_name or v not in by_name: raise TranspileError(f"Link references unknown node: {u!r} -> {v!r}")
        if u == v: raise CycleError(f"Self-loop cycle detected on node '{u}'")
        adj[u].append(v); indeg[v] += 1
    q, ordered = deque(n["name"] for n in nodes if indeg[n["name"]] == 0), []
    while q:
        cur = q.popleft(); ordered.append(by_name[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0: q.append(nxt)
    if len(ordered) != len(nodes): raise CycleError(f"Cycle detected in shader DAG involving nodes: {', '.join(sorted(k for k, d in indeg.items() if d > 0))}")
    return ordered


def _emit_ramp(var: str, fac: str, elements: list[dict[str, Any]]) -> str:
    stops = sorted(elements, key=lambda e: float(e["position"])) or [{"position": 0.0, "color": [0, 0, 0]}, {"position": 1.0, "color": [1, 1, 1]}]
    while len(stops) < 3:
        stops.append(stops[-1])
    fn = "sn_color_ramp_3" if len(stops) == 3 else "sn_color_ramp_4"
    args = ", ".join(f"{_fmt_f(s['position'])}, {_fmt_v3(s['color'])}" for s in stops[:4])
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


def _wave_coord_expr(vec: str, wave_type: str, band_dir: str, phase: str) -> str:
    if wave_type == "RINGS":
        tbl = {"Y": f"float3(length({vec}.xz), {vec}.y, {vec}.z)", "Z": f"float3(length({vec}.xy), {vec}.z, {vec}.y)"}
        base = tbl.get(band_dir, f"float3(length({vec}.yz), {vec}.x, {vec}.z)")
    else:
        tbl = {"Y": f"float3({vec}.y, {vec}.x, {vec}.z)", "Z": f"float3({vec}.z, {vec}.x, {vec}.y)",
               "DIAGONAL": f"float3(({vec}.x + {vec}.y + {vec}.z) * 0.57735f, {vec}.y, {vec}.z)"}
        base = tbl.get(band_dir, vec)
    return base if phase in ("0.0f", "0f") else f"({base} + float3({phase} * 0.15915494f, 0.0f, 0.0f))"


def transpile_function_slang(graph: dict[str, Any], fn_name: str | None = None, use_pack_helper: bool = False) -> tuple[str, str]:
    """Transpile a validated node_tree graph into a Bob Slang function targeting shader_nodes.slang."""
    ordered = topo_sort(graph)
    mat_name = str(graph.get("material", "procedural_mat"))
    fn = _ident(fn_name or f"eval_mat_{mat_name}", prefix="")
    incoming = {(lk["to_node"], lk["to_socket"]): (lk["from_node"], lk["from_socket"]) for lk in graph.get("links", [])}
    has_bump = any(n["bl_idname"] == "ShaderNodeBump" for n in ordered)
    outputs: dict[tuple[str, str], tuple[str, str]] = {}
    grads: dict[tuple[str, str], str] = {}
    uv_nodes: set[tuple[str, str]] = set()
    uv_axes = ("float3(1.0f, 0.0f, 0.0f)", "float3(0.0f, 1.0f, 0.0f)")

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

    def get_grad(node: dict[str, Any], sock: str, aliases: tuple[str, ...] = ()) -> str:
        for cand in (sock, *aliases):
            if (node["name"], cand) in incoming:
                fn_node, fn_sock = incoming[(node["name"], cand)]
                return grads.get((fn_node, fn_sock), grads.get((fn_node, "*"), "float3(0.0f)"))
        return "float3(0.0f)"

    def is_uv_in(node: dict[str, Any], sock: str) -> bool:
        if (node["name"], sock) in incoming:
            fn_node, fn_sock = incoming[(node["name"], sock)]
            return (fn_node, fn_sock) in uv_nodes or (fn_node, "*") in uv_nodes
        return False

    lines = [
        f"// Source material: {mat_name} (License: {graph.get('license', 'CC0-1.0')})",
        f"public ShaderNodeOut {fn}(float3 p, float3 n_geom, float3 V = float3(0.0f, 0.0f, 1.0f), float fp = 0.0f, float scale = 1.0f, float weathering = 0.0f, float moisture = 0.0f, uint seed = 0u) {{",
    ]
    last_height, bsdf_out, bump_info = "0.5f", None, None
    for node in ordered:
        name, bl_id, props = node["name"], node["bl_idname"], node.get("properties", {})
        v = _ident(name)
        if bl_id == "ShaderNodeTexCoord":
            lines.append(f"    float3 {v}_obj = (p + float3(float(seed) * 1.37f, float(seed) * 2.13f, float(seed) * 0.79f)) * scale;")
            if any(lk["from_node"] == name and lk["from_socket"] == "UV" for lk in graph.get("links", [])):
                lines.extend([
                    f"    float3 {v}_an = abs(n_geom);",
                    f"    float2 {v}_uv2 = ({v}_an.z >= {v}_an.x && {v}_an.z >= {v}_an.y) ? {v}_obj.xy : ({v}_an.y >= {v}_an.x ? float2({v}_obj.x, {v}_obj.z) : float2({v}_obj.y, {v}_obj.z));",
                    f"    float3 {v}_uv = float3({v}_uv2.x, {v}_uv2.y, 0.0f);",
                    f"    float3 {v}_ut = ({v}_an.z >= {v}_an.x && {v}_an.z >= {v}_an.y) ? float3(1.0f, 0.0f, 0.0f) : ({v}_an.y >= {v}_an.x ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f));",
                    f"    float3 {v}_ub = ({v}_an.z >= {v}_an.x && {v}_an.z >= {v}_an.y) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);",
                ])
                uv_axes = (f"{v}_ut", f"{v}_ub")
                outputs[(name, "UV")] = (f"{v}_uv", "float3")
                uv_nodes.add((name, "UV"))
            else:
                outputs[(name, "UV")] = (f"float3({v}_obj.x, {v}_obj.y, 0.0f)", "float3")
            outputs[(name, "Object")] = outputs[(name, "Generated")] = outputs[(name, "*")] = (f"{v}_obj", "float3")
            outputs[(name, "Normal")] = ("n_geom", "float3")
        elif bl_id == "ShaderNodeMapping":
            lines.append(f"    float3 {v} = sn_mapping_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Location', 'float3', [0, 0, 0])}, {get_in(node, 'Rotation', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float3', [1, 1, 1])});")
            outputs[(name, "Vector")] = outputs[(name, "*")] = (v, "float3")
            if is_uv_in(node, "Vector"):
                uv_nodes.update({(name, "Vector"), (name, "*")})
        elif bl_id == "BobNodeDomainWarp":
            lines.append(f"    float3 {v} = sn_domain_warp_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float', 2.0)}, {get_in(node, 'Strength', 'float', 0.25)}, fp);")
            outputs[(name, "Vector")] = outputs[(name, "*")] = (v, "float3")
        elif bl_id == "ShaderNodeTexNoise":
            args = [get_in(node, "Vector", "float3", [0, 0, 0]), get_in(node, "Scale", "float", 5.0), get_in(node, "Detail", "float", 4.0),
                    get_in(node, "Roughness", "float", 0.5), get_in(node, "Distortion", "float", 0.0), "fp"]
            lines.append(f"    float4 {v} = sn_noise_3d_fp({', '.join(args)});")
            outputs[(name, "Fac")] = outputs[(name, "*")] = (f"{v}.x", "float")
            outputs[(name, "Color")], last_height = (f"float3({v}.x, {v}.x, {v}.x)", "float3"), f"{v}.x"
            grads[(name, "Fac")] = grads[(name, "*")] = f"({uv_axes[0]} * {v}.y + {uv_axes[1]} * {v}.z)" if is_uv_in(node, "Vector") else f"{v}.yzw"
        elif bl_id == "ShaderNodeTexVoronoi":
            feat = VORONOI_FEATURES.get(str(props.get("feature", "F1")), 0)
            lines.append(f"    float4 {v} = sn_voronoi_3d({get_in(node, 'Vector', 'float3', [0, 0, 0])}, {get_in(node, 'Scale', 'float', 5.0)}, {get_in(node, 'Randomness', 'float', 1.0)}, {feat});")
            outputs[(name, "Distance")] = outputs[(name, "Fac")] = outputs[(name, "*")] = (f"{v}.x", "float")
            outputs[(name, "Color")] = outputs[(name, "Position")] = (f"{v}.yzw", "float3")
            last_height = f"{v}.x"
        elif bl_id == "ShaderNodeTexWave":
            wvec = _wave_coord_expr(get_in(node, "Vector", "float3", [0, 0, 0]), str(props.get("wave_type", "BANDS")), str(props.get("bands_direction", "X")), get_in(node, "Phase Offset", "float", 0.0))
            lines.append(f"    float {v} = sn_wave_3d({wvec}, {get_in(node, 'Scale', 'float', 5.0)}, {get_in(node, 'Distortion', 'float', 0.0)}, {get_in(node, 'Detail', 'float', 2.0)}, {WAVE_PROFILES.get(str(props.get('wave_profile', 'SIN')), 0)});")
            outputs[(name, "Fac")] = outputs[(name, "*")] = (v, "float")
            outputs[(name, "Color")], last_height = (f"float3({v}, {v}, {v})", "float3"), v
        elif bl_id == "ShaderNodeTexBrick":
            c1, c2, mc = get_in(node, "Color1", "float3", [0.8, 0.3, 0.2]), get_in(node, "Color2", "float3", [0.4, 0.15, 0.1]), get_in(node, "Mortar", "float3", [0.15, 0.14, 0.13])
            vec, sc, ms, msm, bias, off = f"{get_in(node, 'Vector', 'float3', [0, 0, 0])}.xy", get_in(node, "Scale", "float", 5.0), get_in(node, "Mortar Size", "float", 0.02), get_in(node, "Mortar Smooth", "float", 0.1), get_in(node, "Bias", "float", 0.0), _fmt_f(props.get("offset", 0.5))
            msm_eff = f"({ms} * max({msm}, 0.05f))"
            lines.extend([
                f"    float3 {v} = sn_brick_2d({vec}, {sc}, {ms}, {msm_eff}, {bias}, {off});",
                f"    float3 {v}_col = sn_mix_color(sn_mix_color({c1}, {c2}, {v}.x, 0), {mc}, {v}.y, 0);",
                f"    float {v}_fac = 1.0f - {v}.y;",
            ])
            if has_bump:
                lines.extend([
                    f"    float {v}_nyq = saturate(1.0f - smoothstep(0.25f, 0.55f, fp * {sc}));",
                    f"    float {v}_eps = 0.004f / max({sc}, 1e-3f);",
                    f"    float3 {v}_g = float3(0.0f);",
                    f"    if ({v}_nyq > 1e-3f) {{ for (int _a = 0; _a < 2; ++_a) {{ float2 _dp = _a == 0 ? float2({v}_eps, 0.0f) : float2(0.0f, {v}_eps); {v}_g += (_a == 0 ? {uv_axes[0]} : {uv_axes[1]}) * (((1.0f - sn_brick_2d({vec} + _dp, {sc}, {ms}, {msm_eff}, {bias}, {off}).y) - {v}_fac) * ({v}_nyq / {v}_eps)); }} }}",
                ])
                grads[(name, "Fac")] = grads[(name, "*")] = f"{v}_g"
            outputs[(name, "Fac")], outputs[(name, "Color")] = (f"{v}_fac", "float"), (f"{v}_col", "float3")
            outputs[(name, "*")], last_height = (f"{v}_col", "float3"), f"{v}_fac"
        elif bl_id == "BobNodeSdfShape2D":
            lines.append(f"    float {v} = sn_sdf_shape_2d({get_in(node, 'Vector', 'float3', [0, 0, 0])}.xy, {int(props.get('shape', 0))}, {get_in(node, 'Radius', 'float', 0.35)}, {get_in(node, 'Bevel', 'float', 0.02)});")
            outputs[(name, "Distance")] = outputs[(name, "Fac")] = outputs[(name, "*")] = (v, "float")
        elif bl_id == "ShaderNodeValToRGB":
            lines.append(_emit_ramp(v, get_in(node, "Fac", "float", 0.5), props.get("color_ramp", {}).get("elements", [])))
            outputs[(name, "Color")] = outputs[(name, "*")] = (v, "float3")
            outputs[(name, "Alpha")] = ("1.0f", "float")
        elif bl_id == "ShaderNodeMapRange":
            fmin, fmax, tmin, tmax = get_in(node, "From Min", "float", 0.0), get_in(node, "From Max", "float", 1.0), get_in(node, "To Min", "float", 0.0), get_in(node, "To Max", "float", 1.0)
            lines.append(f"    float {v} = sn_map_range({get_in(node, 'Value', 'float', 0.5)}, {fmin}, {fmax}, {tmin}, {tmax}, {'true' if props.get('clamp', True) else 'false'});")
            outputs[(name, "Result")] = outputs[(name, "*")] = (v, "float")
            if (g_in := get_grad(node, "Value")) != "float3(0.0f)":
                grads[(name, "Result")] = grads[(name, "*")] = f"({g_in} * (({tmax} - {tmin}) / max(abs({fmax} - {fmin}), 1e-6f)))"
        elif bl_id == "ShaderNodeMath":
            op, a, b, c = str(props.get("operation", "ADD")), get_in(node, "Value", "float", 0.5), get_in(node, "Value_001", "float", 0.5, ("B",)), get_in(node, "Value_002", "float", 0.5, ("C",))
            lines.append(_emit_math(v, op, a, b, c, bool(props.get("use_clamp", False))))
            outputs[(name, "Value")] = outputs[(name, "*")] = (v, "float")
            ga, gb, gc = get_grad(node, "Value"), get_grad(node, "Value_001", ("B",)), get_grad(node, "Value_002", ("C",))
            g_map = {"ADD": f"({ga} + {gb})", "SUBTRACT": f"({ga} - {gb})", "MULTIPLY": f"({ga} * {b} + {a} * {gb})", "MULTIPLY_ADD": f"({ga} * {b} + {gc})"}
            if op in g_map:
                grads[(name, "Value")] = grads[(name, "*")] = g_map[op]
            elif ga != "float3(0.0f)":
                grads[(name, "Value")] = grads[(name, "*")] = ga
        elif bl_id in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            fac = get_in(node, "Factor", "float", 0.5, ("Fac",))
            if str(props.get("data_type", "RGBA")) == "FLOAT":
                lines.append(f"    float {v} = lerp({get_in(node, 'A', 'float', 0.0)}, {get_in(node, 'B', 'float', 1.0)}, saturate({fac}));")
                outputs[(name, "Result")] = outputs[(name, "*")] = (v, "float")
                ga, gb = get_grad(node, "A"), get_grad(node, "B")
                if ga != "float3(0.0f)" or gb != "float3(0.0f)":
                    grads[(name, "Result")] = grads[(name, "*")] = f"lerp({ga}, {gb}, saturate({fac}))"
            else:
                lines.append(f"    float3 {v} = sn_mix_color({get_in(node, 'A', 'float3', [0.5, 0.5, 0.5], ('Color1',))}, {get_in(node, 'B', 'float3', [0.5, 0.5, 0.5], ('Color2',))}, saturate({fac}), {BLEND_MODES.get(str(props.get('blend_type', 'MIX')), 0)});")
                outputs[(name, "Result")] = outputs[(name, "Color")] = outputs[(name, "*")] = (v, "float3")
        elif bl_id == "BobNodeHeightBlend":
            lines.append(f"    float {v} = sn_height_blend({get_in(node, 'Height1', 'float', 0.5)}, {get_in(node, 'Height2', 'float', 0.5)}, {get_in(node, 'Factor', 'float', 0.5)}, {get_in(node, 'Contrast', 'float', 0.2)});")
            outputs[(name, "Factor")] = outputs[(name, "*")] = (v, "float")
        elif bl_id == "ShaderNodeBump":
            ht, hg = get_in(node, "Height", "float", 0.5), get_grad(node, "Height")
            hg = f"(-({hg}))" if props.get("invert", False) else hg
            n_in = get_in(node, "Normal", "float3", [0, 0, 1]) if (name, "Normal") in incoming else "n_geom"
            b_str, b_dist = get_in(node, "Strength", "float", 1.0), get_in(node, "Distance", "float", 0.1)
            if use_pack_helper and n_in == "n_geom":
                bump_info = (hg, b_str, b_dist)
                outputs[(name, "Normal")] = outputs[(name, "*")] = ("n_geom", "float3")
            else:
                lines.append(f"    float3 {v} = sn_bump_3d({n_in}, V, {hg}, {b_str}, {b_dist});")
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
    if use_pack_helper:
        bg, bs, bd = bump_info if bump_info else ("float3(0.0f)", "0.0f", "0.0f")
        lines.extend([f"    return sn_cc0_pack({bsdf_out['albedo']}, {bsdf_out['normal']}, V, {bg}, {bs}, {bd}, {bsdf_out['roughness']}, {bsdf_out['metallic']}, {last_height}, weathering, moisture);", "}", ""])
    else:
        lines.extend([
            f"    float cavity = sn_slope_cavity_mask(n_geom, 1.0f - saturate({last_height}), 0.35f, 0.85f, 0.55f);",
            f"    float3 base_col = sn_mix_color({bsdf_out['albedo']}, float3(0.65f, 0.62f, 0.58f), saturate(weathering * cavity), 1) * lerp(1.0f, 0.62f, saturate(moisture));",
            f"    float rough = saturate({bsdf_out['roughness']} + weathering * 0.18f * cavity - moisture * 0.35f);",
            f"    return sn_principled_pack(max(base_col, float3(0.005f)), {bsdf_out['normal']}, clamp(rough, 0.04f, 0.99f), saturate({bsdf_out['metallic']}), saturate(1.0f - weathering * 0.35f * cavity), saturate({last_height}));",
            "}", "",
        ])
    return fn, "\n".join(lines)


def transpile_to_slang(graph: dict[str, Any], fn_name: str | None = None, module_name: str | None = None) -> str:
    """Transpile a validated node_tree graph into a standalone Bob Slang module."""
    fn, body = transpile_function_slang(graph, fn_name=fn_name)
    return f"// Auto-generated by tools/blend_to_slang.py (MIT License). Zero PNG textures.\nmodule {_ident(module_name or fn, prefix='')};\n\nimport shader_nodes;\n\n{body}"


def transpile_bundle_to_slang(entries: list[tuple[dict[str, Any], str | None, int | None]], module_name: str, dispatch_fn: str | None = None) -> str:
    """Transpile multiple node_tree graphs into one Bob Slang module with optional dispatcher."""
    parts = [
        f"// Auto-generated by tools/blend_to_slang.py (MIT License). Zero PNG textures.\nmodule {_ident(module_name, prefix='')};\n\nimport shader_nodes;\n",
        "static ShaderNodeOut sn_cc0_pack(float3 albedo, float3 n_geom, float3 V, float3 grad, float b_str, float b_dist, float rough_in, float metallic, float height, float weathering, float moisture) {\n"
        "    float3 nn = sn_bump_3d(n_geom, V, grad, b_str, b_dist);\n"
        "    float cav = sn_slope_cavity_mask(n_geom, 1.0f - saturate(height), 0.35f, 0.85f, 0.55f);\n"
        "    float3 col = sn_mix_color(albedo, float3(0.65f, 0.62f, 0.58f), saturate(weathering * cav), 1) * lerp(1.0f, 0.62f, saturate(moisture));\n"
        "    float r = saturate(rough_in + weathering * 0.18f * cav - moisture * 0.35f);\n"
        "    return sn_principled_pack(max(col, float3(0.005f)), nn, clamp(r, 0.04f, 0.99f), saturate(metallic), saturate(1.0f - weathering * 0.35f * cav), saturate(height));\n}\n",
    ]
    fns = []
    for idx, (graph, fn_name, kind_id) in enumerate(entries):
        fn, body = transpile_function_slang(graph, fn_name=fn_name, use_pack_helper=True)
        parts.append(body)
        fns.append((kind_id if kind_id is not None else idx, fn))
    if dispatch_fn:
        body_lines = [f"    if (kind == {k}u) return {f}(p, n_geom, V, fp, scale, weathering, moisture, seed);" for k, f in fns[:-1]]
        body_lines.append(f"    return {fns[-1][1]}(p, n_geom, V, fp, scale, weathering, moisture, seed);")
        parts.append(f"public ShaderNodeOut {_ident(dispatch_fn, prefix='')}(uint kind, float3 p, float3 n_geom, float3 V, float fp, float scale, float weathering, float moisture, uint seed) {{\n" + "\n".join(body_lines) + "\n}\n")
    return "\n".join(parts)


def emit_mtlx(graph: dict[str, Any], material_name: str | None = None) -> str:
    """Emit a Reality Composer Pro compatible MaterialX 1.38 XML skeleton."""
    ordered = topo_sort(graph)
    mat = _ident(material_name or str(graph.get("material", "Material")), prefix="")
    root = ET.Element("materialx", {"version": "1.38", "colorspace": "lin_rec709"})
    ng_name = f"NG_{mat}"
    ng, incoming = ET.SubElement(root, "nodegraph", {"name": ng_name}), {(lk["to_node"], lk["to_socket"]): lk["from_node"] for lk in graph.get("links", [])}
    bsdf_node, emitted = None, {}
    for node in ordered:
        name, bl_id = node["name"], node["bl_idname"]
        n_id, in_map = _ident(name, prefix="mtlx_"), _normalize_inputs(node.get("inputs", {}))
        if bl_id in ("ShaderNodeTexNoise", "ShaderNodeTexWave", "ShaderNodeTexBrick"):
            ET.SubElement(ET.SubElement(ng, "noise3d", {"name": n_id, "type": "float"}), "input", {"name": "amplitude", "type": "float", "value": "1.0"})
        elif bl_id == "ShaderNodeTexVoronoi":
            ET.SubElement(ET.SubElement(ng, "worleynoise3d", {"name": n_id, "type": "float"}), "input", {"name": "jitter", "type": "float", "value": str(in_map.get("Randomness", 1.0))})
        elif bl_id == "ShaderNodeMapRange":
            el = ET.SubElement(ng, "remap", {"name": n_id, "type": "float"})
            for k, mk in (("From Min", "inlow"), ("From Max", "inhigh"), ("To Min", "outlow"), ("To Max", "outhigh")):
                if k in in_map: ET.SubElement(el, "input", {"name": mk, "type": "float", "value": str(in_map[k])})
            if (name, "Value") in incoming and incoming[(name, "Value")] in emitted: ET.SubElement(el, "input", {"name": "in", "type": "float", "nodename": emitted[incoming[(name, "Value")]]})
        elif bl_id == "ShaderNodeValToRGB":
            elems = node.get("properties", {}).get("color_ramp", {}).get("elements", [])
            c0, c1 = (elems[0]["color"][:3], elems[-1]["color"][:3]) if elems else ([0.2, 0.2, 0.2], [0.8, 0.8, 0.8])
            el = ET.SubElement(ng, "mix", {"name": n_id, "type": "color3"})
            ET.SubElement(el, "input", {"name": "bg", "type": "color3", "value": ", ".join(map(str, c0))})
            ET.SubElement(el, "input", {"name": "fg", "type": "color3", "value": ", ".join(map(str, c1))})
            if (name, "Fac") in incoming and incoming[(name, "Fac")] in emitted: ET.SubElement(el, "input", {"name": "mix", "type": "float", "nodename": emitted[incoming[(name, "Fac")]]})
        elif bl_id in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            ET.SubElement(ng, "mix", {"name": n_id, "type": "color3" if node.get("properties", {}).get("data_type", "RGBA") != "FLOAT" else "float"})
        elif bl_id == "ShaderNodeBump":
            el = ET.SubElement(ng, "bump", {"name": n_id, "type": "vector3"})
            ET.SubElement(el, "input", {"name": "scale", "type": "float", "value": str(in_map.get("Strength", 1.0))})
            if (name, "Height") in incoming and incoming[(name, "Height")] in emitted: ET.SubElement(el, "input", {"name": "height", "type": "float", "nodename": emitted[incoming[(name, "Height")]]})
        elif bl_id == "ShaderNodeBsdfPrincipled":
            bsdf_node = node
            continue
        else:
            continue
        emitted[name] = n_id
    surf = ET.SubElement(root, "UsdPreviewSurface", {"name": f"SR_{mat}", "type": "surfaceshader"})
    if bsdf_node is not None:
        bname, in_map = bsdf_node["name"], _normalize_inputs(bsdf_node.get("inputs", {}))
        for b_sock, m_inp, m_typ, default in (("Base Color", "diffuseColor", "color3", "0.5, 0.5, 0.5"), ("Roughness", "roughness", "float", "0.5"), ("Metallic", "metallic", "float", "0.0"), ("Normal", "normal", "vector3", "0.0, 0.0, 1.0")):
            if (bname, b_sock) in incoming and incoming[(bname, b_sock)] in emitted:
                ET.SubElement(ng, "output", {"name": f"out_{m_inp}", "type": m_typ, "nodename": emitted[incoming[(bname, b_sock)]]})
                ET.SubElement(surf, "input", {"name": m_inp, "type": m_typ, "nodegraph": ng_name, "output": f"out_{m_inp}"})
            else:
                dv = in_map.get(b_sock)
                ET.SubElement(surf, "input", {"name": m_inp, "type": m_typ, "value": ", ".join(map(str, dv[:3])) if isinstance(dv, list) else (str(dv) if dv is not None else default)})
    ET.SubElement(ET.SubElement(root, "surfacematerial", {"name": mat, "type": "material"}), "input", {"name": "surfaceshader", "type": "surfaceshader", "nodename": f"SR_{mat}"})
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description="Transpile Blender/MaterialX procedural graphs to Bob Slang.")
    for fl, kw in (("--in", {"dest": "in_paths", "action": "append", "type": Path}), ("--material", {}), ("--out", {"dest": "out_path", "type": Path}),
                   ("--fn", {"dest": "fn_names", "action": "append"}), ("--kind", {"dest": "kind_ids", "action": "append", "type": int}),
                   ("--dispatch", {"dest": "dispatch_fn"}), ("--module", {"dest": "module_name"}),
                   ("--emit-mtlx", {"dest": "mtlx_path", "type": Path}), ("--dump-json", {"dest": "json_path", "type": Path})):
        p.add_argument(fl, **kw)
    args = p.parse_args(raw[raw.index("--") + 1:] if "--" in raw else raw)
    in_paths, fn_names, kind_ids = args.in_paths or [], args.fn_names or [], args.kind_ids or []
    load_g = lambda pt: load_from_mtlx(pt) if pt.suffix.lower() == ".mtlx" else load_from_json(pt)
    if len(in_paths) > 1:
        entries = [(load_g(pt), fn_names[i] if i < len(fn_names) else None, kind_ids[i] if i < len(kind_ids) else None) for i, pt in enumerate(in_paths)]
        slang_src, graph = transpile_bundle_to_slang(entries, args.module_name or (args.out_path.stem if args.out_path else "cc0_materials"), args.dispatch_fn), entries[0][0]
    else:
        graph = load_g(in_paths[0]) if in_paths else load_from_bpy(args.material)
        if args.json_path: args.json_path.parent.mkdir(parents=True, exist_ok=True); args.json_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        slang_src = transpile_to_slang(graph, fn_names[0] if fn_names else None, args.module_name or (args.out_path.stem if args.out_path else None))
    if args.out_path: args.out_path.parent.mkdir(parents=True, exist_ok=True); args.out_path.write_text(slang_src, encoding="utf-8")
    else: sys.stdout.write(slang_src)
    if args.mtlx_path: args.mtlx_path.parent.mkdir(parents=True, exist_ok=True); args.mtlx_path.write_text(emit_mtlx(graph, material_name=args.material), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
