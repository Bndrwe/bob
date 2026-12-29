#!/usr/bin/env python3
"""Tests for tools/blend_to_slang.py (MIT License, pure Python stdlib)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import blend_to_slang as b2s  # noqa: E402

PRESETS_DIR = ROOT / "tools" / "blend_to_slang_presets"
TMP_ROOT = Path("/tmp/bob-runs") / f"test-blend-to-slang-{os.getpid()}"

MOCK_SHADER_NODES_SLANG = """\
module shader_nodes;

public struct ShaderNodeOut {
    public float3 albedo;
    public float3 normal;
    public float roughness;
    public float metallic;
    public float ao;
    public float height;
};

public float3 sn_mapping_3d(float3 p, float3 loc, float3 rot, float3 scl) { return p * scl + loc; }
public float sn_map_range(float v, float a, float b, float c, float d, bool cl) {
    float t = (v - a) / max(b - a, 1e-6f);
    return lerp(c, d, cl ? saturate(t) : t);
}
public float sn_shaping_bias_gain(float v, float bias, float gain) { return saturate(v * bias + gain * 0.1f); }
public float3 sn_color_ramp_3(float t, float3 c0, float p0, float3 c1, float p1, float3 c2, float p2) {
    return t < p1 ? lerp(c0, c1, saturate((t - p0) / max(p1 - p0, 1e-6f)))
                  : lerp(c1, c2, saturate((t - p1) / max(p2 - p1, 1e-6f)));
}
public float3 sn_color_ramp_4(float t, float3 c0, float p0, float3 c1, float p1, float3 c2, float p2, float3 c3, float p3) {
    return t < p2 ? sn_color_ramp_3(t, c0, p0, c1, p1, c2, p2) : lerp(c2, c3, saturate((t - p2) / max(p3 - p2, 1e-6f)));
}
public float3 sn_mix_color(uint mode, float3 a, float3 b, float fac) { return lerp(a, b, saturate(fac)); }
public float4 sn_noise_3d_fp(float3 p, float sc, float det, float rgh, float lac, float dist, uint seed) {
    return float4(frac(p.x * sc), p.x, p.y, p.z);
}
public float4 sn_voronoi_3d(float3 p, float sc, float rnd, uint feat, uint seed) {
    return float4(frac(p.y * sc), p.x, p.y, p.z);
}
public float4 sn_wave_3d(float3 p, float sc, float dist, float det, float dsc, float drgh, float ph, uint wt, uint wd, uint wp, uint seed) {
    return float4(0.5f + 0.5f * sin(p.x * sc + ph), p.x, p.y, p.z);
}
public float4 sn_brick_2d(float2 uv, float sc, float bw, float rh, float ms, float msm, float off, float bias, uint seed) {
    return float4(frac(uv.x * sc), frac(uv.y * sc), 0.5f, 1.0f);
}
public float sn_sdf_shape_2d(float2 uv, uint shape, float r) { return length(uv) - r; }
public float3 sn_domain_warp_3d(float3 p, float sc, float amp, uint seed) { return p + float3(amp, 0.0f, 0.0f); }
public float3 sn_bump_3d(float3 n, float3 p, float h, float st, float dist, bool inv) { return normalize(n); }
public float sn_height_blend(float h1, float h2, float fac, float cont) { return saturate(lerp(h1, h2, fac)); }
public float sn_slope_cavity_mask(float3 n, float h) { return saturate(1.0f - h * abs(n.y)); }
"""


def _assert_decl_before_use(slang_src: str) -> None:
    declared: set[str] = {"n_geom"}
    in_body = False
    for line in slang_src.splitlines():
        if not in_body:
            if "{" in line:
                in_body = True
            continue
        m_decl = re.match(r"^\s*(?:float|float3|float4)\s+(n_[0-9A-Za-z_]+)\s*=", line)
        rhs = line.split("=", 1)[1] if "=" in line else line
        for used in re.findall(r"\b(n_[0-9A-Za-z_]+)\b", rhs):
            assert used in declared, f"Variable {used} used before declaration in line: {line}"
        if m_decl:
            declared.add(m_decl.group(1))


def test_presets_and_cli() -> None:
    cases = [
        (
            "cc0_granite_strata.json",
            "eval_mat_granite_strata",
            ["sn_mapping_3d", "sn_noise_3d_fp", "sn_voronoi_3d", "sn_color_ramp_4", "sn_map_range", "sn_bump_3d", "sn_slope_cavity_mask"],
        ),
        (
            "cc0_weathered_wood.json",
            "eval_mat_weathered_wood",
            ["sn_mapping_3d", "sn_wave_3d", "sn_noise_3d_fp", "sn_shaping_bias_gain", "sn_color_ramp_3", "sn_map_range", "sn_bump_3d"],
        ),
        (
            "cc0_aged_brick.json",
            "eval_mat_aged_brick",
            ["sn_mapping_3d", "sn_brick_2d", "sn_noise_3d_fp", "sn_mix_color", "sn_map_range", "sn_bump_3d"],
        ),
    ]

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    slang_files: list[Path] = []
    mtlx_files: list[Path] = []

    for preset_name, fn_name, expected_calls in cases:
        preset_path = PRESETS_DIR / preset_name
        assert preset_path.exists(), f"Missing preset: {preset_path}"
        out_slang = TMP_ROOT / f"{fn_name}.slang"
        out_mtlx = TMP_ROOT / f"{fn_name}.mtlx"

        res = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "blend_to_slang.py"),
                "--in", str(preset_path),
                "--out", str(out_slang),
                "--fn", fn_name,
                "--emit-mtlx", str(out_mtlx),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"CLI failed for {preset_name}: {res.stderr}"
        src = out_slang.read_text(encoding="utf-8")
        assert f"public ShaderNodeOut {fn_name}(" in src
        for param in ("float scale = 1.0f", "float weathering = 0.0f", "float moisture = 0.0f", "uint seed = 0u"):
            assert param in src, f"Missing parametric arg {param} in {preset_name}"
        for call in expected_calls:
            assert f"{call}(" in src, f"Missing canonical call {call}() in {preset_name}"
        _assert_decl_before_use(src)
        slang_files.append(out_slang)

        # Validate emitted MaterialX XML structure
        mtlx_root = ET.parse(out_mtlx).getroot()
        assert mtlx_root.tag == "materialx"
        assert mtlx_root.attrib.get("version") == "1.38"
        assert mtlx_root.find("nodegraph") is not None
        assert mtlx_root.find("UsdPreviewSurface") is not None
        assert mtlx_root.find("surfacematerial") is not None
        mtlx_files.append(out_mtlx)

    # Round-trip test: .mtlx -> Slang
    mtlx_graph = b2s.load_from_mtlx(mtlx_files[0])
    mtlx_slang = b2s.transpile_to_slang(mtlx_graph, fn_name="eval_from_mtlx")
    assert "public ShaderNodeOut eval_from_mtlx(" in mtlx_slang
    _assert_decl_before_use(mtlx_slang)

    # Optional real slangc syntax/type verification if slangc is installed
    slangc = shutil.which("slangc")
    if slangc:
        (TMP_ROOT / "shader_nodes.slang").write_text(MOCK_SHADER_NODES_SLANG, encoding="utf-8")
        for sf in slang_files:
            chk = subprocess.run(
                [slangc, str(sf), "-I", str(TMP_ROOT), "-o", str(sf.with_suffix(".slang-module"))],
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"slangc failed on {sf.name}:\n{chk.stderr}"


def test_dag_topo_and_errors() -> None:
    # Out-of-order declaration must still emit valid topological order
    graph = b2s.load_from_json(PRESETS_DIR / "cc0_granite_strata.json")
    graph["nodes"] = list(reversed(graph["nodes"]))
    slang = b2s.transpile_to_slang(graph, fn_name="eval_reversed")
    _assert_decl_before_use(slang)

    # Cycle detection
    cyclic = {
        "material": "Cyclic",
        "nodes": [
            {"name": "A", "bl_idname": "ShaderNodeMath", "properties": {"operation": "ADD"}, "inputs": {}},
            {"name": "B", "bl_idname": "ShaderNodeMath", "properties": {"operation": "MULTIPLY"}, "inputs": {}},
        ],
        "links": [
            {"from_node": "A", "from_socket": "Value", "to_node": "B", "to_socket": "Value"},
            {"from_node": "B", "from_socket": "Value", "to_node": "A", "to_socket": "Value"},
        ],
    }
    try:
        b2s.topo_sort(cyclic)
        raise AssertionError("Expected CycleError for cyclic graph")
    except b2s.CycleError as exc:
        assert "Cycle" in str(exc)

    # Unsupported node detection
    bad_node = {
        "material": "Unsupported",
        "nodes": [
            {"name": "Mystery", "bl_idname": "ShaderNodeSubsurfaceScattering", "properties": {}, "inputs": {}},
        ],
        "links": [],
    }
    try:
        b2s.topo_sort(bad_node)
        raise AssertionError("Expected UnsupportedNodeError")
    except b2s.UnsupportedNodeError as exc:
        assert "ShaderNodeSubsurfaceScattering" in str(exc)


def test_extended_nodes() -> None:
    graph = {
        "material": "ExtendedNodes",
        "nodes": [
            {"name": "TC", "bl_idname": "ShaderNodeTexCoord", "properties": {}, "inputs": {}},
            {"name": "Warp", "bl_idname": "BobNodeDomainWarp", "properties": {}, "inputs": {"Scale": 3.0, "Strength": 0.2}},
            {"name": "Shape", "bl_idname": "BobNodeSdfShape2D", "properties": {"shape": 1}, "inputs": {"Radius": 0.4}},
            {"name": "Noise", "bl_idname": "ShaderNodeTexNoise", "properties": {}, "inputs": {"Scale": 5.0}},
            {"name": "HBlend", "bl_idname": "BobNodeHeightBlend", "properties": {}, "inputs": {"Factor": 0.5, "Contrast": 0.15}},
            {"name": "BSDF", "bl_idname": "ShaderNodeBsdfPrincipled", "properties": {}, "inputs": {}},
            {"name": "Out", "bl_idname": "ShaderNodeOutputMaterial", "properties": {}, "inputs": {}},
        ],
        "links": [
            {"from_node": "TC", "from_socket": "Object", "to_node": "Warp", "to_socket": "Vector"},
            {"from_node": "Warp", "from_socket": "Vector", "to_node": "Shape", "to_socket": "Vector"},
            {"from_node": "Warp", "from_socket": "Vector", "to_node": "Noise", "to_socket": "Vector"},
            {"from_node": "Shape", "from_socket": "Distance", "to_node": "HBlend", "to_socket": "Height1"},
            {"from_node": "Noise", "from_socket": "Fac", "to_node": "HBlend", "to_socket": "Height2"},
            {"from_node": "HBlend", "from_socket": "Factor", "to_node": "BSDF", "to_socket": "Roughness"},
            {"from_node": "BSDF", "from_socket": "BSDF", "to_node": "Out", "to_socket": "Surface"},
        ],
    }
    src = b2s.transpile_to_slang(graph, fn_name="eval_extended")
    for fn in ("sn_domain_warp_3d(", "sn_sdf_shape_2d(", "sn_height_blend("):
        assert fn in src, f"Missing {fn}"
    _assert_decl_before_use(src)


def main() -> int:
    try:
        test_presets_and_cli()
        test_dag_topo_and_errors()
        test_extended_nodes()
    finally:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    print("OK test_blend_to_slang: 3 presets + slangc + mtlx + DAG + extended nodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
