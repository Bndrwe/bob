#!/usr/bin/env python3
"""Bob Dense Closed-Canopy Forest AAA PoC — Slang Cross-API Compiler, Metal Host Runner,
JPEG Exporter (<= 150 KB), and VPS Visual Gate CLI.
License: MIT / Apache-2.0. Zero external Python dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

FOREST_DIR = Path(__file__).resolve().parent
SURFACE_DIR = FOREST_DIR.parent
ARENA_DIR = SURFACE_DIR / "arena"
MAT_DIR = SURFACE_DIR / "materials"
CACHE_DIR = Path.home() / ".cache" / "bob-forest-bench"
HOST_BIN = CACHE_DIR / "forest_host"
HOST_HASH_FILE = CACHE_DIR / "forest_host.sha256"
HOST_SRC = FOREST_DIR / "forest_host.mm"
MATH_HDR = FOREST_DIR / "forest_math.hpp"
MESH_HDR = FOREST_DIR / "forest_mesh.hpp"


def _slangc() -> str:
    return shutil.which("slangc") or str(Path.home() / ".local/bin/slangc")


def compile_slang_and_metallibs(build_dir: Path, verify_cross_api: bool = True) -> dict[str, Any]:
    build_dir.mkdir(parents=True, exist_ok=True)
    sc = _slangc()
    inc = ["-I", str(SURFACE_DIR), "-I", str(MAT_DIR), "-I", str(FOREST_DIR)]
    mods = ["forest_bake", "forest_render"]
    libs: dict[str, Path] = {}
    cmds: list[list[str]] = []

    for m in mods:
        sl = FOREST_DIR / f"{m}.slang"
        mt, air, lib = build_dir / f"{m}.metal", build_dir / f"{m}.air", build_dir / f"{m}.metallib"
        libs[m] = lib
        cmds += [
            [sc, str(sl), *inc, "-target", "metal", "-o", str(mt)],
            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(mt), "-o", str(air)],
            ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
        ]
        if verify_cross_api:
            cmds.append([sc, str(sl), *inc, "-target", "spirv", "-o", str(build_dir / f"{m}.spv")])

    hlsl_entries = [
        ("forest_bake", "cs_bake_bark_atlas", "compute"),
        ("forest_bake", "cs_bake_floor_atlas", "compute"),
        ("forest_bake", "cs_bake_leaf_atlas", "compute"),
        ("forest_render", "vs_sky", "vertex"),
        ("forest_render", "fs_sky", "fragment"),
        ("forest_render", "vs_ground", "vertex"),
        ("forest_render", "fs_ground", "fragment"),
        ("forest_render", "vs_trunk_shadow", "vertex"),
        ("forest_render", "vs_canopy_shadow", "vertex"),
        ("forest_render", "fs_canopy_shadow", "fragment"),
        ("forest_render", "vs_tree", "vertex"),
        ("forest_render", "fs_trunk", "fragment"),
        ("forest_render", "fs_canopy", "fragment"),
    ]
    if verify_cross_api:
        for m, entry, stage in hlsl_entries:
            cmds.append([
                sc, str(FOREST_DIR / f"{m}.slang"), *inc,
                "-target", "hlsl", "-entry", entry, "-stage", stage,
                "-o", str(build_dir / f"{m}_{entry}.hlsl"),
            ])

    for cmd in cmds:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Shader build failed ({' '.join(cmd)}):\n{r.stderr}\n{r.stdout}")

    return {
        "bake_lib": libs["forest_bake"],
        "render_lib": libs["forest_render"],
        "cross_api_status": {
            "metal_msl": "OK (0 errors)",
            "vulkan_spirv": "OK (0 errors)" if verify_cross_api else "skipped",
            "dx12_hlsl": f"OK ({len(hlsl_entries)} entrypoints, 0 errors)" if verify_cross_api else "skipped",
        },
    }


def ensure_forest_host() -> bool:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(HOST_SRC.read_bytes())
    for hdr in (MATH_HDR, MESH_HDR, ARENA_DIR / "arena_image.hpp"):
        if hdr.is_file():
            h.update(hdr.read_bytes())
    want = h.hexdigest()
    if HOST_BIN.is_file() and HOST_HASH_FILE.is_file() and HOST_HASH_FILE.read_text(encoding="utf-8").strip() == want:
        return False
    tmp = CACHE_DIR / f"forest_host.tmp.{os.getpid()}"
    cmd = [
        "clang++", "-std=c++23", "-ObjC++", "-O2", "-Wall", "-Wextra",
        "-I", str(ARENA_DIR), "-I", str(FOREST_DIR), str(HOST_SRC),
        "-framework", "Metal", "-framework", "Foundation",
        "-framework", "CoreGraphics", "-framework", "ImageIO",
        "-framework", "UniformTypeIdentifiers",
        "-o", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to compile Metal forest_host:\n{r.stderr}")
    tmp.replace(HOST_BIN)
    HOST_HASH_FILE.write_text(want + "\n", encoding="utf-8")
    return True


def export_jpeg_under_limit(png_path: Path, jpg_path: Path, max_kb: int = 150) -> int:
    for q in (82, 74, 66, 58, 50, 42, 34):
        r = subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", str(q), str(png_path), "--out", str(jpg_path)],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and jpg_path.is_file() and jpg_path.stat().st_size <= max_kb * 1024:
            return jpg_path.stat().st_size
    for q in (64, 52, 42, 32):
        subprocess.run(
            ["sips", "-Z", "1280", "-s", "format", "jpeg", "-s", "formatOptions", str(q), str(png_path), "--out", str(jpg_path)],
            capture_output=True, text=True, check=True,
        )
        if jpg_path.stat().st_size <= max_kb * 1024:
            return jpg_path.stat().st_size
    return jpg_path.stat().st_size


def run_vps_judge(image_path: Path, prompt: str, domain: str = "material_pbr") -> dict[str, Any]:
    vps_bin = Path.home() / ".local" / "bin" / "vps-visual-judge"
    if not vps_bin.is_file():
        return {"available": False}
    cmd = [
        str(vps_bin), "--image", str(image_path),
        "--domain", domain, "--deep", "auto",
        "--prompt", prompt, "--json",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not r.stdout.strip():
        return {"available": True, "exit_code": r.returncode, "pass": False, "stderr": r.stderr.strip()}
    try:
        data = json.loads(r.stdout)
        return {
            "available": True,
            "exit_code": r.returncode,
            "pass": (r.returncode == 0 and int(data.get("hard_gate_exit_code", r.returncode)) == 0),
            "composite_0_10": data.get("composite_0_10"),
            "verdict": data.get("verdict"),
            "blocking_reasons": data.get("blocking_reasons") or data.get("deterministic", {}).get("flags") or [],
            "scores": data.get("scores"),
            "summary": data.get("vlm_critic") or data.get("summary"),
        }
    except json.JSONDecodeError:
        return {"available": True, "exit_code": r.returncode, "pass": r.returncode == 0, "raw": r.stdout[:300]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob Dense Closed-Canopy Forest AAA PoC Bench & Visual Gate")
    ap.add_argument("--out", type=Path, default=Path("/tmp/bob-runs/forest-poc"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cross-api", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--run-vps", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    t_cmp = time.perf_counter()
    shader_info = compile_slang_and_metallibs(args.out / "build", verify_cross_api=not args.skip_cross_api)
    compile_s = time.perf_counter() - t_cmp
    if args.compile_only:
        print(json.dumps({"compile_time_s": round(compile_s, 3), "cross_api": shader_info["cross_api_status"]}, indent=2))
        return 0

    host_rebuilt = ensure_forest_host()
    r_host = subprocess.run(
        [
            str(HOST_BIN),
            "--bake-lib", str(shader_info["bake_lib"]),
            "--render-lib", str(shader_info["render_lib"]),
            "--out", str(args.out),
            "--seed", str(args.seed),
        ],
        capture_output=True, text=True,
    )
    if r_host.returncode != 0:
        raise RuntimeError(f"forest_host failed:\n{r_host.stderr}\n{r_host.stdout}")

    metrics = json.loads((args.out / "forest_metrics.json").read_text(encoding="utf-8"))
    shot_names = ["forest_interior", "forest_closeup", "forest_overview"]
    shots: dict[str, dict[str, Any]] = {}
    for name in shot_names:
        png = args.out / f"{name}.png"
        jpg = args.out / f"{name}.jpg"
        jpg_bytes = export_jpeg_under_limit(png, jpg, max_kb=150)
        shots[name] = {"png": str(png.resolve()), "jpg": str(jpg.resolve()), "jpg_kb": round(jpg_bytes / 1024.0, 1)}

    vps: dict[str, Any] = {}
    if args.run_vps:
        prompts = {
            "forest_interior": "Photorealistic AAA dense closed-canopy temperate forest interior at eye level looking down a sunlit mossy leaf-litter glade with rich dappled sunlight shadows, foreground gnarled oak trunk with organic buttress roots buried in soil, 3D layered curved oak foliage canopy, conical pines, understory shrubs, and soft golden-afternoon aerial perspective",
            "forest_closeup": "Photorealistic macro close-up of mature gnarled oak tree bark with deep vertical fissures and crisp micro-fibers, thick organic buttress roots blending smoothly into autumn leaf-litter forest floor with dark contact ambient occlusion, and backlit translucent 3D curved oak leaf clusters overhead",
            "forest_overview": "Photorealistic elevated 3/4 aerial overview of a dense closed-canopy temperate forest with 260 varied spreading oak trees, true conical pines with single straight central trunks and tiered branch whorls, undulating leaf-litter terrain, sunlit dappled glade, and smooth depth aerial perspective",
        }
        for name, prompt in prompts.items():
            vps[name] = run_vps_judge(Path(shots[name]["png"]), prompt, domain="material_pbr")

    out = {
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "compile_time_s": round(compile_s, 3),
        "host_rebuilt": host_rebuilt,
        "cross_api": shader_info["cross_api_status"],
        "metrics": metrics,
        "shots": shots,
        "vps": vps,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
