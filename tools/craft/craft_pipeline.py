#!/usr/bin/env python3
"""Closed-loop Prompt/Brief/Art/Heightmap -> 3D AAA craft pipeline for Bob (MIT, stdlib only)."""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("arch", "prop", "furniture")
TRI_LIMITS = {"prop": 15000, "furniture": 25000, "arch": 80000}


def resolve_bob(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if os.environ.get("BOB"):
        return Path(os.environ["BOB"]).resolve()
    for rel in ("target/bob-metal", "target/bob.exe", "target/bob", "target/release/bob"):
        if (REPO_ROOT / rel).is_file():
            return REPO_ROOT / rel
    return REPO_ROOT / "target/bob-metal"


def _sanitize_weights(weights: str) -> str:
    w = weights.replace("\\", "/").strip()
    if w and (w.startswith("/") or ".." in w.split("/") or ":" in w or "\x00" in w or not w.endswith(".nedo")):
        raise ValueError(f"unsafe weights path: {weights!r}")
    return w


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def read_png(path: Path) -> tuple[int, int, list[list[float]], list[list[float]]]:
    """Pure-stdlib PNG reader (zlib+struct). Returns (w, h, luma[y][x], alpha[y][x]) in 0..1."""
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: invalid PNG signature")
    pos, w, h, depth, ctype, interlace, pal, idat = 8, 0, 0, 8, 0, 0, [], bytearray()
    while pos + 8 <= len(raw):
        ln, tag = struct.unpack_from(">I4s", raw, pos)
        chunk, pos = raw[pos + 8 : pos + 8 + ln], pos + 12 + ln
        if tag == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"PLTE":
            pal = [(chunk[i], chunk[i + 1], chunk[i + 2]) for i in range(0, len(chunk) - 2, 3)]
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ctype)
    if interlace != 0 or depth not in (8, 16) or ch is None or w <= 0 or h <= 0:
        raise ValueError(f"{path}: unsupported PNG (w={w}, h={h}, depth={depth}, ctype={ctype})")
    bpc, bpp, data = depth // 8, ch * (depth // 8), zlib.decompress(bytes(idat))
    stride, prev, luma, alpha, idx = w * bpp, bytearray(w * bpp), [], [], 0
    for _ in range(h):
        flt, row, idx = data[idx], bytearray(data[idx + 1 : idx + 1 + stride]), idx + 1 + stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                row[i] = (row[i] + (((row[i - bpp] if i >= bpp else 0) + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                row[i] = (row[i] + _paeth(row[i - bpp] if i >= bpp else 0, prev[i], prev[i - bpp] if i >= bpp else 0)) & 0xFF
        prev, lr, ar = row, [], []
        for x in range(w):
            o = x * bpp
            if ctype in (0, 4):
                lv, av = row[o] / 255.0, (row[o + bpc] / 255.0 if ctype == 4 else 1.0)
            else:
                r, g, b = pal[row[o]] if (ctype == 3 and row[o] < len(pal)) else (row[o], row[o + bpc], row[o + 2 * bpc])
                lv, av = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0, (row[o + 3 * bpc] / 255.0 if ctype == 6 else 1.0)
            lr.append(lv)
            ar.append(av)
        luma.append(lr)
        alpha.append(ar)
    return w, h, luma, alpha


def sample_heightmap(path: Path, nx: int = 12, ny: int = 12) -> list[list[float]]:
    w, h, luma, _ = read_png(path)
    out = []
    for iy in range(ny):
        y0, y1 = int(iy * h / ny), max(int((iy + 1) * h / ny), int(iy * h / ny) + 1)
        row = []
        for ix in range(nx):
            x0, x1 = int(ix * w / nx), max(int((ix + 1) * w / nx), int(ix * w / nx) + 1)
            vs = [luma[min(y, h - 1)][min(x, w - 1)] for y in range(y0, y1) for x in range(x0, x1)]
            row.append(round(sum(vs) / max(len(vs), 1), 2))
        out.append(row)
    return out


def sample_silhouette(path: Path, bands: int = 10) -> list[tuple[float, float, float]]:
    w, h, luma, alpha = read_png(path)
    corners = ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))
    use_alpha, bg = min(alpha[y][x] for x, y in corners) < 0.5, sum(luma[y][x] for x, y in corners) / 4.0
    prof = []
    for bi in range(bands):
        y = max(0, min(h - 1, h - 1 - int((bi + 0.5) * h / bands)))
        xs = [x for x in range(w) if (alpha[y][x] > 0.4 if use_alpha else abs(luma[y][x] - bg) > 0.12)]
        cx = (((xs[0] + xs[-1]) * 0.5) / max(w - 1, 1) - 0.5) if xs else 0.0
        hw = max((xs[-1] - xs[0]) / max(w - 1, 1) * 0.5, 0.08) if xs else (0.24 - 0.08 * abs(bi / max(bands - 1, 1) - 0.45))
        prof.append((round(bi / max(bands - 1, 1), 3), round(cx, 3), round(hw, 3)))
    return prof


def infer_domain(prompt: str, explicit: str | None) -> str:
    if explicit in DOMAINS:
        return explicit
    p = prompt.lower()
    if any(k in p for k in ("arch", "pavilion", "pavilh", "house", "casa", "building", "edif", "temple", "facade", "fachada", "tower", "torre", "castle", "cottage")):
        return "arch"
    if any(k in p for k in ("chair", "cadeira", "table", "mesa", "desk", "bench", "banco", "cabinet", "shelf", "furniture", "movel", "móvel")):
        return "furniture"
    return "prop"


def _tail(cam: str, look: str, fov: int = 36) -> str:
    return f'world(physical=2.0, sun=(-0.55, -0.7, 0.85), strength=1.0)\ncamera({cam}, {look}, fov={fov})\nrender(size=(320, 240), spp=8)\n'


def emit_recipe(prompt: str, domain: str, seed: int = 1, art: Path | None = None, side: Path | None = None, heightmap: Path | None = None, weights: str = "") -> str:
    """Generates a compact (<5 KB) AAA .pipe recipe using stdlib/arch_aaa.pipe and stdlib/organic_aaa.pipe."""
    p = prompt.lower()
    if heightmap is not None:
        grid = sample_heightmap(heightmap, 12, 12)
        w, d, h, bh = (7.2, 7.2, 2.0, 0.24) if domain == "arch" else ((2.2, 2.2, 0.52, 0.12) if domain == "furniture" else (3.0, 3.0, 0.65, 0.14))
        rows_txt = "[" + ",".join("[" + ",".join(f"{v:.2f}" for v in r) + "]" for r in grid) + "]"
        return (
            f'# Auto-crafted heightmap terrain ({domain})\ninclude("stdlib/organic_aaa.pipe")\n_hz = {rows_txt}\n'
            f'_rows = [[(-{w/2:.2f} + ix * {w/11:.4f}, -{d/2:.2f} + iy * {d/11:.4f}, {bh:.3f} + _hz[iy][ix] * {h:.3f}) for ix in range(12)] for iy in range(12)]\n'
            f'_base = box({w:.2f}, {d:.2f}, {bh:.3f}, z0=0) | bevel(all, 0.025)\n'
            f'_relief = sheet(rows=_rows, t=0.10) | smooth_mesh(iters=2, lambda=0.5, mu=-0.53)\n'
            f'terrain_map = join([_base, _relief]) | align_z0(0) | smooth(45) | mat("clay", color="#7e755c", roughness=0.86) | unwrap()\n'
            + _tail(f"({w*1.15:.2f}, {-d*1.35:.2f}, {h*2.6 + bh:.2f})", f"(0, 0, {h*0.4:.2f})", 38)
        )
    if art is not None:
        fp = sample_silhouette(art, 10)
        sp = sample_silhouette(side, 10) if side is not None else fp
        ht = 2.4 if domain == "arch" else (1.1 if domain == "furniture" else 1.2)
        sw = ht * 0.72
        secs = [f"({round(0.14 + zf * (ht - 0.14), 4)}, ellipse2d({round(max(rxf * sw, 0.07), 4)}, {round(max(ryf * sw, 0.07), 4)}, at=({round(cx * sw, 4)}, {round(cy * sw, 4)}), segs=20))" for (zf, cx, rxf), (_, cy, ryf) in zip(fp, sp)]
        return (
            f'# Auto-crafted silhouette sculpture ({domain})\ninclude("stdlib/organic_aaa.pipe")\n'
            f'_ped = cyl({sw*0.42:.3f}, 0.14, segs=24, z0=0) | bevel(all, 0.02)\n'
            f'_form = loft([{", ".join(secs)}]) | smooth_mesh(iters=4, lambda=0.5, mu=-0.53) | retopo(target_tris=2000, smooth_iters=3)\n'
            f'sculpture = join([_ped, _form]) | align_z0(0) | smooth(50) | mat("ceramic", color="#c6966e", roughness=0.45) | unwrap()\n'
            + _tail(f"({ht*1.2:.2f}, {-ht*1.6:.2f}, {ht*0.9:.2f})", f"(0, 0, {ht*0.48:.2f})")
        )
    want_drape = any(k in p for k in ("cape", "capa", "cloak", "manto", "mantle", "drape", "nedo", "knight", "cavaleiro", "statue", "estatua", "estátua"))
    want_nature = any(k in p for k in ("tree", "arvore", "árvore", "rock", "rocha", "boulder", "stone", "pedra", "forest", "floresta", "terrain", "terreno", "landscape"))
    if want_drape and not want_nature:
        sc, w_lit = (2.6 if domain == "arch" else 1.0), json.dumps(_sanitize_weights(weights))
        return (
            f'# Auto-crafted NeDO draped hero statue ({domain})\ninclude("stdlib/organic_aaa.pipe")\n'
            f'hero_pedestal = box({0.58*sc:.3f}, {0.58*sc:.3f}, {0.16*sc:.3f}, z0=0) | bevel(all, {0.025*sc:.4f}) | mat("marble", color="#9f9a90", roughness=0.72) | unwrap()\n'
            f'_torso = cyl({0.13*sc:.3f}, {0.40*sc:.3f}, segs=20, z0={0.16*sc:.3f})\n'
            f'_shoulders = sphere({0.21*sc:.3f}, segs=22, rings=12) | scale(1.22, 0.72, 0.78) | move(0, 0, {0.54*sc:.3f})\n'
            f'_neck_head = join([cyl({0.062*sc:.3f}, {0.14*sc:.3f}, segs=16, z0={0.65*sc:.3f}), sphere({0.105*sc:.3f}, segs=20, rings=12, at=(0, 0, {0.82*sc:.3f}))])\n'
            f'hero_statue = _torso | smooth_add(_shoulders, {0.06*sc:.4f}, voxel_size={0.016*sc:.4f}) | smooth_add(_neck_head, {0.04*sc:.4f}, voxel_size={0.016*sc:.4f}) | smooth_mesh(iters=4, lambda=0.5, mu=-0.53) | retopo(target_tris=1200, smooth_iters=3) | align_z0({0.155*sc:.4f}) | smooth(52) | mat("brass", color="#755c3c", metallic=0.76, roughness=0.38) | unwrap()\n'
            f'hero_cloak = hero_cloak_sheet(bbox(hero_statue)) | drape(hero_statue, weights={w_lit}, steps=6, gravity=9.8, stiffness=0.8, margin=0.004, layers=2) | smooth(45) | mat("fabric", color="#76171d", roughness=0.82) | unwrap()\n'
            + _tail(f"({1.35*sc:.2f}, {-1.85*sc:.2f}, {1.05*sc:.2f})", f"(0, 0, {0.48*sc:.2f})")
        )
    if domain == "arch" or any(k in p for k in ("pavilion", "pavilh", "house", "casa", "building", "edif", "temple", "facade", "fachada", "tower", "torre")):
        return (
            '# Auto-crafted AAA architectural pavilion\ninclude("stdlib/arch_aaa.pipe")\n'
            'plinth = box(5.6, 4.4, 0.36, z0=0) | bevel(all, 0.04) | mat("concrete", color="#8c867c", roughness=0.85) | unwrap()\n'
            '_dc = box(1.2, 0.9, 1.95, z0=0.34, at=(0, -2.0, 0))\n_wc = box(1.05, 0.9, 1.32, z0=1.28, at=[(-1.6, -2.0, 0), (1.6, -2.0, 0)])\n'
            'walls = box(5.2, 4.0, 3.0, z0=0.34) | bevel(all, 0.025) | cut(_dc) | cut(_wc) | mat("brick", color="#c6b9a2", grime=0.3) | unwrap()\n'
            'corner_quoins = join([quoins(height=2.95, width=0.40, short=0.25, course=0.36, bev=0.012) | rot(0, 0, a) | move(x, y, 0.35) for a, x, y in [(0, -2.63, -2.03), (90, 2.63, -2.03), (180, 2.63, 2.03), (270, -2.63, 2.03)]]) | mat("concrete", color="#b8afa0") | unwrap()\n'
            'door_arch = arch_voussoirs(span=1.22, depth=0.36, rise=0.58, count=9, thick=0.22, bev=0.012) | move(0, -1.94, 2.02) | mat("concrete", color="#aea596") | unwrap()\n'
            'windows = join([recessed_window(w=1.08, h=1.34, depth=0.28, bev=0.01) | move(x, -1.96, 1.26) for x in (-1.6, 1.6)]) | mat("walnut", color="#4e3829") | unwrap()\n'
            'timber = timber_frame(w=4.56, h=2.95, depth=0.18, post=0.16, brace=true, bev=0.012, door_w=1.28, rail_z=0.72) | move(0, -1.98, 0.35) | mat("wood", color="#5a3f2b") | unwrap()\n'
            'roof_core = extrude2d([(-2.25, 0), (2.25, 0), (0, 1.28)], -2.75, 2.75) | bevel(all, 0.03) | rot(90, 0, 90) | move(0, 0, 3.32) | mat("wood", color="#4f3a2a") | unwrap()\n'
            'tiles_f = roof_tiles(span=5.6, slope=2.58, pitch=29.5, cols=10, rows=5, bev=0.008) | move(0, -2.25, 3.30) | mat("clay", color="#9c4a32") | unwrap()\n'
            'tiles_b = roof_tiles(span=5.6, slope=2.58, pitch=29.5, cols=10, rows=5, bev=0.008) | rot(0, 0, 180) | move(0, 2.25, 3.30) | mat("clay", color="#9c4a32") | unwrap()\n'
            + _tail("(5.8, -8.2, 4.0)", "(0, 0, 2.1)", 38)
        )
    if any(k in p for k in ("creature", "criatura", "quadruped", "animal", "beast", "wolf", "horse", "dog")):
        sc = 2.6 if domain == "arch" else 1.1
        return f'# Auto-crafted organic quadruped ({domain})\ninclude("stdlib/organic_aaa.pipe")\ncreature = organic_creature_base(scale={sc:.2f}, voxel={0.012*sc:.4f}) | mat("ceramic", color="#b89878", roughness=0.52)\n' + _tail(f"({1.4*sc:.2f}, {-1.8*sc:.2f}, {0.9*sc:.2f})", f"(0, 0, {0.38*sc:.2f})")
    if want_nature or any(k in p for k in ("organic", "organico", "orgânico")):
        wt = any(k in p for k in ("tree", "arvore", "árvore", "forest", "floresta", "organic", "organico", "orgânico"))
        wr = any(k in p for k in ("rock", "rocha", "boulder", "stone", "pedra", "forest", "floresta", "organic", "organico", "orgânico"))
        wtr = any(k in p for k in ("terrain", "terreno", "landscape"))
        th, tx = (1.8 if domain == "furniture" else 2.3), (-0.38 if (wt and wr) else 0.0)
        lines = [f'# Auto-crafted organic nature asset ({domain})', 'include("stdlib/organic_aaa.pipe")']
        if wtr:
            lines.append(f'ground = organic_terrain_patch(w=3.2, d=3.2, h=0.55, seed={seed}) | mat("clay", color="#7d725c", roughness=0.88)')
        if wt or (not wr and not wtr):
            lines.append(f'tree_trunk = organic_trunk(seed={seed}, h={th:.2f}, roots=5) | move({tx:.2f}, 0, 0) | mat("walnut", color="#4e3524", roughness=0.88)')
            lines.append(f'tree_canopy = organic_canopy(seed={seed}, h={th:.2f}) | move({tx:.2f}, 0, 0) | mat("leaf", color="#3a6d33", roughness=0.72)')
        if wr:
            rx = 1.05 if wt else 0.0
            lines.append(
                f'rock = join([organic_rock(seed={seed + 3}, r=0.54, amp=0.14) | scale(1.38, 1.04, 0.56) | align_z0(0), '
                f'organic_rock(seed={seed + 9}, r=0.38, amp=0.12) | scale(1.26, 0.92, 0.54) | align_z0(0) | move(0.18, -0.14, 0.24), '
                f'organic_rock(seed={seed + 15}, r=0.25, amp=0.09) | scale(1.18, 0.88, 0.52) | align_z0(0) | move(-0.22, 0.10, 0.42)]) '
                f'| align_z0(0) | move({rx:.2f}, -0.25, 0) | mat("concrete", color="#7a7d80", roughness=0.88) | unwrap()'
            )
        return "\n".join(lines) + "\n" + _tail("(1.4, -5.6, 2.0)", "(0.15, -0.1, 1.15)", 38)
    if domain == "furniture":
        return (
            '# Auto-crafted AAA furniture console\ninclude("stdlib/arch_aaa.pipe")\n_leg = box(0.08, 0.08, 0.72, z0=0) | bevel(all, 0.012)\n'
            'legs = join([_leg | move(x, y, 0) for x in (-0.58, 0.58) for y in (-0.28, 0.28)]) | mat("walnut", color="#5a3f2b") | unwrap()\n'
            'top = box(1.36, 0.72, 0.06, z0=0.70) | bevel(all, 0.015) | inset(top, 0.08, depth=-0.01) | mat("walnut", color="#6b4b32") | unwrap()\n'
            + _tail("(1.8, -2.2, 1.3)", "(0, 0, 0.42)")
        )
    return f'# Auto-crafted organic prop ({domain})\ninclude("stdlib/organic_aaa.pipe")\nasset = organic_rock(seed={seed}, r=0.55, amp=0.13) | mat("marble", color="#b8b4aa", roughness=0.65)\n' + _tail("(1.6, -2.0, 1.1)", "(0, 0, 0.45)")


def _split_top_blocks(src: str) -> list[tuple[str | None, list[str]]]:
    blocks, assign_re, cur_name, cur_lines, depth = [], re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s*=(?!=)"), None, [], 0
    for line in src.splitlines():
        s = line.strip()
        if cur_name is not None:
            if depth > 0 or s.startswith("|"):
                cur_lines.append(line)
                depth += line.count("(") + line.count("[") - line.count(")") - line.count("]")
                continue
            blocks.append((cur_name, cur_lines))
            cur_name, cur_lines, depth = None, [], 0
        m = assign_re.match(line)
        if m and not s.startswith(("def ", "if ", "for ", "assert ")):
            cur_name, cur_lines = m.group(1), [line]
            depth = line.count("(") + line.count("[") - line.count(")") - line.count("]")
        else:
            blocks.append((None, [line]))
    if cur_name is not None:
        blocks.append((cur_name, cur_lines))
    return blocks


def _inject_ops(block_lines: list[str], geom_ops: list[str], ensure_uv: bool, fix_fur: bool) -> list[str]:
    text = re.sub(r"fur\(([^)]*?)export\s*=\s*(?:0|false)", r"fur(\1export=true", "\n".join(block_lines)) if fix_fur else "\n".join(block_lines)
    if geom_ops:
        m = re.search(r"\n?\s*\|\s*(?:mat|unwrap|fur)\s*\(", text)
        ops_str = "".join(f" | {op}" for op in geom_ops)
        text = (text[: m.start()] + ops_str + text[m.start() :]) if m else (text + ops_str)
    return (text + " | unwrap()" if (ensure_uv and "unwrap(" not in text) else text).splitlines()


def apply_repairs(src: str, doc: dict[str, Any], domain: str) -> tuple[str, list[str]]:
    """Deterministic repair pass mapping lint issues to align_z0/bevel/inset/retopo/repair/unwrap/scale."""
    issues, parts = doc.get("lint", {}).get("issues", []), doc.get("parts", {})
    part_ops: dict[str, list[str]] = {}
    need_uv, need_fur, actions, scene_scale = set(), set(), [], None
    for it in issues:
        if it["code"] == "human_scale_check" and it["part"] == "scene" and parts:
            lo = [min(p["bbox_min"][k] for p in parts.values()) for k in range(3)]
            hi = [max(p["bbox_max"][k] for p in parts.values()) for k in range(3)]
            dx, dy, dz = [max(hi[k] - lo[k], 1e-5) for k in range(3)]
            span = max(dx, dy, dz)
            k = (max(2.2 / dz, 2.2 / span) if (dz < 1.8 or span < 1.5) else (80.0 / span if span > 120.0 else 1.0)) if domain == "arch" else ((min(2.8 / span, 2.2 / dz) if (span > 3.5 or dz > 2.8) else (0.8 / span if span < 0.2 else 1.0)) if domain == "furniture" else (3.0 / span if span > 4.0 else (0.5 / span if span < 0.01 else 1.0)))
            if abs(k - 1.0) > 1e-3:
                scene_scale = round(k, 4)
                actions.append(f"scene:scale({scene_scale})")
    by_part: dict[str, list[dict[str, Any]]] = {}
    for it in issues:
        if it["part"] != "scene":
            by_part.setdefault(it["part"], []).append(it)
    for pname, pits in by_part.items():
        codes, pi = {i["code"] for i in pits}, parts.get(pname, {})
        lo, hi = pi.get("bbox_min", [0, 0, 0]), pi.get("bbox_max", [0.5, 0.5, 0.5])
        dx, dy, dz = [max(hi[k] - lo[k], 1e-4) for k in range(3)]
        md, ops = min(dx, dy, dz), part_ops.setdefault(pname, [])
        if any(i["code"] == "game_budget" and "WT=NO" in i["metric"] for i in pits):
            ops += ["repair()", "retopo(ratio=0.95, smooth_iters=2)"]
            need_uv.add(pname)
            actions.append(f"{pname}:repair+retopo")
        if "silhouette_depth" in codes:
            ops.append(f"inset(front, {round(max(0.01, min(min(dx, dz) * 0.14, 0.14)), 4)}, depth=-{round(max(0.008, min(md * 0.08, 0.08)), 4)})")
            need_uv.add(pname)
            actions.append(f"{pname}:inset")
        if "sharp_edge_slop" in codes:
            bev = round(max(0.005, min(md * 0.045, 0.03)), 4)
            ops.append(f"bevel(all, {bev})")
            need_uv.add(pname)
            actions.append(f"{pname}:bevel({bev})")
        if "topology_qa" in codes:
            tgt = max(400, min(int(pi.get("faces", 1200)), TRI_LIMITS[domain] // max(len(parts), 1)))
            ops.append(f"repair() | retopo(target_tris={tgt}, smooth_iters=4)")
            need_uv.add(pname)
            actions.append(f"{pname}:retopo({tgt})")
        if "ground_contact" in codes or any(i["code"] == "human_scale_check" and "cantilever=" in i["metric"] for i in pits):
            ops.append("align_z0(0)")
            actions.append(f"{pname}:align_z0(0)")
        if any(i["code"] == "game_budget" and "empty UVs" in i["metric"] for i in pits):
            need_uv.add(pname)
            actions.append(f"{pname}:unwrap")
        if any(i["code"] == "game_budget" and "fur export=false" in i["metric"] for i in pits):
            need_fur.add(pname)
            actions.append(f"{pname}:fur_export_true")
    if any(i["part"] == "scene" and i["code"] == "game_budget" and "tris=" in i["metric"] for i in issues) and parts:
        per = max(400, int(TRI_LIMITS[domain] * 0.78) // max(len(parts), 1))
        for pname, pi in parts.items():
            if int(pi.get("faces", 0)) > per:
                part_ops.setdefault(pname, []).append(f"retopo(target_tris={per}, smooth_iters=2)")
                need_uv.add(pname)
                actions.append(f"{pname}:retopo_budget({per})")
    if scene_scale is not None:
        for pname in parts:
            part_ops.setdefault(pname, []).extend([f"scale({scene_scale})", "align_z0(0)"])
    out = [l for bn, bl in _split_top_blocks(src) for l in (_inject_ops(bl, part_ops.get(bn, []), bn in need_uv, bn in need_fur) if bn and (bn in part_ops or bn in need_uv or bn in need_fur) else bl)]
    return "\n".join(out) + "\n", actions


def run_bob(bob: Path, args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(bob), *args], input=stdin, text=True, capture_output=True, cwd=str(REPO_ROOT), timeout=180)


def craft(out_dir: Path, prompt: str = "", domain: str | None = None, bob: Path | None = None, art: Path | None = None, side: Path | None = None, heightmap: Path | None = None, recipe_in: Path | None = None, seed: int = 1, weights: str = "", max_repairs: int = 3) -> dict[str, Any]:
    bob_bin, dom = (bob or resolve_bob()), infer_domain(prompt, domain)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = recipe_in.read_text(encoding="utf-8") if recipe_in else emit_recipe(prompt, dom, seed, art, side, heightmap, weights)
    recipe_path, history, last_doc = out_dir / "recipe.pipe", [], {}
    for it in range(max_repairs + 1):
        recipe_path.write_text(src, encoding="utf-8")
        res = run_bob(bob_bin, ["eval", "--json", "--lint", "--domain", dom, str(recipe_path)])
        if res.returncode != 0:
            raise RuntimeError(f"bob eval failed (iter={it}): {res.stderr or res.stdout}")
        last_doc = json.loads(res.stdout)
        issues = last_doc.get("lint", {}).get("issues", [])
        if (not issues and all(p.get("watertight", False) for p in last_doc.get("parts", {}).values())) or it == max_repairs:
            break
        repaired, actions = apply_repairs(src, last_doc, dom)
        if run_bob(bob_bin, ["eval", "--json", "--lint", "--domain", dom, "-"], stdin=repaired).returncode != 0:
            bad = {i["part"] for i in issues if i["part"] != "scene"}
            repaired = "\n".join(l for bn, bl in _split_top_blocks(src) for l in (_inject_ops(bl, ["repair()", "retopo(target_tris=1800, smooth_iters=4)", "align_z0(0)"], True, True) if bn in bad else bl)) + "\n"
            actions.append("fallback:repair+retopo")
        history.append({"iter": it + 1, "issues_before": len(issues), "actions": actions})
        src = repaired
    recipe_path.write_text(src, encoding="utf-8")
    glb, usdz, png, rep_path = out_dir / "model.glb", out_dir / "model.usdz", out_dir / "preview.png", out_dir / "report.json"
    args = ["eval", "--json", "--lint", "--domain", dom, "--tangents", "--lods"] + (["--scene"] if len(last_doc.get("parts", {})) > 1 else [])
    fin = run_bob(bob_bin, args + ["--out", str(glb), "--out", str(usdz), "--render", str(png), str(recipe_path)])
    if fin.returncode != 0:
        raise RuntimeError(f"bob final export failed: {fin.stderr or fin.stdout}")
    fin_doc = json.loads(fin.stdout)
    wt_all = bool(fin_doc.get("parts")) and all(p.get("watertight", False) for p in fin_doc["parts"].values())
    files = {"model.glb": glb, "model_lod1.glb": out_dir / "model_lod1.glb", "model_lod2.glb": out_dir / "model_lod2.glb", "model.usdz": usdz, "preview.png": png, "recipe.pipe": recipe_path}
    outputs = {k: {"path": str(v), "bytes": v.stat().st_size if v.is_file() else 0} for k, v in files.items()}
    outputs["report.json"] = {"path": str(rep_path), "bytes": 0}
    report = {"ok": bool(fin_doc.get("lint", {}).get("ok", False)) and wt_all, "domain": dom, "prompt": prompt, "recipe_bytes": recipe_path.stat().st_size, "repair_iterations": len(history), "repair_history": history, "watertight_all": wt_all, "lint": fin_doc.get("lint", {}), "parts": fin_doc.get("parts", {}), "outputs": outputs}
    for _ in range(2):
        outputs["report.json"]["bytes"] = len((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _load_brief(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    if raw.lstrip().startswith("{"):
        return json.loads(raw)
    try:
        if Path(raw).is_file():
            return json.loads(Path(raw).read_text(encoding="utf-8"))
    except OSError:
        pass
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bob closed-loop Prompt/Art/Heightmap -> AAA 3D pipeline")
    for flag in ("--prompt", "--brief", "--art", "--side", "--heightmap", "--recipe", "--bob", "--weights"):
        ap.add_argument(flag, default="")
    ap.add_argument("--domain", choices=DOMAINS, default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ns = ap.parse_args(argv)
    brief = _load_brief(ns.brief)
    opt = lambda k, v: Path(v or brief[k]).resolve() if (v or brief.get(k)) else None
    rep = craft(Path(ns.out_dir).resolve(), ns.prompt or str(brief.get("prompt", "")), ns.domain or brief.get("domain"), resolve_bob(ns.bob or None), opt("art", ns.art), opt("side", ns.side), opt("heightmap", ns.heightmap), opt("recipe", ns.recipe), int(brief.get("seed", ns.seed)), str(ns.weights or brief.get("weights", "")))
    print(json.dumps({"ok": rep["ok"], "domain": rep["domain"], "repairs": rep["repair_iterations"], "issues": len(rep["lint"].get("issues", [])), "watertight_all": rep["watertight_all"]}))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
