"""Deterministic AAA anti-slop image detectors, sanity checks, and --ref metrics.

Zero external Python dependencies required (PIL fast-path when present, stdlib fallback
via tools/shader_agent/analyze_ref.py otherwise).

License: MIT.
"""

from __future__ import annotations

import importlib.util
import math
import struct
import zlib
from pathlib import Path
from typing import Any

from rubric import (
    FLAT_FRAME_EDGE_MEAN,
    FLAT_FRAME_LUMA_STD,
    REF_FFT_MICRO_DROP_MAX,
    REF_FFT_MICRO_MIN_BASE,
    REF_FFT_MICRO_RATIO_MIN,
    REF_PALETTE_DE_LIMIT,
    REF_PERCEPTUAL_DIST_LIMIT,
)

ANALYZE_REF_PY = Path(__file__).resolve().parent.parent / "shader_agent" / "analyze_ref.py"


def _load_analyze_ref_module() -> Any:
    """Dynamically load tools/shader_agent/analyze_ref.py without polluting sys.path."""
    if not ANALYZE_REF_PY.is_file():
        raise FileNotFoundError(f"Missing analyze_ref.py: {ANALYZE_REF_PY}")
    spec = importlib.util.spec_from_file_location("bob_analyze_ref", ANALYZE_REF_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {ANALYZE_REF_PY}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_luma_grid_for_detectors(
    image_path: Path,
    pil_image: Any | None = None,
    max_width: int = 640,
) -> tuple[int, int, list[list[float]], tuple[int, int]] | None:
    """Load grayscale luma grid (0..255) preserving aspect ratio up to max_width."""
    try:
        if pil_image is None:
            from PIL import Image  # type: ignore[import-not-found]
            pil_image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = pil_image.size
        gray = pil_image.convert("L")
        w, h = gray.size
        if w > max_width:
            nh = max(32, int(round(h * (max_width / w))))
            gray = gray.resize((max_width, nh))
            w, h = max_width, nh
        raw = gray.tobytes()
        grid = [[float(raw[y * w + x]) for x in range(w)] for y in range(h)]
        return w, h, grid, (orig_w, orig_h)
    except ImportError:
        pass
    except Exception:
        return None

    try:
        mod = _load_analyze_ref_module()
        raw_bytes = image_path.read_bytes()
        if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            orig_w, orig_h, rgb = mod._decode_png_rgb(raw_bytes)
            w, h = orig_w, orig_h
            if w > max_width:
                nw, nh = max_width, max(32, int(round(h * (max_width / w))))
                grid = [
                    [
                        0.299 * rgb[(min(h - 1, int((dy + 0.5) * h / nh)) * w + min(w - 1, int((dx + 0.5) * w / nw))) * 3]
                        + 0.587 * rgb[(min(h - 1, int((dy + 0.5) * h / nh)) * w + min(w - 1, int((dx + 0.5) * w / nw))) * 3 + 1]
                        + 0.114 * rgb[(min(h - 1, int((dy + 0.5) * h / nh)) * w + min(w - 1, int((dx + 0.5) * w / nw))) * 3 + 2]
                        for dx in range(nw)
                    ]
                    for dy in range(nh)
                ]
                return nw, nh, grid, (orig_w, orig_h)
            grid = [
                [0.299 * rgb[(y * w + x) * 3] + 0.587 * rgb[(y * w + x) * 3 + 1] + 0.114 * rgb[(y * w + x) * 3 + 2] for x in range(w)]
                for y in range(h)
            ]
            return w, h, grid, (orig_w, orig_h)
        size = min(256, max_width)
        w, h, rgb = mod._load_image_rgb_resized(image_path, size)
        grid = [
            [0.299 * rgb[(y * w + x) * 3] + 0.587 * rgb[(y * w + x) * 3 + 1] + 0.114 * rgb[(y * w + x) * 3 + 2] for x in range(w)]
            for y in range(h)
        ]
        return w, h, grid, (w, h)
    except Exception:
        return None


def _detect_coarse_bristle_shell(w: int, h: int, grid: list[list[float]]) -> dict[str, Any]:
    """Detect sparse vertical dark bristles / stubble (shell texturing artifacts)."""
    tiles_x, tiles_y = 4, 4
    tw, th = max(16, w // tiles_x), max(16, h // tiles_y)
    best_v_rate = best_h_rate = best_aniso = 0.0
    best_tile: list[int] | None = None

    for ty in range(tiles_y):
        y0, y1 = max(2, ty * th), min(h - 2, (ty + 1) * th)
        if y1 - y0 < 12:
            continue
        for tx in range(tiles_x):
            x0, x1 = max(2, tx * tw), min(w - 2, (tx + 1) * tw)
            if x1 - x0 < 12:
                continue
            area = max(1, (x1 - x0) * (y1 - y0))
            if sum(sum(grid[y][x0:x1]) for y in range(y0, y1)) / area < 35.0:
                continue

            v_streak_pix = 0
            for x in range(x0, x1):
                run = 0
                for y in range(y0, y1):
                    c = grid[y][x]
                    if (max(grid[y][x - 1], grid[y][x - 2]) - c) >= 4.0 and (max(grid[y][x + 1], grid[y][x + 2]) - c) >= 4.0:
                        run += 1
                    else:
                        if run >= 4:
                            v_streak_pix += run
                        run = 0
                if run >= 4:
                    v_streak_pix += run

            h_streak_pix = 0
            for y in range(y0, y1):
                run = 0
                for x in range(x0, x1):
                    c = grid[y][x]
                    if (max(grid[y - 1][x], grid[y - 2][x]) - c) >= 4.0 and (max(grid[y + 1][x], grid[y + 2][x]) - c) >= 4.0:
                        run += 1
                    else:
                        if run >= 4:
                            h_streak_pix += run
                        run = 0
                if run >= 4:
                    h_streak_pix += run

            v_rate = v_streak_pix / area
            h_rate = h_streak_pix / area
            aniso = v_rate / max(h_rate, 0.005)
            if v_rate > best_v_rate:
                best_v_rate, best_h_rate, best_aniso, best_tile = v_rate, h_rate, aniso, [tx, ty]

    triggered = bool(best_v_rate >= 0.036 and best_aniso >= 1.55)
    return {
        "triggered": triggered,
        "vertical_streak_rate": round(best_v_rate, 4),
        "horizontal_streak_rate": round(best_h_rate, 4),
        "vh_anisotropy": round(best_aniso, 3),
        "worst_tile": best_tile,
    }


def _detect_synthetic_noise_contour(w: int, h: int, grid: list[list[float]]) -> dict[str, Any]:
    """Detect artificial dark procedural/Voronoi contour creases on smooth surfaces."""
    step = max(1, w // 320)
    sg = [row[::step] for row in grid[::step]]
    sh, sw = len(sg), len(sg[0]) if sg else 0
    if sw < 24 or sh < 24:
        return {"triggered": False, "contour_score": 0.0, "crease_rate": 0.0, "p90_p50_ratio": 0.0, "worst_tile": None}

    tw, th = sw // 4, sh // 4
    best_score = best_crease = best_ratio = best_smooth = 0.0
    best_tile: list[int] | None = None

    for ty in range(4):
        y0, y1 = max(2, ty * th), min(sh - 2, (ty + 1) * th)
        if y1 - y0 < 8:
            continue
        for tx in range(4):
            x0, x1 = max(2, tx * tw), min(sw - 2, (tx + 1) * tw)
            if x1 - x0 < 8:
                continue
            grads: list[float] = []
            dark_thin = smooth_cnt = 0
            for y in range(y0, y1):
                r_m2, r_m1, r_0, r_p1, r_p2 = sg[y - 2], sg[y - 1], sg[y], sg[y + 1], sg[y + 2]
                for x in range(x0, x1):
                    c = r_0[x]
                    gm = abs(r_0[x + 1] - r_0[x - 1]) + abs(r_p1[x] - r_m1[x])
                    grads.append(gm)
                    if gm < 10.0:
                        smooth_cnt += 1
                    if (
                        (r_0[x - 2] - c > 12.0 and r_0[x + 2] - c > 12.0)
                        or (r_m2[x] - c > 12.0 and r_p2[x] - c > 12.0)
                        or (r_m2[x - 2] - c > 12.0 and r_p2[x + 2] - c > 12.0)
                        or (r_m2[x + 2] - c > 12.0 and r_p2[x - 2] - c > 12.0)
                    ):
                        dark_thin += 1
            if not grads:
                continue
            grads.sort()
            n = len(grads)
            p50, p90 = grads[n // 2], grads[int(n * 0.90)]
            crease_rate, smooth_frac, ratio = dark_thin / n, smooth_cnt / n, p90 / max(p50, 1.0)
            score = crease_rate * ratio * (0.5 + smooth_frac)
            if score > best_score:
                best_score, best_crease, best_ratio, best_smooth, best_tile = score, crease_rate, ratio, smooth_frac, [tx, ty]

    triggered = bool(best_score >= 0.95 or (best_crease >= 0.12 and best_smooth >= 0.30 and best_ratio >= 3.0))
    return {
        "triggered": triggered,
        "contour_score": round(best_score, 4),
        "crease_rate": round(best_crease, 4),
        "p90_p50_ratio": round(best_ratio, 2),
        "smooth_frac": round(best_smooth, 3),
        "worst_tile": best_tile,
    }


def _detect_missing_contact_ao(w: int, h: int, grid: list[list[float]]) -> dict[str, Any]:
    """Detect objects/blocks resting on ground without a deep contact AO shadow trough."""
    step = max(1, w // 320)
    sg = [row[::step] for row in grid[::step]]
    sh, sw = len(sg), len(sg[0]) if sg else 0
    if sw < 24 or sh < 24:
        return {"triggered": False, "no_ao_ratio": 0.0, "strong_edges": 0, "no_ao_edges": 0}

    y_start, y_end = max(4, int(sh * 0.25)), min(sh - 4, int(sh * 0.92))
    strong_edges = no_ao_edges = 0
    for y in range(y_start, y_end):
        r_a2, r_a1 = sg[y - 4], sg[y - 3]
        r_m2, r_m1, r_0, r_p1, r_p2 = sg[y - 2], sg[y - 1], sg[y], sg[y + 1], sg[y + 2]
        r_b1, r_b2 = sg[y + 3], sg[y + 4]
        run_edges: list[bool] = []
        for x in range(4, sw - 4):
            above = (sum(r_a2[x - 2 : x + 3]) + sum(r_a1[x - 2 : x + 3])) * 0.1
            below = (sum(r_b1[x - 2 : x + 3]) + sum(r_b2[x - 2 : x + 3])) * 0.1
            local_step = abs(sum(r_m1[x - 2 : x + 3]) - sum(r_p1[x - 2 : x + 3])) * 0.2
            if (above - below) > 22.0 and below > 45.0 and local_step >= 14.0:
                seam_min = min(r_m2[x], r_m1[x], r_0[x], r_p1[x], r_p2[x])
                run_edges.append(bool(seam_min > below * 0.78 and seam_min > 35.0))
            else:
                if len(run_edges) >= 5:
                    strong_edges += len(run_edges)
                    no_ao_edges += sum(1 for flag in run_edges if flag)
                run_edges.clear()
        if len(run_edges) >= 5:
            strong_edges += len(run_edges)
            no_ao_edges += sum(1 for flag in run_edges if flag)

    min_edges = max(40, int(0.60 * sw))
    no_ao_ratio = no_ao_edges / max(strong_edges, 1)
    triggered = bool(strong_edges >= min_edges and no_ao_ratio >= 0.85)
    return {
        "triggered": triggered,
        "no_ao_ratio": round(no_ao_ratio, 4),
        "strong_edges": strong_edges,
        "no_ao_edges": no_ao_edges,
    }


def compute_deterministic_detectors(image_path: Path, pil_image: Any | None = None) -> dict[str, Any]:
    """Run all 3 deterministic AAA anti-slop image detectors."""
    loaded = _load_luma_grid_for_detectors(image_path, pil_image=pil_image, max_width=640)
    if loaded is None:
        return {
            "coarse_bristle_shell": {"triggered": False},
            "synthetic_noise_contour": {"triggered": False},
            "missing_contact_ao": {"triggered": False},
            "triggered_flags": [],
        }
    w, h, grid, _ = loaded
    bristle = _detect_coarse_bristle_shell(w, h, grid)
    contour = _detect_synthetic_noise_contour(w, h, grid)
    contact_ao = _detect_missing_contact_ao(w, h, grid)
    triggered = [
        name
        for name, res in (
            ("coarse_bristle_shell", bristle),
            ("synthetic_noise_contour", contour),
            ("missing_contact_ao", contact_ao),
        )
        if res["triggered"]
    ]
    return {
        "coarse_bristle_shell": bristle,
        "synthetic_noise_contour": contour,
        "missing_contact_ao": contact_ao,
        "triggered_flags": triggered,
    }


def compute_ref_metrics(image_path: Path, ref_path: Path, size: int = 128) -> dict[str, Any]:
    """Compare render against a real reference photo using tools/shader_agent/analyze_ref.py."""
    mod = _load_analyze_ref_module()
    ref_prof = mod.analyze_image(ref_path, size=size)
    ren_prof = mod.analyze_image(image_path, size=size)
    cmp = mod.compare_profiles(ref_prof, ren_prof)

    palette_de = float(cmp["palette_delta_e_mean"])
    perceptual_dist = float(cmp["perceptual_distance"])
    ref_fft, ren_fft = ref_prof["fft_bands"], ren_prof["fft_bands"]
    ref_micro, ren_micro = float(ref_fft["micro_frac"]), float(ren_fft["micro_frac"])
    fft_micro_ratio = round(ren_micro / max(ref_micro, 1e-6), 4)
    fft_micro_deficit = bool(
        ref_micro >= REF_FFT_MICRO_MIN_BASE
        and (ren_micro < REF_FFT_MICRO_RATIO_MIN * ref_micro or (ref_micro - ren_micro) >= REF_FFT_MICRO_DROP_MAX)
    )

    palette_pen = round(min(2.0, 0.55 + 0.06 * (palette_de - REF_PALETTE_DE_LIMIT)), 2) if palette_de > REF_PALETTE_DE_LIMIT else 0.0
    fft_pen = round(min(2.0, 0.80 + 2.5 * max(0.0, ref_micro - ren_micro)), 2) if fft_micro_deficit else 0.0
    perc_pen = round(min(2.5, 0.75 + 3.0 * (perceptual_dist - REF_PERCEPTUAL_DIST_LIMIT)), 2) if perceptual_dist > REF_PERCEPTUAL_DIST_LIMIT else 0.0
    total_penalty = round(min(4.5, palette_pen + fft_pen + perc_pen), 2)

    violations: list[str] = []
    if palette_de > REF_PALETTE_DE_LIMIT:
        violations.append(f"palette_dE={palette_de:.2f} > {REF_PALETTE_DE_LIMIT}")
    if fft_micro_deficit:
        violations.append(f"fft_micro_deficit (ren={ren_micro:.3f} vs ref={ref_micro:.3f}, ratio={fft_micro_ratio:.2f})")
    if perceptual_dist > REF_PERCEPTUAL_DIST_LIMIT:
        violations.append(f"perceptual_distance={perceptual_dist:.4f} > {REF_PERCEPTUAL_DIST_LIMIT}")

    return {
        "ref_path": str(ref_path),
        "palette_dE": round(palette_de, 3),
        "palette_delta_e_by_quantile": cmp["palette_delta_e_by_quantile"],
        "michelson_ref": ref_prof["contrast"]["michelson"],
        "michelson_render": ren_prof["contrast"]["michelson"],
        "michelson_delta": cmp["contrast_michelson_delta"],
        "fft_ref": {k: ref_fft[k] for k in ("macro_frac", "meso_frac", "micro_frac")},
        "fft_render": {k: ren_fft[k] for k in ("macro_frac", "meso_frac", "micro_frac")},
        "fft_band_l1": cmp["fft_band_l1"],
        "fft_micro_ratio": fft_micro_ratio,
        "fft_micro_deficit": fft_micro_deficit,
        "perceptual_distance": round(perceptual_dist, 4),
        "similarity_score": cmp["similarity_score"],
        "penalties": {"palette": palette_pen, "fft_micro": fft_pen, "perceptual": perc_pen, "total": total_penalty},
        "total_penalty": total_penalty,
        "violations": violations,
    }


def _sanity_from_luma_grid(width: int, height: int, luma: list[float], orig_size: tuple[int, int]) -> dict[str, Any]:
    """Compute deterministic luminance variance and finite-difference edge energy."""
    n = max(1, len(luma))
    mean = sum(luma) / n
    luma_std = math.sqrt(sum((v - mean) ** 2 for v in luma) / n)
    edges = [
        abs(luma[y * width + x + 1] - luma[y * width + x]) + abs(luma[(y + 1) * width + x] - luma[y * width + x])
        for y in range(height - 1)
        for x in range(width - 1)
    ]
    edge_mean = (sum(edges) / len(edges)) if edges else 0.0
    is_flat = luma_std < FLAT_FRAME_LUMA_STD or edge_mean < FLAT_FRAME_EDGE_MEAN
    return {
        "width": orig_size[0],
        "height": orig_size[1],
        "luma_std": round(luma_std, 2),
        "edge_mean": round(edge_mean, 2),
        "is_flat_frame": is_flat,
        "sanity_flags": ["flat_painted_texture"] if is_flat else [],
    }


def _stdlib_png_sanity(image_path: Path) -> dict[str, Any] | None:
    """Fast zero-dependency PNG sanity check for small 8-bit filter-0/1/2 RGB/RGBA/L PNGs."""
    raw = image_path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos, width, height, depth, ctype, interlace = 8, 0, 0, 0, 0, 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length, tag = struct.unpack(">I4s", raw[pos : pos + 8])
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR" and len(chunk) >= 13:
            width, height, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", chunk[:13])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    bpp = {0: 1, 2: 3, 6: 4}.get(ctype, 0)
    if depth != 8 or bpp == 0 or interlace != 0 or width == 0 or height == 0 or width * height > 65536:
        return None
    data = zlib.decompress(bytes(idat))
    stride = width * bpp
    if len(data) < height * (stride + 1):
        return None
    prev = bytearray(stride)
    luma: list[float] = []
    for y in range(height):
        ftype = data[y * (stride + 1)]
        row = bytearray(data[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype != 0:
            return None
        prev = row
        if bpp == 1:
            luma.extend(float(v) for v in row)
        else:
            for i in range(0, stride, bpp):
                luma.append(0.299 * row[i] + 0.587 * row[i + 1] + 0.114 * row[i + 2])
    return _sanity_from_luma_grid(width, height, luma, (width, height))


def compute_image_sanity(image_path: Path, pil_image: Any | None = None) -> dict[str, Any] | None:
    """Deterministic image-level sanity check (PIL fast-path or stdlib PNG fallback)."""
    try:
        if pil_image is None:
            from PIL import Image  # type: ignore[import-not-found]
            pil_image = Image.open(image_path).convert("RGB")
        orig_size = pil_image.size
        gray = pil_image.convert("L")
        if max(gray.size) > 256:
            gray.thumbnail((256, 256))
        w, h = gray.size
        return _sanity_from_luma_grid(w, h, [float(v) for v in gray.tobytes()], orig_size)
    except ImportError:
        try:
            return _stdlib_png_sanity(image_path)
        except Exception:
            return None
    except Exception:
        return None
