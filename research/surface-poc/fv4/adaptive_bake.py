#!/usr/bin/env python3
"""Bob F_v4 Salto 4: Adaptive Bake Resolution Classifier & VRAM Budgeter.

Automatically assigns optimal GPU bake resolution (2048px vs 1024px) per
material archetype or measured spectral/gradient frequency, paired with
hardware-native BC7 Mode 6 compression (8 bpp = 1 B/texel per texture).

VRAM per material (2 packed textures + full mipmap chain, 4/3 factor):
  - F_v2   (RGBA16F x 2 + R16F @ 2048px) : 96.00 MB
  - F_v3.5 (RGBA8   x 2        @ 2048px) : 42.67 MB
  - F_v4   (BC7     x 2        @ 2048px) : 10.67 MB  (4.0x vs F_v3.5, 9.0x vs F_v2)
  - F_v4   (BC7     x 2        @ 1024px) :  2.67 MB (16.0x vs F_v3.5, 36.0x vs F_v2)

License: 100% MIT clean-room. Zero external dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

# High-frequency micro-weave / sharp stone-grain archetypes -> 2048px BC7 (10.67 MB)
HIGH_FREQ_ARCHETYPES = frozenset({
    "wood",
    "fabric_weave",
    "dirt_gravel",
    "cobblestone_flagstone",
    "granite",
    "brick",
    "tree_bark",
    "forest_floor_leaf_litter",
    "moss_groundcover",
    "leather_grain",
    "metal_weathered",
})

# Smooth / broad-gradient / architectural surfaces -> 1024px BC7 (2.67 MB)
SMOOTH_ARCHETYPES = frozenset({
    "alpine_snow",
    "tile_ceramic",
    "weathered_plaster",
    "dry_sand_dune",
})


@dataclass(frozen=True)
class AdaptiveBakePlan:
    material: str
    resolution: int
    tier_class: str          # "high_freq_2048" | "smooth_1024"
    reason: str
    vram_fv2_mb: float
    vram_fv35_mb: float
    vram_fv4_mb: float
    vram_reduction_vs_fv35: float
    vram_reduction_vs_fv2: float


def mip_chain_bytes_bc7(size: int) -> int:
    """Exact GPU byte size of 1 mipmapped BC7_RGBAUnorm texture (16 B / 4x4 block)."""
    total = 0
    w = max(size, 1)
    while True:
        bx = max((w + 3) // 4, 1)
        total += bx * bx * 16
        if w == 1:
            break
        w = max(w // 2, 1)
    return total


def mip_chain_bytes_uncompressed(size: int, bytes_per_texel: int) -> int:
    """Exact GPU byte size of 1 mipmapped uncompressed texture."""
    total = 0
    w = max(size, 1)
    while True:
        total += w * w * bytes_per_texel
        if w == 1:
            break
        w = max(w // 2, 1)
    return total


def calc_material_vram_mb(size: int, mode: str) -> float:
    """Returns exact mipmapped VRAM footprint in MiB for 1 material cache."""
    if mode == "F_v2":
        # RGBA16F (8B) + RGBA16F (8B) + R16F (2B) = 18 B/texel
        raw = mip_chain_bytes_uncompressed(size, 18)
    elif mode in ("F_v3", "F_v3.5"):
        # RGBA8 (4B) + RGBA8 (4B) = 8 B/texel
        raw = mip_chain_bytes_uncompressed(size, 8)
    elif mode == "F_v4":
        # BC7_RGBAUnorm (1B) + BC7_RGBAUnorm (1B) = 2 B/texel
        raw = 2 * mip_chain_bytes_bc7(size)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return raw / (1024.0 * 1024.0)


def classify_material_resolution(
    material_name: str,
    grad_energy_rms: Optional[float] = None,
    high_freq_ratio: Optional[float] = None,
) -> AdaptiveBakePlan:
    """Classify optimal F_v4 bake resolution (2048px vs 1024px) for a material.

    Uses spectral/gradient metrics when measured from a probe bake:
      - `grad_energy_rms >= 0.42` or `high_freq_ratio >= 0.28` -> 2048px
      - Otherwise -> 1024px
    Falls back to the curated archetype table when metrics are not provided.
    """
    key = material_name.strip().lower().replace(".slang", "")

    if grad_energy_rms is not None or high_freq_ratio is not None:
        g = grad_energy_rms if grad_energy_rms is not None else 0.0
        hf = high_freq_ratio if high_freq_ratio is not None else 0.0
        if g >= 0.42 or hf >= 0.28:
            res = 2048
            tier = "high_freq_2048"
            reason = f"measured high-freq micro-detail (grad_rms={g:.3f}, hf_ratio={hf:.3f})"
        else:
            res = 1024
            tier = "smooth_1024"
            reason = f"measured smooth spectrum (grad_rms={g:.3f}, hf_ratio={hf:.3f})"
    elif key in SMOOTH_ARCHETYPES:
        res = 1024
        tier = "smooth_1024"
        reason = "smooth/broad-gradient archetype table"
    elif key in HIGH_FREQ_ARCHETYPES:
        res = 2048
        tier = "high_freq_2048"
        reason = "micro-weave/grain high-frequency archetype table"
    else:
        # Conservative default for unknown procedural materials
        res = 2048
        tier = "high_freq_2048"
        reason = "conservative default (unknown archetype)"

    v_v2 = calc_material_vram_mb(2048, "F_v2")
    v_v35 = calc_material_vram_mb(2048, "F_v3.5")
    v_v4 = calc_material_vram_mb(res, "F_v4")

    return AdaptiveBakePlan(
        material=key,
        resolution=res,
        tier_class=tier,
        reason=reason,
        vram_fv2_mb=round(v_v2, 3),
        vram_fv35_mb=round(v_v35, 3),
        vram_fv4_mb=round(v_v4, 3),
        vram_reduction_vs_fv35=round(v_v35 / max(v_v4, 1e-6), 2),
        vram_reduction_vs_fv2=round(v_v2 / max(v_v4, 1e-6), 2),
    )


def compute_psnr_mae_rgb(img_a: bytes, img_b: bytes) -> tuple[float, float]:
    """Computes PSNR (dB) and MAE ([0..255]) over packed RGB/RGBA uint8 buffers."""
    n = min(len(img_a), len(img_b))
    if n == 0:
        return 99.0, 0.0
    mse_sum = 0.0
    mae_sum = 0.0
    # Sample every channel (or stride 4 skipping alpha if RGBA)
    for a, b in zip(img_a[:n], img_b[:n]):
        d = abs(a - b)
        mae_sum += d
        mse_sum += d * d
    mae = mae_sum / n
    mse = mse_sum / n
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return psnr, mae


def build_catalog_report(materials: Optional[List[str]] = None) -> Dict[str, object]:
    names = materials or sorted(HIGH_FREQ_ARCHETYPES | SMOOTH_ARCHETYPES)
    plans = [classify_material_resolution(m) for m in names]
    total_v2 = sum(p.vram_fv2_mb for p in plans)
    total_v35 = sum(p.vram_fv35_mb for p in plans)
    total_v4 = sum(p.vram_fv4_mb for p in plans)
    return {
        "materials": [asdict(p) for p in plans],
        "summary": {
            "count": len(plans),
            "count_2048": sum(1 for p in plans if p.resolution == 2048),
            "count_1024": sum(1 for p in plans if p.resolution == 1024),
            "total_vram_fv2_mb": round(total_v2, 2),
            "total_vram_fv35_mb": round(total_v35, 2),
            "total_vram_fv4_mb": round(total_v4, 2),
            "overall_reduction_vs_fv35": round(total_v35 / max(total_v4, 1e-6), 2),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Bob F_v4 Adaptive Bake Classifier")
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    ap.add_argument("materials", nargs="*", help="Optional material names")
    args = ap.parse_args()
    rep = build_catalog_report(args.materials or None)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        for m in rep["materials"]:
            print(
                f"  {m['material']:26s} -> {m['resolution']:4d}px BC7 "
                f"({m['vram_fv4_mb']:5.2f} MB vs {m['vram_fv35_mb']:.2f} MB = "
                f"{m['vram_reduction_vs_fv35']:4.1f}x) [{m['tier_class']}]"
            )
        s = rep["summary"]
        print(
            f"Total ({s['count']} mats: {s['count_2048']}x2048 + {s['count_1024']}x1024): "
            f"F_v2={s['total_vram_fv2_mb']}MB -> F_v3.5={s['total_vram_fv35_mb']}MB -> "
            f"F_v4={s['total_vram_fv4_mb']}MB ({s['overall_reduction_vs_fv35']}x savings)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
