#!/usr/bin/env python3
"""Worker C verification suite for research/surface-poc/procedural_pom.slang (MIT/Apache-2.0)."""

from __future__ import annotations

import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
SLANG_SRC = REPO_ROOT / "research" / "surface-poc" / "procedural_pom.slang"
POM_EPS = 1e-5
POM_PI = math.pi


def saturate(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def frac(x: float) -> float:
    return x - math.floor(x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


@dataclass
class PomParams:
    height_scale: float = 0.05
    min_steps: int = 8
    max_steps: int = 48
    grazing_fade_start: float = 0.20
    grazing_fade_end: float = 0.05
    max_parallax_ratio: float = 0.0
    binary_steps: int = 5
    shadow_min_steps: int = 8
    shadow_max_steps: int = 16
    shadow_softness: float = 2.0
    shadow_bias: float = 0.005


@dataclass
class PomResult:
    displaced_u: float
    hit_depth: float
    hit_height: float
    visibility: float
    grazing_weight: float
    field_evals: int
    cache_lookups: int
    steps_taken: int


class SyntheticGrooveField:
    def __init__(self, center: float = 0.5, half_w: float = 0.10, bevel: float = 0.02, depth: float = 0.80):
        self.center, self.half_w, self.bevel, self.depth = center, half_w, bevel, depth

    def sample_height(self, u: float) -> float:
        dist = abs(frac(u) - self.center)
        if dist <= self.half_w:
            return saturate(1.0 - self.depth)
        if self.bevel > POM_EPS and dist < self.half_w + self.bevel:
            return saturate(lerp(1.0 - self.depth, 1.0, (dist - self.half_w) / self.bevel))
        return 1.0


class SyntheticSineField:
    def __init__(self, frequency: float = 2.0, amplitude: float = 0.90):
        self.frequency, self.amplitude = frequency, amplitude

    def sample_height(self, u: float) -> float:
        return saturate(0.5 + 0.5 * self.amplitude * math.sin(2.0 * POM_PI * self.frequency * u))


class HeightCachePyramid1D:
    """1D periodic mirror of the conservative max-height mip pyramid (Tevs et al. 2008)."""
    def __init__(self, field: Callable[[float], float], base_size: int = 256):
        self.base_size = base_size
        mip0 = [field((i + 0.5) / base_size) for i in range(base_size)]
        self.mips: list[list[float]] = [mip0]
        curr = mip0
        while len(curr) > 1:
            curr = [max(curr[2 * i], curr[2 * i + 1]) for i in range(len(curr) // 2)]
            self.mips.append(curr)
        self.mip_count = len(self.mips)

    def sample_bilinear(self, u: float, mip: int = 0) -> float:
        arr = self.mips[min(mip, self.mip_count - 1)]
        dim = len(arr)
        fc = frac(u) * dim - 0.5
        i0 = int(math.floor(fc))
        f = fc - i0
        mask = dim - 1
        return saturate(lerp(arr[i0 & mask], arr[(i0 + 1) & mask], f))

    def sample_max_cell(self, u: float, mip: int) -> float:
        arr = self.mips[min(mip, self.mip_count - 1)]
        return saturate(arr[min(int(frac(u) * len(arr)), len(arr) - 1)])


def pom_grazing_fade(ndotv: float, fade_start: float, fade_end: float) -> float:
    if fade_start <= 0.0 or fade_start <= fade_end:
        return 1.0
    t = saturate((ndotv - fade_end) / max(fade_start - fade_end, POM_EPS))
    return t * t * (3.0 - 2.0 * t)


def pom_parallax_span_1d(vx: float, vz: float, p: PomParams) -> tuple[float, float]:
    vz_c = max(vz, POM_EPS)
    gw = pom_grazing_fade(vz_c, p.grazing_fade_start, p.grazing_fade_end)
    ratio = vx / vz_c
    if p.max_parallax_ratio > 0.0 and abs(ratio) > p.max_parallax_ratio:
        ratio = math.copysign(p.max_parallax_ratio, ratio)
    return ratio * (p.height_scale * gw), gw


def pom_step_count(ndot: float, lo: int, hi: int) -> int:
    return max(1, int(round(lerp(float(hi), float(lo), saturate(ndot)))))


def exact_ground_truth(field_fn: Callable[[float], float], u0: float, vx: float, vz: float, hscale: float) -> tuple[float, float]:
    span = (vx / max(vz, POM_EPS)) * hscale
    if 1.0 - saturate(field_fn(u0)) <= 1e-12:
        return u0, 0.0
    prev_t = 0.0
    for i in range(1, 4097):
        t = i / 4096.0
        if t >= 1.0 - saturate(field_fn(u0 - span * t)):
            lo, hi = prev_t, t
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if mid < 1.0 - saturate(field_fn(u0 - span * mid)):
                    lo = mid
                else:
                    hi = mid
            tf = 0.5 * (lo + hi)
            return u0 - span * tf, tf
        prev_t = t
    return u0 - span, 1.0


def eval_soft_shadow(sample_fn: Callable[[float], float], hit_u: float, hit_h: float, lx: float, lz: float, p: PomParams) -> tuple[float, int]:
    if lz <= POM_EPS:
        return 0.0, 0
    rem_h = 1.0 - hit_h - p.shadow_bias
    if rem_h <= POM_EPS or p.height_scale <= 0.0:
        return 1.0, 0
    ssteps = pom_step_count(lz, p.shadow_min_steps, p.shadow_max_steps)
    lratio = lx / max(lz, POM_EPS)
    if p.max_parallax_ratio > 0.0 and abs(lratio) > p.max_parallax_ratio:
        lratio = math.copysign(p.max_parallax_ratio, lratio)
    sfrac = 1.0 / ssteps
    sdu = lratio * (p.height_scale * rem_h) * sfrac
    sdh = rem_h * sfrac
    su, rh, mocc = hit_u, hit_h + p.shadow_bias, 0.0
    for s in range(1, ssteps + 1):
        su += sdu
        rh += sdh
        h = saturate(sample_fn(su))
        if h > rh:
            mocc = max(mocc, (h - rh) * (1.0 - s * sfrac) * p.shadow_softness)
    return saturate(1.0 - mocc), ssteps


def run_pom_simple(field_fn: Callable[[float], float], u: float, vx: float, vz: float, p: PomParams) -> PomResult:
    span, gw = pom_parallax_span_1d(vx, vz, p)
    h0 = saturate(field_fn(u))
    return PomResult(u - span * (1.0 - h0), 1.0 - h0, h0, 1.0, gw, 1, 0, 1)


def run_pom_direct(field_fn: Callable[[float], float], u: float, vx: float, vz: float, p: PomParams, binary: bool, light: tuple[float, float] | None = None) -> PomResult:
    span, gw = pom_parallax_span_1d(vx, vz, p)
    if gw <= 1e-4 or p.height_scale <= 0.0:
        h0 = saturate(field_fn(u))
        return PomResult(u, 1.0 - h0, h0, 1.0, gw, 1, 0, 0)
    nsteps = pom_step_count(vz, p.min_steps, p.max_steps)
    layer_step = 1.0 / nsteps
    delta_u = span * layer_step
    curr_d, curr_u, curr_sd = 0.0, u, 1.0 - saturate(field_fn(u))
    evals, steps = 1, 0
    prev_d, prev_sd, prev_u = 0.0, curr_sd, curr_u
    while curr_d < curr_sd and steps < nsteps:
        prev_d, prev_sd, prev_u = curr_d, curr_sd, curr_u
        curr_u -= delta_u
        curr_d += layer_step
        curr_sd = 1.0 - saturate(field_fn(curr_u))
        evals += 1
        steps += 1
    lo_t, hi_t, lo_sd, hi_sd, lo_u, hi_u = prev_d, curr_d, prev_sd, curr_sd, prev_u, curr_u
    if binary and steps > 0 and curr_d >= curr_sd:
        for _ in range(p.binary_steps):
            mid_t, mid_u = 0.5 * (lo_t + hi_t), 0.5 * (lo_u + hi_u)
            mid_sd = 1.0 - saturate(field_fn(mid_u))
            evals += 1
            if mid_t < mid_sd:
                lo_t, lo_sd, lo_u = mid_t, mid_sd, mid_u
            else:
                hi_t, hi_sd, hi_u = mid_t, mid_sd, mid_u
    before_diff, after_diff = lo_sd - lo_t, hi_sd - hi_t
    denom = before_diff - after_diff
    w = saturate(before_diff / denom) if denom > POM_EPS else (0.5 if binary else 0.0)
    fu, fd = lerp(lo_u, hi_u, w), saturate(lerp(lo_t, hi_t, w))
    fh = saturate(1.0 - fd)
    vis = 1.0
    if light is not None:
        vis, sevals = eval_soft_shadow(field_fn, fu, fh, light[0], light[1], p)
        evals += sevals
    return PomResult(fu, fd, fh, vis, gw, evals, 0, steps)


def run_pom_hybrid_cached(
    field_fn: Callable[[float], float],
    cache: HeightCachePyramid1D,
    u: float,
    vx: float,
    vz: float,
    light: tuple[float, float],
    p: PomParams,
    direct_refine: bool,
) -> PomResult:
    span, gw = pom_parallax_span_1d(vx, vz, p)
    if gw <= 1e-4 or p.height_scale <= 0.0:
        h0 = cache.sample_bilinear(u, 0)
        return PomResult(u, 1.0 - h0, h0, 1.0, gw, 0, 1, 0)
    nsteps = pom_step_count(vz, p.min_steps, p.max_steps)
    layer_step = 1.0 / nsteps
    delta_u = span * layer_step
    step_texels = abs(delta_u) * cache.base_size
    coarse_mip = min(int(math.floor(math.log2(step_texels))), cache.mip_count - 1) if step_texels > 2.0 else 0
    curr_d, curr_u, curr_sd = 0.0, u, 1.0 - cache.sample_bilinear(u, 0)
    lookups, steps = 1, 0
    prev_d, prev_sd, prev_u = 0.0, curr_sd, curr_u
    while curr_d < curr_sd and steps < nsteps:
        prev_d, prev_sd, prev_u = curr_d, curr_sd, curr_u
        curr_u -= delta_u
        curr_d += layer_step
        h_mip = cache.sample_max_cell(curr_u, coarse_mip) if coarse_mip > 0 else cache.sample_bilinear(curr_u, 0)
        lookups += 1
        steps += 1
        if coarse_mip > 0 and curr_d >= (1.0 - h_mip):
            curr_h = cache.sample_bilinear(curr_u, 0)
            lookups += 1
        else:
            curr_h = h_mip
        curr_sd = 1.0 - curr_h
    lo_t, hi_t, lo_sd, hi_sd, lo_u, hi_u = prev_d, curr_d, prev_sd, curr_sd, prev_u, curr_u
    evals = 0
    if steps > 0 and curr_d >= curr_sd:
        for _ in range(p.binary_steps):
            mid_t, mid_u = 0.5 * (lo_t + hi_t), 0.5 * (lo_u + hi_u)
            if direct_refine:
                mid_h = saturate(field_fn(mid_u))
                evals += 1
            else:
                mid_h = cache.sample_bilinear(mid_u, 0)
                lookups += 1
            if mid_t < 1.0 - mid_h:
                lo_t, lo_sd, lo_u = mid_t, 1.0 - mid_h, mid_u
            else:
                hi_t, hi_sd, hi_u = mid_t, 1.0 - mid_h, mid_u
    before_diff, after_diff = lo_sd - lo_t, hi_sd - hi_t
    denom = before_diff - after_diff
    w = saturate(before_diff / denom) if denom > POM_EPS else 0.5
    fu, fd = lerp(lo_u, hi_u, w), saturate(lerp(lo_t, hi_t, w))
    fh = saturate(1.0 - fd)
    vis, slookups = eval_soft_shadow(lambda x: cache.sample_bilinear(x, 0), fu, fh, light[0], light[1], p)
    return PomResult(fu, fd, fh, vis, gw, evals, lookups + slookups, steps)


def find_tool(name: str, extra: tuple[str, ...] = ()) -> str | None:
    for cand in (*extra, shutil.which(name)):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def verify_slang_compilation() -> dict:
    slangc = find_tool("slangc", ("/Users/rodrigosouza/.local/bin/slangc",))
    if not slangc:
        raise RuntimeError("slangc not found")
    spirv_val, dxc = find_tool("spirv-val"), find_tool("dxc")
    xcrun = find_tool("xcrun") if platform.system() == "Darwin" else None
    entries = ("cs_eval_pom_variants", "cs_bake_height_cache_mip0", "cs_downsample_max_mip")
    tmp_base = Path(tempfile.gettempdir()) / "bob-runs"
    tmp_base.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="worker-c-pom-", dir=tmp_base))
    report: dict = {"slangc": slangc, "entries": {}, "zero_external_textures": True}
    try:
        for entry in entries:
            info: dict = {}
            msl_out = work_dir / f"{entry}.metal"
            subprocess.run([slangc, str(SLANG_SRC), "-target", "metal", "-entry", entry, "-stage", "compute", "-o", str(msl_out)], check=True, capture_output=True, text=True)
            msl_txt = msl_out.read_text(encoding="utf-8", errors="replace")
            if "texture2d<" in msl_txt or "sampler " in msl_txt:
                report["zero_external_textures"] = False
                raise AssertionError(f"External texture/sampler in Metal MSL ({entry})")
            info["metal_bytes"] = msl_out.stat().st_size
            if xcrun:
                proc = subprocess.run([xcrun, "-sdk", "macosx", "metal", "-c", str(msl_out), "-o", str(work_dir / f"{entry}.air")], capture_output=True, text=True)
                if proc.returncode != 0:
                    raise AssertionError(f"xcrun metal failed ({entry}): {proc.stderr}")
                info["metal_air_ok"] = True

            spv_out = work_dir / f"{entry}.spv"
            subprocess.run([slangc, str(SLANG_SRC), "-target", "spirv", "-entry", entry, "-stage", "compute", "-o", str(spv_out)], check=True, capture_output=True, text=True)
            info["spirv_bytes"] = spv_out.stat().st_size
            if spirv_val:
                proc = subprocess.run([spirv_val, str(spv_out)], capture_output=True, text=True)
                if proc.returncode != 0:
                    raise AssertionError(f"spirv-val failed ({entry}): {proc.stderr}")
                info["spirv_val_ok"] = True

            hlsl_out = work_dir / f"{entry}.hlsl"
            subprocess.run([slangc, str(SLANG_SRC), "-target", "hlsl", "-entry", entry, "-stage", "compute", "-profile", "sm_6_0", "-o", str(hlsl_out)], check=True, capture_output=True, text=True)
            hlsl_txt = hlsl_out.read_text(encoding="utf-8", errors="replace")
            if "Texture2D<" in hlsl_txt or "SamplerState" in hlsl_txt:
                report["zero_external_textures"] = False
                raise AssertionError(f"External texture/sampler in HLSL ({entry})")
            info["hlsl_bytes"] = hlsl_out.stat().st_size
            if dxc:
                dxil_out = work_dir / f"{entry}.dxil"
                subprocess.run([slangc, str(SLANG_SRC), "-target", "dxil", "-entry", entry, "-stage", "compute", "-profile", "sm_6_0", "-o", str(dxil_out)], check=True, capture_output=True, text=True)
                info["dxil_bytes"] = dxil_out.stat().st_size
            else:
                info["dxil_bytes"] = None
            report["entries"][entry] = info
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return report


def run_benchmarks() -> dict:
    hscale, n = 0.05, 256
    us = [(i + 0.5) / n for i in range(n)]
    light = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)))
    fields = {"groove": SyntheticGrooveField(), "sine": SyntheticSineField()}
    out: dict = {"unfaded": {}, "faded_grazing_5deg": {}, "shadow_checks": {}}

    for fname, field in fields.items():
        cache = HeightCachePyramid1D(field.sample_height, base_size=256)
        out["unfaded"][fname] = {}
        for deg in (90, 45, 15, 5):
            vx, vz = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            p_raw = PomParams(height_scale=hscale, grazing_fade_start=0.0, grazing_fade_end=0.0)
            gt = [exact_ground_truth(field.sample_height, u, vx, vz, hscale) for u in us]
            variants = {
                "a_simple": lambda u: run_pom_simple(field.sample_height, u, vx, vz, p_raw),
                "b_adaptive": lambda u: run_pom_direct(field.sample_height, u, vx, vz, p_raw, False),
                "c_adaptive_binary": lambda u: run_pom_direct(field.sample_height, u, vx, vz, p_raw, True),
                "d_self_shadow": lambda u: run_pom_direct(field.sample_height, u, vx, vz, p_raw, True, light),
                "e_hybrid_cache": lambda u: run_pom_hybrid_cached(field.sample_height, cache, u, vx, vz, light, p_raw, True),
                "e_pure_cache": lambda u: run_pom_hybrid_cached(field.sample_height, cache, u, vx, vz, light, p_raw, False),
            }
            stats = {}
            for vname, fn in variants.items():
                rs = [fn(u) for u in us]
                d_err = [abs(rs[i].hit_depth - gt[i][1]) for i in range(n)]
                u_err = [abs(rs[i].displaced_u - gt[i][0]) for i in range(n)]
                stats[vname] = {
                    "depth_mae": round(sum(d_err) / n, 6),
                    "depth_max_err": round(max(d_err), 6),
                    "uv_mae": round(sum(u_err) / n, 6),
                    "avg_field_evals": round(sum(r.field_evals for r in rs) / n, 2),
                    "max_field_evals": max(r.field_evals for r in rs),
                    "avg_cache_lookups": round(sum(r.cache_lookups for r in rs) / n, 2),
                    "avg_visibility": round(sum(r.visibility for r in rs) / n, 4),
                }
            out["unfaded"][fname][str(deg)] = stats

        vx5, vz5 = math.cos(math.radians(5.0)), math.sin(math.radians(5.0))
        p_fade = PomParams(height_scale=hscale, grazing_fade_start=0.20, grazing_fade_end=0.05)
        out["faded_grazing_5deg"][fname] = {
            vname: {
                "grazing_weight": round(fn(0.5).grazing_weight, 4),
                "max_uv_offset": round(max(abs(fn(u).displaced_u - u) for u in us), 5),
                "avg_uv_offset": round(sum(abs(fn(u).displaced_u - u) for u in us) / n, 5),
            }
            for vname, fn in (
                ("a_simple", lambda u: run_pom_simple(field.sample_height, u, vx5, vz5, p_fade)),
                ("b_adaptive", lambda u: run_pom_direct(field.sample_height, u, vx5, vz5, p_fade, False)),
                ("c_adaptive_binary", lambda u: run_pom_direct(field.sample_height, u, vx5, vz5, p_fade, True)),
            )
        }

    g = fields["groove"]
    p_sh = PomParams(height_scale=hscale, grazing_fade_start=0.20, grazing_fade_end=0.05)
    out["shadow_checks"] = {
        "top_plateau_vis": round(run_pom_direct(g.sample_height, 0.10, 0.0, 1.0, p_sh, True, light).visibility, 4),
        "groove_near_wall_vis": round(run_pom_direct(g.sample_height, 0.58, 0.0, 1.0, p_sh, True, light).visibility, 4),
        "groove_open_floor_vis": round(run_pom_direct(g.sample_height, 0.42, 0.0, 1.0, p_sh, True, light).visibility, 4),
        "below_horizon_vis": round(run_pom_direct(g.sample_height, 0.50, 0.0, 1.0, p_sh, True, (1.0, -0.1)).visibility, 4),
    }
    return out


def assert_invariants(compile_rep: dict, bench: dict) -> None:
    assert compile_rep["zero_external_textures"] and len(compile_rep["entries"]) == 3
    for fname in ("groove", "sine"):
        for v in ("a_simple", "b_adaptive", "c_adaptive_binary", "d_self_shadow"):
            assert bench["unfaded"][fname]["90"][v]["depth_mae"] < 1e-4
        for deg in ("45", "15"):
            a = bench["unfaded"][fname][deg]["a_simple"]["depth_mae"]
            b = bench["unfaded"][fname][deg]["b_adaptive"]["depth_mae"]
            c = bench["unfaded"][fname][deg]["c_adaptive_binary"]["depth_mae"]
            assert c <= b + 1e-6 and c < a and c < 0.005
        d15 = bench["unfaded"][fname]["15"]["d_self_shadow"]["avg_field_evals"]
        eh15 = bench["unfaded"][fname]["15"]["e_hybrid_cache"]["avg_field_evals"]
        ep15 = bench["unfaded"][fname]["15"]["e_pure_cache"]["avg_field_evals"]
        assert ep15 == 0.0 and eh15 <= d15 * 0.30
        assert bench["unfaded"][fname]["5"]["e_hybrid_cache"]["depth_max_err"] < 0.005
        assert 0.0 < bench["faded_grazing_5deg"][fname]["c_adaptive_binary"]["grazing_weight"] < 0.25
    sc = bench["shadow_checks"]
    assert sc["top_plateau_vis"] == 1.0 and sc["groove_near_wall_vis"] < 0.85
    assert sc["groove_open_floor_vis"] > sc["groove_near_wall_vis"] and sc["below_horizon_vis"] == 0.0


def main() -> int:
    compile_rep = verify_slang_compilation()
    bench = run_benchmarks()
    assert_invariants(compile_rep, bench)
    print("=== WORKER C: SLANGC COMPILATION ===")
    print(json.dumps(compile_rep, indent=2))
    print("\n=== WORKER C: ACCURACY & EVAL BENCHMARKS ===")
    print(json.dumps(bench, indent=2))
    print("\nALL WORKER C CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
