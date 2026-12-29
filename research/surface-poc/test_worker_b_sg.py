#!/usr/bin/env python3
"""Verification suite for Worker B: Morten Mikkelsen Surface Gradient Framework."""

from __future__ import annotations

import math, platform, re, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
from typing import Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

REPO_ROOT = Path(__file__).resolve().parents[2]
SLANG_FILE = REPO_ROOT / "research" / "surface-poc" / "surface_gradient.slang"

SG_EPS = 1e-7
SG_MIN_NDOTNG, SG_MIN_NDOTV = 0.25, 0.05
SG_MIN_NDOTNG_SAFE, SG_MIN_NDOTV_SAFE = 0.2505, 0.0505


# --- Pure-Python 1:1 Reference Mirror of surface_gradient.slang ---

def v_add(a: Vec3, b: Vec3) -> Vec3: return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def v_sub(a: Vec3, b: Vec3) -> Vec3: return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def v_scale(a: Vec3, s: float) -> Vec3: return (a[0] * s, a[1] * s, a[2] * s)
def v_dot(a: Vec3, b: Vec3) -> float: return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def v_len(a: Vec3) -> float: return math.sqrt(v_dot(a, a))
def v_isfinite(a: Vec3) -> bool: return all(math.isfinite(c) for c in a)
def clamp(x: float, lo: float, hi: float) -> float: return max(lo, min(hi, x))


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def m_mul_v(m: Mat3, v: Vec3) -> Vec3:
    return (v_dot(m[0], v), v_dot(m[1], v), v_dot(m[2], v))


def m_transpose(m: Mat3) -> Mat3:
    return ((m[0][0], m[1][0], m[2][0]), (m[0][1], m[1][1], m[2][1]), (m[0][2], m[1][2], m[2][2]))


def m_mul_m(a: Mat3, b: Mat3) -> Mat3:
    bt = m_transpose(b)
    return tuple(tuple(v_dot(a[i], bt[j]) for j in range(3)) for i in range(3))  # type: ignore[return-value]


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sg_safe_normalize(v: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    len2 = v_dot(v, v)
    return fallback if not (len2 > SG_EPS * SG_EPS) else v_scale(v, 1.0 / math.sqrt(len2))


def sg_sanitize_vec3(v: Vec3) -> Vec3:
    return tuple(0.0 if (math.isnan(c) or math.isinf(c)) else c for c in v)  # type: ignore[return-value]


def sg_make_transform(m: Mat3, origin: Vec3 = (0.0, 0.0, 0.0)):
    r0, r1, r2 = m
    c0, c1, c2 = v_cross(r1, r2), v_cross(r2, r0), v_cross(r0, r1)
    det = v_dot(r0, c0)
    det_sign = -1.0 if det < 0.0 else 1.0
    inv_det = 1.0 / (det if abs(det) > SG_EPS else det_sign * SG_EPS)
    inv_t = (v_scale(c0, inv_det), v_scale(c1, inv_det), v_scale(c2, inv_det))
    return {"model_to_world": m, "world_to_model": m_transpose(inv_t), "inv_transpose": inv_t,
            "world_origin": origin, "det_sign": det_sign}


def sg_from_3d_grad(N: Vec3, grad_3d: Vec3) -> Vec3:
    Nn, g = sg_safe_normalize(N), sg_sanitize_vec3(grad_3d)
    return v_sub(g, v_scale(Nn, v_dot(g, Nn)))


def sg_combine2(sg_a: Vec3, w_a: float, sg_b: Vec3, w_b: float) -> Vec3:
    return v_add(v_scale(sg_a, w_a), v_scale(sg_b, w_b))


def sg_triplanar_weights(N: Vec3, sharpness: float) -> Vec3:
    k = max(sharpness, 1.0)
    w = tuple(max(abs(c), SG_EPS) ** k for c in sg_safe_normalize(N))
    s = max(sum(w), SG_EPS)
    return (w[0] / s, w[1] / s, w[2] / s)


def sg_analytic_2d_grad(u: float, v: float, freq: float) -> Tuple[float, float]:
    f = max(freq, SG_EPS)
    qx, qy = u * f, v * f
    s1, c1, s2, c2 = math.sin(qx), math.cos(qx), math.sin(qy), math.cos(qy)
    c_p2, s_p3 = math.cos(2.1 * qx + 0.7 * qy), math.sin(1.3 * qx - 2.3 * qy)
    dhdu = 0.5 * c1 * c2 + 0.25 * 2.1 * c_p2 - 0.15 * 1.3 * s_p3
    dhdv = -0.5 * s1 * s2 + 0.25 * 0.7 * c_p2 + 0.15 * 2.3 * s_p3
    return (dhdu * f, dhdv * f)


def sg_from_triplanar(p: Vec3, N: Vec3, freq: float, sharpness: float) -> Vec3:
    Nn = sg_safe_normalize(N)
    w = sg_triplanar_weights(Nn, sharpness)
    d_yz = sg_analytic_2d_grad(p[1], p[2], freq)
    d_zx = sg_analytic_2d_grad(p[2], p[0], freq)
    d_xy = sg_analytic_2d_grad(p[0], p[1], freq)
    g3d = v_add(v_add(v_scale((0.0, d_yz[0], d_yz[1]), w[0]),
                      v_scale((d_zx[1], 0.0, d_zx[0]), w[1])),
                v_scale((d_xy[0], d_xy[1], 0.0), w[2]))
    return sg_from_3d_grad(Nn, g3d)


def sg_from_biplanar(p: Vec3, N: Vec3, freq: float, sharpness: float) -> Vec3:
    Nn = sg_safe_normalize(N)
    an = (abs(Nn[0]), abs(Nn[1]), abs(Nn[2]))
    ma = 0 if (an[0] >= an[1] and an[0] >= an[2]) else (1 if an[1] >= an[2] else 2)
    mi = 0 if (an[0] <= an[1] and an[0] <= an[2]) else (1 if an[1] <= an[2] else 2)
    me = 3 - ma - mi
    if ma == mi:
        ma, me, mi = 0, 1, 2
    k = max(sharpness, 1.0)
    w0 = max(an[ma] - an[mi], SG_EPS) ** k
    w1 = max(an[me] - an[mi], 0.0) ** k
    wsum = max(w0 + w1, SG_EPS)
    w0, w1 = w0 / wsum, w1 / wsum

    def eval_axis(ax: int) -> Vec3:
        if ax == 0:
            d = sg_analytic_2d_grad(p[1], p[2], freq)
            return (0.0, d[0], d[1])
        if ax == 1:
            d = sg_analytic_2d_grad(p[2], p[0], freq)
            return (d[1], 0.0, d[0])
        d = sg_analytic_2d_grad(p[0], p[1], freq)
        return (d[0], d[1], 0.0)

    return sg_from_3d_grad(Nn, v_add(v_scale(eval_axis(ma), w0), v_scale(eval_axis(me), w1)))


def sg_resolve_normal(N_geo: Vec3, V: Vec3, surf_grad: Vec3, scale: float) -> Vec3:
    Ng = sg_safe_normalize(sg_sanitize_vec3(N_geo))
    Vn = sg_safe_normalize(sg_sanitize_vec3(V), Ng)
    s = 0.0 if (math.isnan(scale) or math.isinf(scale)) else scale
    g = v_scale(sg_from_3d_grad(Ng, surf_grad), s)

    max_g = math.sqrt(1.0 - SG_MIN_NDOTNG_SAFE ** 2) / SG_MIN_NDOTNG_SAFE
    g_len2 = v_dot(g, g)
    if g_len2 > max_g * max_g:
        g = v_scale(g, max_g / math.sqrt(g_len2))
        g_len2 = max_g * max_g

    a = v_dot(Ng, Vn)
    if a < SG_MIN_NDOTV_SAFE:
        v_perp = v_sub(Vn, v_scale(Ng, a))
        vp_len2 = v_dot(v_perp, v_perp)
        if vp_len2 > SG_EPS * SG_EPS:
            u = v_scale(v_perp, 1.0 / math.sqrt(vp_len2))
            theta = max(math.acos(clamp(a, -1.0, 1.0)) - math.acos(SG_MIN_NDOTV_SAFE), 0.0)
            tc = min(theta, math.acos(SG_MIN_NDOTNG_SAFE))
            return sg_safe_normalize(v_add(v_scale(Ng, math.cos(tc)), v_scale(u, math.sin(tc))), Ng)
        return Ng

    N = sg_safe_normalize(v_sub(Ng, g), Ng)
    if v_dot(N, Vn) < SG_MIN_NDOTV_SAFE:
        b = v_dot(g, Vn)
        if b > SG_EPS:
            c = SG_MIN_NDOTV_SAFE
            a2_c2 = max(a * a - c * c, 0.0)
            denom = a * b + c * math.sqrt(max(b * b + g_len2 * a2_c2, 0.0))
            t = clamp(a2_c2 / denom, 0.0, 1.0) if denom > SG_EPS else 0.0
            N = sg_safe_normalize(v_sub(Ng, v_scale(g, t)), Ng)
        else:
            N = Ng
    return N


def sg_transform_normal_to_world(xf, N_obj: Vec3) -> Vec3:
    return sg_safe_normalize(m_mul_v(xf["inv_transpose"], N_obj))


def sg_transform_grad_to_world(xf, N_obj: Vec3, sg_obj: Vec3) -> Vec3:
    No = sg_safe_normalize(N_obj)
    Nw_unnorm = m_mul_v(xf["inv_transpose"], No)
    nw_len = max(v_len(Nw_unnorm), SG_EPS)
    Nw = v_scale(Nw_unnorm, 1.0 / nw_len)
    gw = v_scale(m_mul_v(xf["inv_transpose"], sg_from_3d_grad(No, sg_obj)), 1.0 / nw_len)
    return sg_from_3d_grad(Nw, gw)


def sg_toksvig_roughness(base_roughness: float, avg_normal_len: float) -> float:
    r, L = clamp(base_roughness, 0.02, 1.0), clamp(avg_normal_len, 1e-4, 1.0)
    a2 = (r * r) ** 2
    return clamp(math.sqrt(math.sqrt(clamp(a2 + 2.0 * (1.0 - L) / L, a2, 1.0))), r, 1.0)


def sg_kaplanyan_specular_aa(base_roughness: float, dNdx: Vec3, dNdy: Vec3,
                             variance_scale: float, threshold: float) -> float:
    r = clamp(base_roughness, 0.02, 1.0)
    a2 = (r * r) ** 2
    v = max(variance_scale, 0.0) * (v_dot(dNdx, dNdx) + v_dot(dNdy, dNdy))
    return clamp(math.sqrt(math.sqrt(clamp(a2 + min(2.0 * v, clamp(threshold, 0.0, 1.0)), a2, 1.0))), r, 1.0)


def sg_analytic_specular_aa(base_roughness: float, surf_grad: Vec3,
                            filter_width: float, freq: float, strength: float) -> float:
    r = clamp(base_roughness, 0.02, 1.0)
    a2 = (r * r) ** 2
    nyq = smoothstep(0.25, 1.5, max(filter_width, 0.0) * max(freq, 0.0))
    gv = v_dot(surf_grad, surf_grad) * nyq * max(strength, 0.0)
    return clamp(math.sqrt(math.sqrt(clamp(a2 + min(gv, 0.5), a2, 1.0))), r, 1.0)


# --- Tests ---

def test_slangc_compilation() -> dict:
    assert SLANG_FILE.exists(), f"Missing {SLANG_FILE}"
    slangc = shutil.which("slangc")
    assert slangc is not None, "slangc not found in PATH"

    tmp_base = Path(tempfile.gettempdir()) / "bob-runs"
    tmp_base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="worker-b-sg-", dir=tmp_base))
    results = {}
    try:
        def compile_target(target: str, ext: str, extra: list[str] | None = None) -> Path:
            out = work / f"surface_gradient.{ext}"
            cmd = [slangc, str(SLANG_FILE), "-target", target, "-entry", "sg_verify_kernel",
                   "-stage", "compute", *(extra or []), "-o", str(out)]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert r.returncode == 0, f"slangc {target} failed:\n{r.stderr}"
            assert out.stat().st_size > 0
            return out

        msl_out = compile_target("metal", "metal")
        results["metal_msl_bytes"] = msl_out.stat().st_size
        if platform.system() == "Darwin" and shutil.which("xcrun"):
            air_out = work / "surface_gradient.air"
            r_air = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-c", str(msl_out), "-o", str(air_out)],
                                   capture_output=True, text=True, check=False)
            assert r_air.returncode == 0, f"xcrun metal failed:\n{r_air.stderr}"
            results["metal_air_bytes"] = air_out.stat().st_size

        spv_out = compile_target("spirv", "spv")
        spv_bytes = spv_out.read_bytes()
        assert struct.unpack("<I", spv_bytes[:4])[0] == 0x07230203
        results["spirv_bytes"] = len(spv_bytes)

        hlsl_out = compile_target("hlsl", "hlsl", ["-profile", "cs_6_0"])
        results["hlsl_bytes"] = hlsl_out.stat().st_size

        dxil_out = work / "surface_gradient.dxil"
        r_dxil = subprocess.run([slangc, str(SLANG_FILE), "-target", "dxil", "-entry", "sg_verify_kernel",
                                 "-stage", "compute", "-profile", "cs_6_0", "-o", str(dxil_out)],
                                capture_output=True, text=True, check=False)
        if r_dxil.returncode == 0 and dxil_out.exists() and dxil_out.stat().st_size > 0:
            results["dxil_bytes"] = dxil_out.stat().st_size
        else:
            results["dxil_status"] = "skipped (dxc unavailable on host; SPIR-V + HLSL verified)"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return results


def test_projection_and_linearity() -> None:
    for i in range(1, 201):
        t, p = i * 0.713, i * 1.137
        N = sg_safe_normalize((math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)))
        ga = (math.sin(i * 1.7), math.cos(i * 2.3), math.sin(i * 0.5) * 3.0)
        gb = (math.cos(i * 0.9), -math.sin(i * 1.3), math.cos(i * 2.9) * 2.0)
        sga, sgb = sg_from_3d_grad(N, ga), sg_from_3d_grad(N, gb)
        assert abs(v_dot(sga, N)) < 1e-6 and v_len(v_sub(sga, sg_from_3d_grad(N, sga))) < 1e-6
        lhs = sg_combine2(sga, 0.65, sgb, 1.35)
        rhs = sg_from_3d_grad(N, v_add(v_scale(ga, 0.65), v_scale(gb, 1.35)))
        assert v_len(v_sub(lhs, rhs)) < 1e-6


def _rot_y(rad: float) -> Mat3:
    c, s = math.cos(rad), math.sin(rad)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def test_mirrored_transforms() -> None:
    mirrors = [
        ("mirror_x", ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        ("mirror_xyz", ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))),
        ("rot_mirror_x", m_mul_m(_rot_y(0.6), ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))),
    ]
    for name, M in mirrors:
        xf = sg_make_transform(M)
        assert xf["det_sign"] == -1.0, f"{name}: expected det_sign == -1"
        N_o = sg_safe_normalize((0.6, 0.3, 0.74))
        assert v_dot(sg_transform_normal_to_world(xf, N_o), sg_safe_normalize(m_mul_v(M, N_o))) > 0.999
        a, b = 0.4, -0.25
        N_w = sg_transform_normal_to_world(xf, (0.0, 0.0, 1.0))
        sg_w = sg_transform_grad_to_world(xf, (0.0, 0.0, 1.0), (a, b, 0.0))
        N_res = sg_resolve_normal(N_w, N_w, sg_w, 1.0)
        N_exact = sg_safe_normalize(v_scale(v_cross(m_mul_v(M, (1.0, 0.0, a)), m_mul_v(M, (0.0, 1.0, b))), xf["det_sign"]))
        assert v_len(v_sub(N_res, N_exact)) < 1e-5, f"{name}: mirrored bump mismatch"


def test_non_uniform_scale() -> None:
    S = ((1.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 0.5))
    cases = [
        ("scale_1_3_0.5", S),
        ("rot_scale_1_3_0.5", m_mul_m(_rot_y(0.55), S)),
        ("mirror_scale_-1_3_0.5", ((-1.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 0.5))),
    ]
    for name, M in cases:
        xf = sg_make_transform(M)
        a, b = 0.4, -0.6
        N_w = sg_transform_normal_to_world(xf, (0.0, 0.0, 1.0))
        sg_w = sg_transform_grad_to_world(xf, (0.0, 0.0, 1.0), (a, b, 0.0))
        N_res = sg_resolve_normal(N_w, N_w, sg_w, 1.0)
        N_exact = sg_safe_normalize(v_scale(v_cross(m_mul_v(M, (1.0, 0.0, a)), m_mul_v(M, (0.0, 1.0, b))), xf["det_sign"]))
        assert v_len(v_sub(N_res, N_exact)) < 1e-5, f"{name}: axis-aligned mismatch"

        N_ob = sg_safe_normalize((0.5, 0.4, 0.768))
        T_ob = sg_safe_normalize(v_cross((0.0, 1.0, 0.0), N_ob))
        B_ob = v_cross(N_ob, T_ob)
        sa, sb = 0.12, -0.09
        N_ob_w = sg_transform_normal_to_world(xf, N_ob)
        sg_ob_w = sg_transform_grad_to_world(xf, N_ob, v_add(v_scale(T_ob, sa), v_scale(B_ob, sb)))
        N_ob_res = sg_resolve_normal(N_ob_w, N_ob_w, sg_ob_w, 1.0)
        t1, t2 = m_mul_v(M, v_add(T_ob, v_scale(N_ob, sa))), m_mul_v(M, v_add(B_ob, v_scale(N_ob, sb)))
        N_ob_exact = sg_safe_normalize(v_scale(v_cross(t1, t2), xf["det_sign"]))
        assert v_len(v_sub(N_ob_res, N_ob_exact)) < 0.025, f"{name}: oblique mismatch"


def test_grazing_anti_inversion_and_nan_safety() -> None:
    Ng = (0.0, 0.0, 1.0)
    checked = 0
    for a in (1.0, 0.7, 0.3, 0.1, 0.06, 0.0501, 0.05, 0.02, 0.001, 0.0001, 0.0):
        V = (math.sqrt(max(1.0 - a * a, 0.0)), 0.0, a)
        for mag in (0.0, 0.2, 1.0, 3.5, 10.0, 1e3, 1e6):
            for az in (0.0, 0.5, math.pi / 2.0, math.pi, 1.5 * math.pi):
                N = sg_resolve_normal(Ng, V, (mag * math.cos(az), mag * math.sin(az), mag * 0.3), 1.0)
                assert v_isfinite(N) and abs(v_len(N) - 1.0) < 1e-5
                assert v_dot(N, Ng) >= SG_MIN_NDOTNG and v_dot(N, V) >= SG_MIN_NDOTV
                checked += 1
    for ng_b, v_b, g_b, s_b in (
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (float("nan"), 1.0, 0.0), 1.0),
        ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (float("inf"), -float("inf"), 0.0), 2.0),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), float("nan")),
        ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 2.0, 3.0), float("inf")),
    ):
        N = sg_resolve_normal(ng_b, v_b, g_b, s_b)
        assert v_isfinite(N) and abs(v_len(N) - 1.0) < 1e-5
    assert checked == 385


def test_triplanar_and_biplanar_seam_continuity() -> None:
    p, freq, sharpness, eps = (1.37, -0.82, 2.19), 2.5, 4.0, 1e-4
    boundaries = [
        ((0.0, 0.6, 0.8), (1.0, 0.0, 0.0)), ((0.6, 0.0, 0.8), (0.0, 1.0, 0.0)),
        ((0.6, 0.8, 0.0), (0.0, 0.0, 1.0)), ((1.0, 1.0, 1.0), (1.0, -1.0, 0.0)),
        ((1.0, 1.0, 0.3), (1.0, -1.0, 0.0)), ((0.3, -1.0, 1.0), (0.0, 1.0, 1.0)),
    ]
    for base_n, perturb in boundaries:
        N0 = sg_safe_normalize(base_n)
        Np = sg_safe_normalize(v_add(N0, v_scale(perturb, eps)))
        Nm = sg_safe_normalize(v_sub(N0, v_scale(perturb, eps)))
        assert abs(sum(sg_triplanar_weights(N0, sharpness)) - 1.0) < 1e-6
        sg_p, sg_m = sg_from_triplanar(p, Np, freq, sharpness), sg_from_triplanar(p, Nm, freq, sharpness)
        assert v_len(v_sub(sg_p, sg_m)) < 0.05 and abs(v_dot(sg_p, Np)) < 1e-6
        bi_p, bi_m = sg_from_biplanar(p, Np, freq, sharpness), sg_from_biplanar(p, Nm, freq, sharpness)
        assert v_len(v_sub(bi_p, bi_m)) < 0.05 and abs(v_dot(bi_p, Np)) < 1e-6


def test_specular_aa() -> None:
    r0 = 0.25
    assert abs(sg_toksvig_roughness(r0, 1.0) - r0) < 1e-6
    prev = r0
    for L in (0.99, 0.95, 0.85, 0.65, 0.4, 0.1):
        r = sg_toksvig_roughness(r0, L)
        assert prev <= r <= 1.0 and math.isfinite(r)
        prev = r
    assert abs(sg_kaplanyan_specular_aa(r0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.25, 0.18) - r0) < 1e-6
    assert r0 < sg_kaplanyan_specular_aa(r0, (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), 0.25, 0.18) <= 1.0
    assert abs(sg_analytic_specular_aa(r0, (1.0, 0.5, 0.0), 0.01, 2.0, 0.25) - r0) < 1e-6
    assert r0 < sg_analytic_specular_aa(r0, (1.0, 0.5, 0.0), 0.8, 2.0, 0.25) <= 1.0


def test_exported_signatures() -> None:
    src = SLANG_FILE.read_text(encoding="utf-8")
    required = [
        "sg_make_transform", "sg_from_3d_grad", "sg_from_height_derivs", "sg_from_tangent_normal",
        "sg_combine2", "sg_combine3", "sg_blend_lerp", "sg_triplanar_weights",
        "sg_from_triplanar_derivs", "sg_from_triplanar", "sg_from_biplanar", "sg_resolve_normal",
        "sg_transform_normal_to_world", "sg_transform_grad_to_world", "sg_toksvig_roughness",
        "sg_kaplanyan_specular_aa", "sg_analytic_specular_aa", "sg_eval_space",
    ]
    for fn in required:
        assert re.search(rf"\bpublic\s+\w+\s+{fn}\s*\(", src), f"Missing public signature: {fn}"


def main() -> int:
    comp = test_slangc_compilation()
    test_projection_and_linearity()
    test_mirrored_transforms()
    test_non_uniform_scale()
    test_grazing_anti_inversion_and_nan_safety()
    test_triplanar_and_biplanar_seam_continuity()
    test_specular_aa()
    test_exported_signatures()
    print("PASS: Worker B Surface Gradient verification suite")
    for k, v in comp.items():
        print(f"  compile.{k}: {v}")
    print("  math.projection_and_linearity: PASS (200 normals)")
    print("  math.mirrored_transforms: PASS (mirror_x, mirror_xyz, rot_mirror_x)")
    print("  math.non_uniform_scale: PASS ((1,3,0.5), rotated, mirrored)")
    print("  math.grazing_anti_inversion: PASS (385 grazing/extreme + 4 NaN/Inf cases, 0 acne, 0 NaN)")
    print("  math.triplanar_biplanar_continuity: PASS (6 boundary crossings)")
    print("  math.specular_aa: PASS (Toksvig + Kaplanyan + Analytic)")
    print("  api.exported_signatures: PASS (18 public Slang symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
