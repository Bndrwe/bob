#!/usr/bin/env python3
"""100% CC0-1.0 deterministic synthetic dataset generator for NeDO cloth & soft-body training.

Aligned to the exact 16D feature vector in `src/nedo.rt`:
    [rel(3), vnorm(3), clamp(sdf/diag,-1,1), nc(3), clamp(vel*0.5,-2,2)(3), lyr, g_norm, stiff]
Target delta is clamped to `|delta_c| <= 0.04 * diag` (matching `max_nn_delta` in `src/nedo.rt`).
Zero SMPL / SMPL-X / non-commercial / copyleft assets.
"""
import math
import random
from pathlib import Path

IN_DIM = 16
OUT_DIM = 3
ROOT = Path(__file__).resolve().parents[2]
CC0_MOUNT_OBJ = ROOT / "bench" / "fixtures" / "cc0_mount.obj"


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _clamp(v, lo, hi): return lo if v < lo else (hi if v > hi else v)


def _norm(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-12 else (0.0, 0.0, 1.0)


def _point_tri_closest(p, a, b, c):
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return (a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v)
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return (a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return (b[0] + (c[0] - b[0]) * w, b[1] + (c[1] - b[1]) * w, b[2] + (c[2] - b[2]) * w)
    denom = 1.0 / max(va + vb + vc, 1e-18)
    v, w = vb * denom, vc * denom
    return (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w)


class MeshCollider:
    """Exact triangle-mesh SDF collider loaded from a CC0 OBJ fixture."""

    def __init__(self, obj_path: Path):
        verts, tris = [], []
        for line in obj_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("v "):
                _, x, y, z = line.split()[:4]
                verts.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    tris.append((verts[idx[0]], verts[idx[k]], verts[idx[k + 1]]))
        xs, ys, zs = [v[0] for v in verts], [v[1] for v in verts], [v[2] for v in verts]
        self.lo = (min(xs), min(ys), min(zs))
        self.hi = (max(xs), max(ys), max(zs))
        self.center = ((self.lo[0] + self.hi[0]) * 0.5, (self.lo[1] + self.hi[1]) * 0.5, (self.lo[2] + self.hi[2]) * 0.5)
        span = _sub(self.hi, self.lo)
        self.diag = max(math.sqrt(_dot(span, span)), 1e-6)
        self.tris = [(a, b, c, _norm(_cross(_sub(b, a), _sub(c, a)))) for a, b, c in tris]

    def _inside(self, p):
        if not (self.lo[0] <= p[0] <= self.hi[0] and self.lo[1] <= p[1] <= self.hi[1] and self.lo[2] <= p[2] <= self.hi[2]):
            return False
        py, pz = p[1] + 3.1415926e-9, p[2] + 2.7182818e-9
        hits = 0
        for a, b, c, _ in self.tris:
            d1 = (py - b[1]) * (a[2] - b[2]) - (a[1] - b[1]) * (pz - b[2])
            d2 = (py - c[1]) * (b[2] - c[2]) - (b[1] - c[1]) * (pz - c[2])
            if d1 * d2 < 0.0:
                continue
            d3 = (py - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (pz - a[2])
            if (d1 < 0.0 or d2 < 0.0 or d3 < 0.0) and (d1 > 0.0 or d2 > 0.0 or d3 > 0.0):
                continue
            n = _cross(_sub(b, a), _sub(c, a))
            if abs(n[0]) < 1e-18:
                continue
            x = a[0] - (n[1] * (py - a[1]) + n[2] * (pz - a[2])) / n[0]
            if x > p[0]:
                hits += 1
        return (hits % 2) == 1

    def query(self, p):
        best_d2, best_q, best_n = 1e30, self.center, (0.0, 0.0, 1.0)
        for a, b, c, tn in self.tris:
            q = _point_tri_closest(p, a, b, c)
            d = _sub(p, q)
            d2 = _dot(d, d)
            if d2 < best_d2:
                best_d2, best_q, best_n = d2, q, tn
        dist = math.sqrt(best_d2)
        inside = self._inside(p)
        if dist > 1e-8:
            d = _sub(best_q, p) if inside else _sub(p, best_q)
            dn = (d[0] / dist, d[1] / dist, d[2] / dist)
            out_n = best_n if _dot(dn, best_n) < -0.2 else dn
        else:
            out_n = best_n
        return (-dist if inside else dist), out_n

    def sample_point(self, rng: random.Random, offset: float, zone: str):
        pool = [t for t in self.tris if t[3][2] >= -0.05] if zone in ("cape", "cushion") else self.tris
        a, b, c, tn = pool[rng.randrange(len(pool))]
        u, v = rng.random(), rng.random()
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        w = 1.0 - u - v
        s = (a[0] * w + b[0] * u + c[0] * v, a[1] * w + b[1] * u + c[1] * v, a[2] * w + b[2] * u + c[2] * v)
        p = (s[0] + tn[0] * offset, s[1] + tn[1] * offset, s[2] + tn[2] * offset)
        return (p, *self.query(p))


def _cyl_sdf(p, cx, cy, cz, r, hh):
    qx, qy, qz = p[0] - cx, p[1] - cy, p[2] - cz
    rho = math.hypot(qx, qy)
    dr, dz = rho - r, abs(qz) - hh
    if dr > 0.0 and dz > 0.0:
        d = math.hypot(dr, dz)
        nx = (qx / rho) * (dr / d) if rho > 1e-9 else 0.0
        ny = (qy / rho) * (dr / d) if rho > 1e-9 else 0.0
        nz = math.copysign(dz / d, qz)
        return d, (nx, ny, nz)
    if dr > dz:
        n = (qx / rho, qy / rho, 0.0) if rho > 1e-9 else (1.0, 0.0, 0.0)
        return dr, n
    return dz, (0.0, 0.0, 1.0 if qz >= 0.0 else -1.0)


def _sphere_sdf(p, cx, cy, cz, r):
    dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    n = (dx / d, dy / d, dz / d) if d > 1e-9 else (0.0, 0.0, 1.0)
    return d - r, n


class AnalyticCollider:
    """Analytical CC0 colliders: sphere, cylinder, and procedural bust/shoulders."""

    def __init__(self, kind: str):
        self.kind = kind
        if kind == "sphere":
            self.center, self.diag = (0.0, 0.0, 0.30), 2.0 * math.sqrt(3.0) * 0.28
        elif kind == "cylinder":
            self.center, self.diag = (0.0, 0.0, 0.30), math.sqrt(0.44 * 0.44 * 2.0 + 0.56 * 0.56)
        else:  # bust / shoulders
            self.center, self.diag = (0.0, 0.0, 0.35), math.sqrt(0.68 * 0.68 + 0.44 * 0.44 + 0.72 * 0.72)

    def query(self, p):
        if self.kind == "sphere":
            return _sphere_sdf(p, 0.0, 0.0, 0.30, 0.28)
        if self.kind == "cylinder":
            return _cyl_sdf(p, 0.0, 0.0, 0.30, 0.22, 0.28)
        parts = [
            _cyl_sdf(p, 0.0, 0.0, 0.22, 0.18, 0.22),
            _sphere_sdf(p, 0.0, 0.0, 0.48, 0.22),
            _sphere_sdf(p, -0.20, 0.0, 0.38, 0.14),
            _sphere_sdf(p, 0.20, 0.0, 0.38, 0.14),
        ]
        return min(parts, key=lambda item: item[0])

    def sample_point(self, rng: random.Random, offset: float, zone: str):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        if self.kind == "sphere":
            phi_hi = math.pi * (0.58 if zone in ("cape", "cushion") else 0.88)
            phi = rng.uniform(0.05, phi_hi)
            nx, ny, nz = math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi)
            rad = 0.28 + offset
            p = (nx * rad, ny * rad, 0.30 + nz * rad)
        elif self.kind == "cylinder":
            if zone in ("cape", "cushion") and rng.random() < 0.45:
                r = math.sqrt(rng.random()) * 0.22
                p = (r * math.cos(theta), r * math.sin(theta), 0.58 + offset)
            else:
                z = rng.uniform(0.05, 0.56) if zone != "skirt" else rng.uniform(0.04, 0.34)
                rad = 0.22 + offset
                p = (rad * math.cos(theta), rad * math.sin(theta), z)
        else:  # bust / shoulders
            pick = rng.random()
            if pick < 0.42 or zone in ("cape", "cushion"):
                phi = rng.uniform(0.06, math.pi * 0.62)
                sx = rng.choice((-0.20, 0.0, 0.20)) if pick > 0.20 else 0.0
                r0, cz = (0.14, 0.38) if sx != 0.0 else (0.22, 0.48)
                nx, ny, nz = math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi)
                p = (sx + nx * (r0 + offset), ny * (r0 + offset), cz + nz * (r0 + offset))
            else:
                z = rng.uniform(0.04, 0.42)
                rad = 0.18 + offset
                p = (rad * math.cos(theta), rad * math.sin(theta), z)
        sdf, nc = self.query(p)
        return p, sdf, nc


def _make_colliders():
    cols = [AnalyticCollider("sphere"), AnalyticCollider("bust"), AnalyticCollider("cylinder")]
    if CC0_MOUNT_OBJ.exists():
        cols.append(MeshCollider(CC0_MOUNT_OBJ))
    return cols


def _build_sample(rng: random.Random, collider, is_cloth: bool, subtype: str):
    diag = collider.diag
    lyr = float(rng.randint(0, 2)) if is_cloth else 0.0
    margin = 0.004 * diag * (lyr + 1.0)
    if rng.random() < 0.48:
        offset = rng.uniform(-0.025 * diag, 0.028 * diag)
    else:
        offset = rng.uniform(0.028 * diag, 0.12 * diag)
    p, sdf, nc = collider.sample_point(rng, offset, subtype)
    rel = ((p[0] - collider.center[0]) / diag, (p[1] - collider.center[1]) / diag, (p[2] - collider.center[2]) / diag)
    vn = _norm((nc[0] + rng.uniform(-0.18, 0.18), nc[1] + rng.uniform(-0.18, 0.18), nc[2] + rng.uniform(-0.18, 0.18)))
    vx, vy, vz = rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), rng.uniform(-0.42, 0.08)
    g_norm = rng.uniform(0.65, 1.30)
    stiff = rng.uniform(0.55, 0.95) if is_cloth else rng.uniform(0.68, 0.96)

    push = max(0.0, (margin - sdf) * 1.05)
    prox = math.exp(-max(0.0, sdf) / (0.06 * diag))
    # Tangential projection of gravity (0, 0, -1) onto collider tangent plane
    tx, ty, tz = nc[0] * nc[2], nc[1] * nc[2], nc[2] * nc[2] - 1.0
    if is_cloth:
        flow = {"cape": 1.15, "tunic": 0.85, "skirt": 1.05}[subtype]
        slide = (1.0 - stiff) * 0.014 * diag * g_norm * prox * flow
        layer_lift = 0.0020 * diag * lyr * prox
        grav_z = -0.0045 * diag * g_norm * (1.0 - 0.4 * stiff) * (1.0 - prox)
        r_xy = math.hypot(rel[0], rel[1])
        flare = (0.0025 * diag * (1.0 - stiff) * prox) if subtype == "skirt" and r_xy > 1e-4 else 0.0
        fx, fy = (flare * rel[0] / r_xy, flare * rel[1] / r_xy) if flare > 0.0 else (0.0, 0.0)
        dx = nc[0] * (push + layer_lift) + tx * slide + vx * 0.0022 * diag + fx
        dy = nc[1] * (push + layer_lift) + ty * slide + vy * 0.0022 * diag + fy
        dz = nc[2] * (push + layer_lift) + tz * slide + vz * 0.0022 * diag + grav_z
    else:
        sb_scale = {"cushion": 1.20, "saddlebag": 0.90, "elastic_volume": 1.00}[subtype]
        r_xy = math.hypot(rel[0], rel[1])
        rx, ry = (rel[0] / r_xy, rel[1] / r_xy) if r_xy > 1e-4 else (nc[0], nc[1])
        bulge = (1.0 - stiff) * 0.011 * diag * g_norm * prox * sb_scale
        sag = -0.0048 * diag * g_norm * (1.0 - 0.5 * stiff) * (0.35 + 0.65 * (1.0 - prox))
        dx = nc[0] * push + rx * bulge + vx * 0.0018 * diag
        dy = nc[1] * push + ry * bulge + vy * 0.0018 * diag
        dz = nc[2] * push + sag + vz * 0.0018 * diag

    cap = 0.04 * diag
    target = [_clamp(dx, -cap, cap), _clamp(dy, -cap, cap), _clamp(dz, -cap, cap)]
    feat = [
        rel[0], rel[1], rel[2],
        vn[0], vn[1], vn[2],
        _clamp(sdf / diag, -1.0, 1.0),
        nc[0], nc[1], nc[2],
        _clamp(vx * 0.5, -2.0, 2.0),
        _clamp(vy * 0.5, -2.0, 2.0),
        _clamp(vz * 0.5, -2.0, 2.0),
        lyr,
        g_norm,
        stiff,
    ]
    return feat, target, (sdf, margin, nc, diag)


def generate_dataset(family: str, n_samples: int, seed: int, val_ratio: float = 0.2):
    """Generates deterministic CC0 train/val (80/20) datasets for cloth, softbody, or unified."""
    assert family in ("cloth", "softbody", "unified"), f"unknown family: {family}"
    rng = random.Random(seed)
    colliders = _make_colliders()
    cloth_types = ("cape", "tunic", "skirt")
    soft_types = ("cushion", "saddlebag", "elastic_volume")
    records = []
    for i in range(n_samples):
        col = colliders[i % len(colliders)]
        if family == "cloth":
            is_cloth, sub = True, cloth_types[(i // len(colliders)) % len(cloth_types)]
        elif family == "softbody":
            is_cloth, sub = False, soft_types[(i // len(colliders)) % len(soft_types)]
        else:
            is_cloth = (i % 2) == 0
            pool = cloth_types if is_cloth else soft_types
            sub = pool[(i // (2 * len(colliders))) % len(pool)]
        records.append(_build_sample(rng, col, is_cloth, sub))
    rng.shuffle(records)
    n_val = max(1, int(round(n_samples * val_ratio)))
    n_train = max(1, n_samples - n_val)
    tr, va = records[:n_train], records[n_train:] or records[-1:]
    return {
        "x_train": [r[0] for r in tr], "y_train": [r[1] for r in tr], "meta_train": [r[2] for r in tr],
        "x_val": [r[0] for r in va], "y_val": [r[1] for r in va], "meta_val": [r[2] for r in va],
    }


def evaluate_predictions(preds, targets, meta) -> dict:
    """Computes MSE, raw neural penetration rate, and post-hard-push zero-clipping metrics."""
    n = max(1, len(targets))
    sq = 0.0
    raw_clipped = 0
    post_clipped = 0
    raw_min = 1e9
    post_min = 1e9
    for pred, tgt, (sdf, margin, nc, _diag) in zip(preds, targets, meta):
        for c in range(OUT_DIM):
            d = pred[c] - tgt[c]
            sq += d * d
        delta_n = pred[0] * nc[0] + pred[1] * nc[1] + pred[2] * nc[2]
        raw_sdf = sdf + delta_n
        raw_min = min(raw_min, raw_sdf)
        if raw_sdf < 0.0:
            raw_clipped += 1
        post_sdf = margin if raw_sdf < margin else raw_sdf
        post_min = min(post_min, post_sdf)
        if post_sdf < 0.0:
            post_clipped += 1
    return {
        "mse": sq / (n * OUT_DIM),
        "raw_penetration_rate": round(raw_clipped / n, 6),
        "penetration_rate": round(post_clipped / n, 6),
        "raw_min_signed_dist": round(raw_min, 6),
        "min_signed_dist": round(post_min, 6),
        "zero_clipping_rate": round(1.0 - (post_clipped / n), 6),
    }
