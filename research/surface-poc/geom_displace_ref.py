"""High-resolution ground-truth geometric displacement reference (Worker D).

Implements the exact same metric procedural height field as `geom_displacement.slang`
for plane, wall, cube, and sphere primitives with:
  - Watertight shared-edge Loop-topology subdivision (0 cracks / 0 T-junctions)
  - Angle-weighted smoothed geometric normals (shared across cube corners/seams)
  - Conservative AABB expansion ([h_min, h_max])
  - Analytical surface-gradient normal recomputation + geometric vertex normals
  - Collision vs visual displacement separation contract

Pure Python stdlib (cross-platform macOS arm64 + Windows x64). License: MIT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]

PROFILE_GROOVE = 0
PROFILE_BRICK = 1
PROFILE_COBBLE = 2
TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class HeightFieldParams:
    profile_id: int = PROFILE_GROOVE
    amplitude: float = 0.02        # meters (2 cm default)
    freq_x: float = 4.0            # cycles / meter
    freq_y: float = 8.0            # cycles / meter
    groove_width: float = 0.12     # half-width in [0.02, 0.45]
    micro_scale: float = 0.08      # brick micro-undulation weight
    collision_max_amp: float = 0.004  # max macro collision delta (4 mm)
    collision_enable: bool = False


@dataclass(frozen=True)
class CameraLodParams:
    camera_pos: Vec3 = (0.0, 0.0, 2.0)
    viewport_height: float = 1080.0
    tan_half_fov: float = 0.57735026919  # tan(30 deg)
    target_pixels_per_edge: float = 4.0
    max_tess_factor: float = 32.0
    morph_band_ratio: float = 0.25


@dataclass(frozen=True)
class AABB:
    bmin: Vec3
    bmax: Vec3

    def contains(self, p: Vec3, eps: float = 1e-6) -> bool:
        return (
            self.bmin[0] - eps <= p[0] <= self.bmax[0] + eps
            and self.bmin[1] - eps <= p[1] <= self.bmax[1] + eps
            and self.bmin[2] - eps <= p[2] <= self.bmax[2] + eps
        )


@dataclass
class DisplacedMesh:
    vertices: List[Vec3]
    collision_vertices: List[Vec3]
    triangles: List[Tri]
    smoothed_base_normals: List[Vec3]
    geometric_normals: List[Vec3]
    analytical_normals: List[Vec3]
    heights: List[float]
    max_visual_penetrations: List[float]
    base_aabb: AABB
    conservative_aabb: AABB
    actual_aabb: AABB


# ---------------------------------------------------------------------------
# Vector Math Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------

def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _length(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _normalize(a: Vec3) -> Vec3:
    ln = _length(a)
    if ln <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _fract(x: float) -> float:
    return x - math.floor(x)


def _smoothstep01(edge0: float, edge1: float, x: float) -> float:
    denom = max(edge1 - edge0, 1e-6)
    t = max(0.0, min(1.0, (x - edge0) / denom))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Shared Metric Procedural Height Field (Exact Parity with Slang)
# ---------------------------------------------------------------------------

def eval_height_field(p: Vec3, cfg: HeightFieldParams) -> float:
    if cfg.profile_id == PROFILE_GROOVE:
        phase = _fract(p[0] * cfg.freq_x + 0.5)
        dist = abs(phase - 0.5)
        groove = 1.0 - _smoothstep01(0.0, cfg.groove_width, dist)
        return -cfg.amplitude * groove

    if cfg.profile_id == PROFILE_BRICK:
        u = (p[0] + p[2]) * cfg.freq_x
        v = p[1] * cfg.freq_y
        row = math.floor(v)
        parity = row - 2.0 * math.floor(row * 0.5)
        u_stagger = u + 0.5 * parity

        fu = abs(_fract(u_stagger + 0.5) - 0.5)
        fv = abs(_fract(v + 0.5) - 0.5)
        mx = _smoothstep01(0.0, cfg.groove_width, fu)
        my = _smoothstep01(0.0, cfg.groove_width, fv)
        brick = mx * my
        micro = cfg.micro_scale * math.sin(TWO_PI * (p[0] * 3.0 + p[1] * 5.0 + p[2] * 2.0))
        return cfg.amplitude * (brick - 0.5 + micro)

    a = (
        math.cos(TWO_PI * cfg.freq_x * p[0])
        * math.cos(TWO_PI * cfg.freq_y * p[1])
        * math.cos(TWO_PI * cfg.freq_x * p[2])
    )
    b = math.sin(TWO_PI * cfg.freq_x * 1.7 * (p[0] + p[1] - p[2]))
    return cfg.amplitude * (0.6 * a + 0.4 * b)


def height_field_bounds(cfg: HeightFieldParams) -> Tuple[float, float]:
    amp = abs(cfg.amplitude)
    if cfg.profile_id == PROFILE_GROOVE:
        return (-amp, 0.0)
    if cfg.profile_id == PROFILE_BRICK:
        half_span = 0.5 + abs(cfg.micro_scale)
        return (-amp * half_span, amp * half_span)
    return (-amp, amp)


def build_orthonormal_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    """Duff et al. 2017 (JCGT, CC0/MIT) branchless orthonormal basis."""
    s = 1.0 if n[2] >= 0.0 else -1.0
    a = -1.0 / (s + n[2])
    c = n[0] * n[1] * a
    t = (1.0 + s * n[0] * n[0] * a, s * c, -s * n[0])
    b = (c, s + n[1] * n[1] * a, -n[1])
    return t, b


def recompute_analytical_normal(p: Vec3, n_smooth: Vec3, cfg: HeightFieldParams) -> Vec3:
    n = _normalize(n_smooth)
    t, b = build_orthonormal_basis(n)
    eps = 1e-4
    dhdt = (eval_height_field(_add(p, _mul(t, eps)), cfg) - eval_height_field(_sub(p, _mul(t, eps)), cfg)) / (2.0 * eps)
    dhdb = (eval_height_field(_add(p, _mul(b, eps)), cfg) - eval_height_field(_sub(p, _mul(b, eps)), cfg)) / (2.0 * eps)
    surf_grad = _add(_mul(t, dhdt), _mul(b, dhdb))
    return _normalize(_sub(n, surf_grad))


# ---------------------------------------------------------------------------
# Adaptive Edge LOD Reference (Parity with geom_displacement.slang)
# ---------------------------------------------------------------------------

def compute_continuous_edge_lod(p0: Vec3, p1: Vec3, cam: CameraLodParams) -> float:
    lo = (min(p0[0], p1[0]), min(p0[1], p1[1]), min(p0[2], p1[2]))
    hi = (max(p0[0], p1[0]), max(p0[1], p1[1]), max(p0[2], p1[2]))
    mid = _mul(_add(lo, hi), 0.5)
    edge_len = _length(_sub(hi, lo))
    dist = max(_length(_sub(mid, cam.camera_pos)), 1e-3)
    proj_scale = cam.viewport_height / max(2.0 * cam.tan_half_fov, 1e-4)
    screen_pixels = (edge_len / dist) * proj_scale
    raw = screen_pixels / max(cam.target_pixels_per_edge, 0.5)
    return max(1.0, min(max(cam.max_tess_factor, 1.0), raw))


def quantize_crack_free_edge_factor(cont_factor: float) -> int:
    return max(1, int(math.ceil(cont_factor)))


# ---------------------------------------------------------------------------
# Watertight Base Primitive Generators
# ---------------------------------------------------------------------------

def make_plane(size_x: float = 1.0, size_y: float = 1.0, nx: int = 8, ny: int = 8) -> Tuple[List[Vec3], List[Tri]]:
    verts: List[Vec3] = []
    for j in range(ny + 1):
        y = -0.5 * size_y + size_y * (j / ny)
        for i in range(nx + 1):
            x = -0.5 * size_x + size_x * (i / nx)
            verts.append((x, y, 0.0))
    tris: List[Tri] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v0 = j * stride + i
            v1 = v0 + 1
            v2 = v0 + stride
            v3 = v2 + 1
            tris.append((v0, v1, v3))
            tris.append((v0, v3, v2))
    return verts, tris


def make_box(sx: float, sy: float, sz: float) -> Tuple[List[Vec3], List[Tri]]:
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    verts: List[Vec3] = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy,  hz), (hx, -hy,  hz), (hx, hy,  hz), (-hx, hy,  hz),
    ]
    # Outward CCW winding for all 6 faces sharing the exact 8 corner vertices
    tris: List[Tri] = [
        (4, 5, 6), (4, 6, 7),  # +Z
        (1, 0, 3), (1, 3, 2),  # -Z
        (5, 1, 2), (5, 2, 6),  # +X
        (0, 4, 7), (0, 7, 3),  # -X
        (7, 6, 2), (7, 2, 3),  # +Y
        (0, 1, 5), (0, 5, 4),  # -Y
    ]
    return verts, tris


def make_cube(size: float = 1.0, subdiv: int = 2) -> Tuple[List[Vec3], List[Tri]]:
    v, t = make_box(size, size, size)
    return subdivide_watertight(v, t, subdiv)


def make_wall(width: float = 2.0, height: float = 1.0, thickness: float = 0.2, subdiv: int = 2) -> Tuple[List[Vec3], List[Tri]]:
    v, t = make_box(width, height, thickness)
    return subdivide_watertight(v, t, subdiv)


def make_sphere(radius: float = 0.5, subdiv: int = 2) -> Tuple[List[Vec3], List[Tri]]:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = [_mul(_normalize((float(x), float(y), float(z))), radius) for x, y, z in raw]
    tris: List[Tri] = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    v, t = subdivide_watertight(verts, tris, subdiv)
    v = [_mul(_normalize(p), radius) for p in v]
    return v, t


# ---------------------------------------------------------------------------
# Watertight Subdivision, Smoothed Normals, AABB & Reference Pipeline
# ---------------------------------------------------------------------------

def subdivide_watertight(
    vertices: Sequence[Vec3], triangles: Sequence[Tri], levels: int
) -> Tuple[List[Vec3], List[Tri]]:
    verts = list(vertices)
    tris = list(triangles)
    for _ in range(max(0, levels)):
        midpoint_cache: Dict[Tuple[int, int], int] = {}
        new_tris: List[Tri] = []

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = midpoint_cache.get(key)
            if idx is None:
                pa, pb = verts[a], verts[b]
                idx = len(verts)
                verts.append((0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])))
                midpoint_cache[key] = idx
            return idx

        for i0, i1, i2 in tris:
            m01 = midpoint(i0, i1)
            m12 = midpoint(i1, i2)
            m20 = midpoint(i2, i0)
            new_tris.append((i0, m01, m20))
            new_tris.append((m01, i1, m12))
            new_tris.append((m20, m12, i2))
            new_tris.append((m01, m12, m20))
        tris = new_tris
    return verts, tris


def compute_smoothed_normals(vertices: Sequence[Vec3], triangles: Sequence[Tri]) -> List[Vec3]:
    """Angle-weighted vertex normals across all incident faces (shared on seams/corners)."""
    acc = [[0.0, 0.0, 0.0] for _ in vertices]
    for i0, i1, i2 in triangles:
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        e01 = _sub(p1, p0)
        e02 = _sub(p2, p0)
        fn = _cross(e01, e02)
        fn_len = _length(fn)
        if fn_len <= 1e-12:
            continue
        fn_unit = (fn[0] / fn_len, fn[1] / fn_len, fn[2] / fn_len)
        tri_pts = ((i0, p1, p2, p0), (i1, p2, p0, p1), (i2, p0, p1, p2))
        for idx, pa, pb, pc in tri_pts:
            u = _normalize(_sub(pa, pc))
            v = _normalize(_sub(pb, pc))
            ang = math.acos(max(-1.0, min(1.0, _dot(u, v))))
            acc[idx][0] += fn_unit[0] * ang
            acc[idx][1] += fn_unit[1] * ang
            acc[idx][2] += fn_unit[2] * ang
    return [_normalize((a[0], a[1], a[2])) for a in acc]


def compute_aabb(vertices: Sequence[Vec3]) -> AABB:
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    return AABB((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


def expand_aabb_conservative(base: AABB, h_bounds: Tuple[float, float]) -> AABB:
    pad = max(abs(h_bounds[0]), abs(h_bounds[1]))
    return AABB(
        (base.bmin[0] - pad, base.bmin[1] - pad, base.bmin[2] - pad),
        (base.bmax[0] + pad, base.bmax[1] + pad, base.bmax[2] + pad),
    )


def verify_watertight(vertices: Sequence[Vec3], triangles: Sequence[Tri], closed: bool = True) -> Dict[str, int]:
    """Verify directed half-edge manifoldness: 0 cracks, 0 T-junctions, 0 holes."""
    directed: Dict[Tuple[int, int], int] = {}
    undirected: Dict[Tuple[int, int], int] = {}
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            directed[(a, b)] = directed.get((a, b), 0) + 1
            key = (a, b) if a < b else (b, a)
            undirected[key] = undirected.get(key, 0) + 1

    boundary_edges = 0
    non_manifold_edges = 0
    orientation_mismatches = 0
    for (a, b), count in undirected.items():
        if count == 1:
            boundary_edges += 1
        elif count == 2:
            if directed.get((a, b), 0) != 1 or directed.get((b, a), 0) != 1:
                orientation_mismatches += 1
        else:
            non_manifold_edges += 1

    # For closed meshes, boundary_edges must be 0; for open plane, boundary_edges > 0 is expected
    return {
        "vertex_count": len(vertices),
        "triangle_count": len(triangles),
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "orientation_mismatches": orientation_mismatches,
        "is_watertight": int(
            non_manifold_edges == 0
            and orientation_mismatches == 0
            and (boundary_edges == 0 if closed else True)
        ),
    }


def displace_mesh_reference(
    vertices: Sequence[Vec3],
    triangles: Sequence[Tri],
    cfg: HeightFieldParams,
    subdiv_levels: int = 0,
) -> DisplacedMesh:
    base_v, base_t = subdivide_watertight(vertices, triangles, subdiv_levels)
    smoothed_n = compute_smoothed_normals(base_v, base_t)
    base_aabb = compute_aabb(base_v)
    h_bounds = height_field_bounds(cfg)
    conservative_aabb = expand_aabb_conservative(base_aabb, h_bounds)

    disp_v: List[Vec3] = []
    coll_v: List[Vec3] = []
    analyt_n: List[Vec3] = []
    heights: List[float] = []
    penetrations: List[float] = []

    for p, n in zip(base_v, smoothed_n):
        h = eval_height_field(p, cfg)
        h_coll = max(-cfg.collision_max_amp, min(cfg.collision_max_amp, h)) if cfg.collision_enable else 0.0
        disp_v.append(_add(p, _mul(n, h)))
        coll_v.append(_add(p, _mul(n, h_coll)))
        analyt_n.append(recompute_analytical_normal(p, n, cfg))
        heights.append(h)
        penetrations.append(abs(h - h_coll))

    geom_n = compute_smoothed_normals(disp_v, base_t)
    actual_aabb = compute_aabb(disp_v)

    return DisplacedMesh(
        vertices=disp_v,
        collision_vertices=coll_v,
        triangles=base_t,
        smoothed_base_normals=smoothed_n,
        geometric_normals=geom_n,
        analytical_normals=analyt_n,
        heights=heights,
        max_visual_penetrations=penetrations,
        base_aabb=base_aabb,
        conservative_aabb=conservative_aabb,
        actual_aabb=actual_aabb,
    )
