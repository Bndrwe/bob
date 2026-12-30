"""Springs on hinge() and slider(), and rope(): as the laws of motion say, from the GLB that a film gives.

Run with BOB=bazel-bin/bob python3 bench/test_ropes.py.
"""
import json
import math
import struct
import unittest

from test_joints import FILM, Push, angles, at, crossings
from test_physics import G, bob, film, glb, turned


def ropes(script):
    """For each rope the places (Z up) of its knots in each of 121 frames, and what Bob said."""
    data, out = glb(script)
    n = struct.unpack("<I", data[12:16])[0]
    j, b = json.loads(data[20 : 20 + n]), data[28 + n :]

    def read(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        x = struct.unpack_from("<%df" % (a["count"] * k), b, v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return [x[i : i + k] for i in range(0, len(x), k)]

    moves = {}
    for c in j["animations"][0]["channels"]:
        s = j["animations"][0]["samplers"][c["sampler"]]
        moves[c["target"]["node"], c["target"]["path"]] = ([t[0] for t in read(s["input"])], read(s["output"]))

    def value(node, path, still, f):
        ts, vs = moves.get((node, path), ([0], [j["nodes"][node].get(path, still)]))
        if len(ts) < 2:
            return vs[0]
        t = min(max(f / 60, ts[0]), ts[-1])
        k = max(i for i in range(len(ts) - 1) if ts[i] <= t)
        x = (t - ts[k]) / (ts[k + 1] - ts[k])
        return [p + (q - p) * x for p, q in zip(vs[k], vs[k + 1])]

    all = {}
    for node in j["nodes"]:
        if "skin" not in node:
            continue
        # The second half of its joints are those that lie between two.
        bones = j["skins"][node["skin"]]["joints"]
        bones = bones[: len(bones) // 2]
        link = j["nodes"][bones[1]]["translation"]
        all[node["name"]] = []
        for f in range(121):
            q, p, ps = (0, 0, 0, 1), (0, 0, 0), []
            for i in bones:
                p = [a + b for a, b in zip(p, turned(q, value(i, "translation", (0, 0, 0), f)))]
                ps.append(p)
                a, b = q, value(i, "rotation", (0, 0, 0, 1), f)
                k = math.hypot(*b)
                q = [x / k for x in (a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2])]
            ps.append([a + b for a, b in zip(p, turned(q, link))])
            all[node["name"]].append([(x, -z, y) for x, y, z in ps])
    return all, out


def long(ps):
    return sum(math.dist(a, b) for a, b in zip(ps, ps[1:]))


def sag(width, length):
    """How deep a rope hangs between two points as high."""
    lo, hi = 1e-6, 50
    for _ in range(200):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if math.sinh(x) / x < length / width else (lo, x)
    a = width / 2 / x
    return a * (math.cosh(x) - 1)
