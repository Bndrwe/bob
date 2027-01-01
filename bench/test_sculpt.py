#!/usr/bin/env python3
"""sculpt(): every brush does what it says, the part stays closed, both sides are alike, detail=0 keeps the points,
and strokes that miss or are wrong are named.

Run with BOB=/path/to/bob python3 bench/test_sculpt.py [seeds].
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOB = os.environ.get("BOB", str(ROOT / "bazel-bin/bob"))
bad = 0


def run(script, *more):
    r = subprocess.run([BOB, "eval", "--json", *more, "-"], input=script, capture_output=True, text=True, timeout=120)
    if r.returncode < 0:
        return {"ok": False, "error": "crash %d" % r.returncode}
    return json.loads(r.stdout.strip().splitlines()[-1])


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what)


def part(script, *more):
    r = run(script, *more)
    check(r["ok"], (script, r.get("error")))
    p = r["parts"]["a"] if r["ok"] else {"watertight": False, "volume": 0, "bbox_min": [0] * 3, "bbox_max": [0] * 3, "faces": 0}
    check(p["watertight"], ("closed", script))
    p["warnings"] = r.get("warnings", [])
    return p


def glb(script):
    """The points and the triangles of the first mesh, and the parsed JSON."""
    with tempfile.TemporaryDirectory() as d:
        run(script, "--out", d + "/a.glb")
        b = Path(d + "/a.glb").read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n])


# Up or down by the height, at a point 1 from the middle, and only there.
B = "a = sphere(1) | "
plain = part(B + "move(0,0,0)")
for brush, top in [("draw", 1.1), ("clay", 1.1), ("ridge", 1.1), ("inflate", 1.1)]:
    p = part(B + 'sculpt([("%s",(0,0,1),0.3,0.1)])' % brush)
    check(abs(p["bbox_max"][2] - top) < 0.01 and p["volume"] > plain["volume"], (brush, p))
    check(p["bbox_min"] == plain["bbox_min"] and not p["warnings"], (brush, "elsewhere", p))
for brush in ["dig", "crease", "flatten"]:
    p = part(B + 'sculpt([("%s",(0,0,1),0.3)])' % brush)
    q = part(B + 'sculpt([("%s",(0,0,1),0.3,0)])' % brush)
    check(p["bbox_max"][2] < 0.995 and p["volume"] <= q["volume"], (brush, p))
p = part(B + 'sculpt([("dig",(0,0,1),0.3,0.1), ("fill",(0,0,0.9),0.3)])')
check(part(B + 'sculpt([("dig",(0,0,1),0.3,0.1)])')["volume"] < p["volume"], "fill")
p = part(B + 'deform(noise,amount=0.1,scale=6,subdivs=1)')
q = part(B + 'deform(noise,amount=0.1,scale=6,subdivs=1) | sculpt([("smooth",(0,0,1),0.5)])')
check(q["bbox_max"][2] < p["bbox_max"][2] and q["bbox_min"][2] == p["bbox_min"][2], ("smooth", p, q))
# A pull goes nearly all the way, along its own direction, in one piece and with triangles along it.
for brush in ["pull", "grab"]:
    p = part(B + 'sculpt([("%s",(0,0,1),0.3,(0.5,0,1.5))])' % brush)
    check(2.3 < p["bbox_max"][2] < 2.52 and p["faces"] > 2000 and not p["warnings"], (brush, p))
# The flat top of clay holds more than a draw; a list of radii narrows a stroke.
v = [part(B + 'sculpt([("%s",(0,0,1),0.3,0.1)])' % b)["volume"] for b in ("clay", "draw")]
check(v[0] > v[1], v)
v = [part(B + 'sculpt([("draw",[(0,-0.7,0.7),(0,0.7,0.7)],%s,0.1)])' % r)["volume"] for r in ("0.2", "[0.2,0.05]")]
check(v[0] > v[1] > plain["volume"], v)

# Both sides alike, for a stroke on one side and one from the plane on.
for s in ['("draw",(0.6,-0.6,0.4),0.3,0.1)', '("crease",[(0,-1,0.2),(0.6,-0.7,0.3)],0.1)', '("pull",(0.8,0,0.5),0.2,(0.6,0.1,0.4))']:
    p = part(B + "sculpt([%s], mirror=x)" % s)
    check(abs(p["bbox_min"][0] + p["bbox_max"][0]) < 0.02, ("alike", s, p))
p = part(B + 'sculpt([("pull",(0,0,0.95),0.3,(0,0,0.5))], mirror=z)')
check(1.4 < p["bbox_max"][2] < 1.52 and abs(p["bbox_min"][2] + p["bbox_max"][2]) < 0.02, ("z", p))

# A path between two points runs on along the surface, also where the straight way is deep inside it.
p = [part(B + 'sculpt([("ridge",[(-0.97,0,%s),(0.97,0,%s)],0.12,0.06)])' % (z, z)) for z in (0.12, 0)]
check(p[0]["bbox_max"][2] > 1.04 and not p[0]["warnings"], ("gaps", p[0]))
check(len(p[1]["warnings"]) == 1 and "stroke 1 is off the surface" in p[1]["warnings"][0], ("through the middle", p[1]))

# Edges stay sharp and faces flat away from the stroke; a box corner can be sculpted.
p = part('a = box(1) | sculpt([("dig",(0,0,0.5),0.2,0.05)])')
check(p["bbox_max"] == [0.5, 0.5, 0.5] and 0.99 < p["volume"] < 1, p)
part('a = box(1) | sculpt([("draw",(0.5,0.5,0.5),0.3), ("flatten",(-0.5,-0.5,0.5),0.3)])')

# Without detail the same points and faces, for animation; finer with more.
f = [part(B + 'sculpt(("draw",(0,0,1),0.4), detail=%s)' % d)["faces"] for d in (0, 0.5, 1, 2)]
check(f[0] == plain["faces"] and f[0] < f[1] < f[2] < f[3], f)
g = [glb(B + 'sculpt(("pull",(0,0,1),0.4,(0,0,%s)), detail=0)' % h) for h in (0.1, 0.4)]
n = [[a["count"] for a in x["accessors"]] for x in g]
check(n[0] == n[1], ("points", n))
g = glb('a = box(1) | sculpt([("dig",(0,0,0.5),0.2)]) | unwrap() | mat("red")')
check("TEXCOORD_0" in g["meshes"][0]["primitives"][0]["attributes"], g["meshes"])
g = glb('render(frames=2)\nr = skeleton("biped",1.7)\na = tube([(0,0,0.85),(0,0,1.5)],0.14) | remesh(0.03) | sculpt([("draw",(0,-0.14,1.3),0.08)], mirror=x) | bind(pose(r,chest=30*t))')
check("skins" in g and "JOINTS_0" in g["meshes"][0]["primitives"][0]["attributes"], "bind")

# What is wrong is named by its number, and what missed too.
for s, want in [('[("draw",(0,0,1),0.3),("blob",(0,0,1),0.3)]', "stroke 2 "), ('[("draw",(0,0,1))]', "stroke 1 "), ("[]", "stroke 1 "),
                ('[("draw",(0,0,1),0)]', "stroke 1 "), ('[("pull",(0,0,1),0.3,0.2)]', "stroke 1 "), ("5", "stroke 1 "),
                ('[("draw",(0,0,1),0.3),("draw",(0,0,1),0.3,[0.1,0.2])]', "stroke 2 "), ('[("draw",(0,0,1),0.3),("pull",(0,0,1),0.3)]', "stroke 2 "),
                ('[("draw",(0,0,1),0.3)], mirror=w', "mirror="), ('[("draw",(0,0,1),0.3)], miror=x', "miror")]:
    r = run("a = sphere(1) | sculpt(%s)" % s)
    check(not r["ok"] and want in r["error"], (s, r))
p = part(B + 'sculpt([("dig",(0,0,-1),0.3), ("draw",(0,0,4),0.3)])')
check(len(p["warnings"]) == 1 and "stroke 2 is off the surface by 3.000" in p["warnings"][0], p)
p = part(B + 'sculpt([("draw",(0.1,0.1,0.99),0.001)], detail=0)')
check("moved nothing" in " ".join(p["warnings"]), p)

# Strokes at random on what other operations leave: always closed, or a clear warning.
KINDS = "draw clay dig crease ridge pinch inflate flatten fill smooth pull".split()
BASE = ["sphere(1)", "box(1.4)", "icosphere(1,2)", "torus(0.8,0.3)", "cyl(0.7,1.5)", "box(1.2) | bevel(all,0.1)",
        "sphere(0.8) | smooth_add(box(1), 0.2)", "sphere(1) | cut(cyl(0.4,3))", "cone(0.9,0,1.5)"]
slow = 0
for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    q = random.Random(seed)
    at = lambda: "(%s)" % ",".join("%.3f" % q.uniform(-1, 1) for _ in range(3))
    s = []
    for _ in range(q.randint(1, 8)):
        k, r = q.choice(KINDS), q.uniform(0.08, 0.4)
        path = at() if q.random() < 0.5 else "[%s]" % ",".join(at() for _ in range(q.randint(1, 4)))
        height = "(%.2f,%.2f,%.2f)" % tuple(q.uniform(-0.5, 0.5) for _ in range(3)) if k == "pull" else "%.3f" % q.uniform(0, 0.3 * r if k in KINDS[:7] else 1)
        s.append('("%s",%s,%.3f,%s)' % (k, path, r, height))
    t = time.time()
    part("a = %s | sculpt([%s]%s)" % (q.choice(BASE), ",".join(s), q.choice(["", ", mirror=x", ", mirror=y", ", detail=0"])))
    slow = max(slow, time.time() - t)

for name in ["sculpted_bust", "sculpted_dragon"]:
    r = run((ROOT / "examples" / (name + ".pipe")).read_text())
    check(r["ok"] and not r.get("warnings") and all(p["watertight"] for p in r["parts"].values()), (name, r))

print("sculpt: %s, slowest random part %.1f s" % ("%d failed" % bad if bad else "ok", slow))
sys.exit(bad > 0)
