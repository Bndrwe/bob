#!/usr/bin/env python3
"""Tests for 3D displace(mode=noise|voronoi|ridged, amp=, scale=, seed=, octaves=, subdivs=).

Usage: BOB=path/to/bob python3 bench/test_displace.py"""
import json, math, os, struct, subprocess, sys, tempfile

BOB = os.environ.get("BOB", "bob")
if os.sep in BOB:
    BOB = os.path.abspath(BOB)
bad = 0
DIR = tempfile.TemporaryDirectory()


def run(script, extra=()):
    r = subprocess.run([BOB, "eval", "--json", *extra, "-"], input=script, capture_output=True, text=True, timeout=120, cwd=DIR.name)
    if r.returncode < 0:
        return {"ok": False, "error": "crash %d" % r.returncode}
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return json.loads(lines[-1])


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what)


def part(expr, pre=""):
    j = run("%s\np = %s" % (pre, expr))
    check(j["ok"], "%s: %s" % (expr, j.get("error")))
    return j["parts"]["p"] if j["ok"] else {"volume": 0, "bbox_min": [0] * 3, "bbox_max": [0] * 3, "watertight": False, "faces": 0}


def near(a, b, rel=1e-4):
    return abs(a - b) <= rel * max(1e-9, abs(b))


# 1. Default args match explicit noise defaults; bare sym and str modes work; positional and named args match.
d0 = part("sphere(1, segs=32) | displace()")
d1 = part('sphere(1, segs=32) | displace("noise", 0.1, 1, 0, 4, 0)')
d2 = part("sphere(1, segs=32) | displace(mode=noise, amp=0.1, scale=1, seed=0, octaves=4, subdivs=0)")
check(d0 == d1 == d2 and d0["watertight"], "default/positional/named noise mismatch: %s %s %s" % (d0, d1, d2))

# 2. All 3 modes: bare sym == str, deterministic, seed-sensitive, bounded within 1 +- amp, watertight, and mutually distinct.
vols = {}
for mode in ("noise", "voronoi", "ridged"):
    a = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=3)" % mode)
    b = part('sphere(1, segs=48, rings=24) | displace("%s", 0.1, 2, 3)' % mode)
    c = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=4)" % mode)
    s2 = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=5, seed=3)" % mode)
    check(a == b, "%s bare sym vs str/pos mismatch: %s vs %s" % (mode, a, b))
    check(a != c, "%s seed did not change geometry: %s" % (mode, a))
    check(a != s2, "%s scale did not change geometry: %s" % (mode, a))
    check(a["watertight"] and c["watertight"] and s2["watertight"], "%s not watertight: %s" % (mode, a))
    lo, hi = min(a["bbox_min"]), max(a["bbox_max"])
    check(lo >= -1.1005 and hi <= 1.1005, "%s exceeded amp bound: [%g, %g]" % (mode, lo, hi))
    check(0.9 ** 3 < a["volume"] / 4.17 < 1.1 ** 3, "%s volume out of range: %s" % (mode, a["volume"]))
    vols[mode] = (a["volume"], tuple(a["bbox_min"]), tuple(a["bbox_max"]))

check(len(set(vols.values())) == 3, "modes must produce distinct geometries: %s" % vols)

# 3. amp=0 preserves base mesh exactly; negative amp works and differs from positive amp.
base = part("sphere(1, segs=32)")
zero = part("sphere(1, segs=32) | displace(voronoi, amp=0, scale=2, seed=1)")
neg = part("sphere(1, segs=32) | displace(voronoi, amp=-0.1, scale=2, seed=1)")
pos = part("sphere(1, segs=32) | displace(voronoi, amp=0.1, scale=2, seed=1)")
check(zero == base, "amp=0 changed mesh: %s vs %s" % (zero, base))
check(neg["watertight"] and neg != pos and neg != base, "negative amp failed: %s" % neg)

# 4. octaves sensitivity for noise and ridged; clamping at 12.
for mode in ("noise", "ridged"):
    o1 = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=1, octaves=1)" % mode)
    o6 = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=1, octaves=6)" % mode)
    o12 = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=1, octaves=12)" % mode)
    o20 = part("sphere(1, segs=48, rings=24) | displace(%s, amp=0.1, scale=2, seed=1, octaves=20)" % mode)
    check(o1["watertight"] and o6["watertight"] and o1 != o6, "%s octaves ineffective: %s vs %s" % (mode, o1, o6))
    check(o12 == o20, "%s octaves > 12 should clamp to 12: %s vs %s" % (mode, o12, o20))

# 5. subdivs refines coarse meshes and stays watertight across all 3 modes, respecting 200k tri cap.
for mode in ("noise", "voronoi", "ridged"):
    p = part("box(1, 1, 1) | displace(%s, amp=0.05, scale=2, seed=5, subdivs=16)" % mode)
    check(p["watertight"] and p["faces"] > 1000 and near(p["volume"], 1.0, 0.12), "%s subdivs box failed: %s" % (mode, p))

capped = part("box(1, 1, 1) | displace(ridged, amp=0.02, scale=2, subdivs=256)")
check(capped["watertight"] and capped["faces"] <= 210000, "subdivs cap exceeded: %s" % capped)

# 6. Compatibility: displace("noise", ...) matches deform("noise", ...) identically.
rn = part('sphere(1, segs=48, rings=24) | deform("noise", amount=0.1, scale=2, seed=3, octaves=4)')
dn = part('sphere(1, segs=48, rings=24) | displace("noise", amp=0.1, scale=2, seed=3, octaves=4)')
check(rn == dn, "roughen/displace parity broken: %s vs %s" % (rn, dn))

# 7. Normals recomputation & valid GLB export.
glb_base = os.path.join(DIR.name, "base.glb")
glb_disp = os.path.join(DIR.name, "disp.glb")
check(run("p = sphere(1, segs=32, rings=16)", extra=("--out", glb_base))["ok"], "export base glb")
check(run("p = sphere(1, segs=32, rings=16) | displace(ridged, amp=0.12, scale=3, seed=7)", extra=("--out", glb_disp))["ok"], "export disp glb")


def read_glb_normals(path):
    raw = open(path, "rb").read()
    check(raw[:4] == b"glTF", "bad glb magic in %s" % path)
    jlen = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + jlen])
    boff = 20 + jlen
    blen = struct.unpack_from("<I", raw, boff)[0]
    blob = raw[boff + 8:boff + 8 + blen]
    prim = g["meshes"][0]["primitives"][0]
    acc = g["accessors"][prim["attributes"]["NORMAL"]]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return [struct.unpack_from("<3f", blob, off + 12 * i) for i in range(acc["count"])]


n_base = read_glb_normals(glb_base)
n_disp = read_glb_normals(glb_disp)
check(len(n_disp) > 0, "no normals in displaced glb")
bad_len = [n for n in n_disp if not all(math.isfinite(c) for c in n) or abs(math.hypot(*n) - 1.0) > 1e-3]
check(not bad_len, "non-unit/non-finite normals in displaced glb: %d" % len(bad_len))
check(n_base != n_disp, "displaced glb normals did not change from base sphere")

# 8. Error cases: unknown mode, non-word mode, non-finite numbers, invalid counts, empty mesh, unknown keyword.
for expr, hint in [
    ('sphere(1) | displace("swirl")', "mode"),
    ("sphere(1) | displace(swirl)", "mode"),
    ("sphere(1) | displace(123)", "mode"),
    ("sphere(1) | displace(mode=123)", "mode"),
    ("sphere(1) | displace(amp=1e308*10)", "finite"),
    ("sphere(1) | displace(scale=1e308*10)", "finite"),
    ("sphere(1) | displace(seed=1e308*10)", "finite"),
    ("sphere(1) | displace(amp=(1e308*10)-(1e308*10))", "finite"),
    ("sphere(1) | displace(octaves=0)", "octaves"),
    ("sphere(1) | displace(octaves=1.5)", "octaves"),
    ("sphere(1) | displace(octaves=1e308*10)", "octaves"),
    ("sphere(1) | displace(subdivs=-1)", "subdivs"),
    ("sphere(1) | displace(subdivs=1.5)", "subdivs"),
    ("sphere(1) | displace(subdivs=1e308*10)", "subdivs"),
    ("box(1,1,1) | cut(box(2,2,2)) | displace()", "displace"),
    ("sphere(1) | displace(bogus=1)", "unknown"),
]:
    j = run("p = " + expr)
    check(not j["ok"] and hint in j.get("error", "").lower(), "expected error (%s) for %s, got: %s" % (hint, expr, j))

# 9. `bob spec displace` documents displace.
sp = subprocess.run([BOB, "spec", "displace"], capture_output=True, text=True, timeout=30)
check(sp.returncode == 0 and "displace(" in sp.stdout and "voronoi" in sp.stdout and "ridged" in sp.stdout, "bob spec displace failed: %s" % sp.stdout)

print("ok" if not bad else "%d failed" % bad)
sys.exit(1 if bad else 0)
