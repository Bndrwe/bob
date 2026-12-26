"""Local arc accuracy checks and differential tests for optimized interpreter paths."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def evaluate(exe, body, out=None):
    args = [exe, "eval", "--strict", "--scene", "--full"]
    if out:
        args += ["--out", out]
    r = subprocess.run([*args, "-"], input=(body+"\n").encode(), capture_output=True, timeout=60)
    assert r.returncode in (0, 1, 2), r.stderr
    data = json.loads(r.stdout)
    assert data["ok"] == (r.returncode == 0), data
    data.pop("elapsed_ms", None)
    data.pop("eval_ms", None)
    return data


def quality(exe):
    def piece(source):
        j = evaluate(exe, "piece = " + source)
        assert j["ok"] and not j["warnings"], j
        p = j["parts"]["piece"]
        assert p["watertight"] and p["boundary_edges"] == p["non_manifold_edges"] == 0
        return p

    rows = []
    for primitive in ["cyl(10,2", "cone(10,4,2", "pipe(10,8,2", "sphere(10", "torus(10,1"]:
        a, b = [piece(primitive + opt + ")") for opt in ["", ",chord_error=0.005"]]
        assert a["tris"] < b["tris"] and a["genus"] == b["genus"]
        assert a["components"] == b["components"] == 1
        assert a["bbox_min"] == b["bbox_min"] and a["bbox_max"] == b["bbox_max"]
        row = dict(shape=primitive+")", default=a, refined=b)
        if primitive.startswith("cyl"):
            actual = math.pi * 10**2 * 2
            for p, expected in [(a, 32), (b, 100)]:
                sides = p["verts"] // 2
                assert sides == expected
                p.update(n=sides, sagitta=10*(1-math.cos(math.pi/sides)),
                         relative_volume_error=abs(p["volume"]/actual-1))
            assert b["sagitta"] <= 0.005 < a["sagitta"]
        rows.append(row)
    assert piece("cyl(10,2,segs=137)") == piece("cyl(10,2,segs=137,chord_error=0.005)")
    for value in ["0", "-1", '"bad"', "0.00000000000001"]:
        j = evaluate(exe, f"part = cyl(10,2,chord_error={value})")
        assert not j["ok"] and "chord_error" in str(j), j
    return rows


def differential(old, new):
    # Force the planner on and off, including a shadowed selector and a late error.
    program = "\n".join(f"p{i} = cyl(2,1,segs=36) | bevel(rim,0.08,segs=3) | move({5*i},0,0)"
                        for i in range(25))
    tests = [program, "rim = 1\n"+program, "def keep(x) = x\n"+program,
             program+"\nfault = cyl(-1,2)", program.replace("0.08", "0.07", 1)]
    for step in ["0.9", "1", "1.000000001", "1.2"]:
        tests.append(f"group = box(1,1,1,at=[({step}*i,0,0) for i in range(12)])")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"test.glb"
        def result(exe, code):
            out.unlink(missing_ok=True)
            j = evaluate(exe, code, out)
            return j, hashlib.sha256(out.read_bytes()).hexdigest() if j["ok"] else None
        for i, source in enumerate(tests):
            a = result(old, source)
            assert a == result(new, source), i
            if i in [0, 2, 4, 8]:
                assert a[0]["ok"], a
            if i == 3:
                assert not a[0]["ok"]
    return len(tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    data = dict(arcs=quality(args.candidate))
    if args.baseline:
        data["extra_comparisons"] = differential(args.baseline, args.candidate)
    print(json.dumps(data, indent=2))
