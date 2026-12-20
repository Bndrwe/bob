"""Generate only after checking the compiled Bob fork. Run from the repository root."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

binary = Path(sys.argv[1]).resolve()
out = Path(".dust-out")


def run(expr, error=None):
    proc = subprocess.run([binary, "eval", "--json", "-"], input="rig = "+expr+"\n",
                          capture_output=True, text=True, timeout=10)
    data = json.loads(proc.stdout)
    if error:
        if data["ok"] or error not in data["error"]:
            raise ValueError((expr, data))
        return
    if proc.returncode or not data["ok"]:
        raise ValueError((expr, data))
    return data["parts"]["rig"]


def case(i, axis, degrees, split):
    p = (i-3, 2-i, 1+i)
    centers = [(i+1, 0, -2), (-4, i, 3)]
    sizes = [(2, 1, 1), (1, 2, 3)]
    if split == "eval":
        centers.append((4, -5, 1))
        sizes.append((1, 1, 2))
    parts = [f"box{d}"[:-1]+f",at={c})" for d,c in zip(sizes,centers)]
    group = "group("+",".join(parts)+")"
    angles = tuple(degrees if k == axis else 0 for k in range(3))
    code = f"{group} | rot({angles},pivot={p})"
    a,b = (axis+1)%3,(axis+2)%3
    co,si = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    points = []
    for d,c in zip(sizes,centers):
        for sign in itertools.product((-1,1), repeat=3):
            v = [x+s*y/2-z for x,s,y,z in zip(c,sign,d,p)]
            v[a],v[b] = co*v[a]-si*v[b],si*v[a]+co*v[b]
            points.append([x+y for x,y in zip(v,p)])
    def valid(r):
        return (r["watertight"] and r["components"] == len(parts)
                and abs(r["volume"]-sum(map(math.prod,sizes))) < .001
                and all(math.isclose(val, fn(col), rel_tol=.0005, abs_tol=.00051) for key,fn in
                        [("bbox_min",min),("bbox_max",max)]
                        for val,col in zip(r[key],zip(*points))))
    result = run(code)
    if not valid(result) or result != run(code.replace("pivot=", "origin=")):
        raise ValueError((code, result))
    if valid(run(code+" | move(1,0,0)")):
        raise ValueError("shifted control passed")
    shapes = ", ".join(f"size {d} centered at {c}" for d,c in zip(sizes,centers))
    prompt = (f"Bob fork code only. Group separate boxes ({shapes}) as rig. "
              f"Rotate together {degrees} degrees around {'XYZ'[axis]} through {p} using pivot=.")
    return {"messages":[{"role":"user","content":prompt},
                        {"role":"assistant","content":"rig = "+code}]}


box = "box(2,2,2)"
for expr, msg in [("group()", "group:"), ("group(1)", "group:"),
                  ("group(["+box+"])", "group:"), ("group("+box+",x=2)", "group:"),
                  (box+" | rot(pivot=(1,2))","pivot"),
                  (box+" | rot(pivot=(1,2,3),origin=(0,0,0))","choose"),
                  (box+" | rotate(origin=(0,0,0),pivot=(1,2,3))","choose")]:
    run(expr, msg)
overlap = run("group(group("+box+"),box(2,2,2,at=(1,0,0)))")
if overlap["components"] != 2 or overlap["volume"] != 16:
    raise ValueError(overlap)
rows = {}
for split, angles in [("train",[30,60,90,-90]), ("eval",[17,-43,121,-155])]:
    rows[split] = [case(i,k,d,split) for i in range(6 if split=="train" else 4)
                   for k in range(3) for d in angles]
out.mkdir(exist_ok=True)
for name, records in rows.items():
    path = out/(name+".jsonl")
    path.write_text("".join(json.dumps(x)+"\n" for x in records))
    print(name,len(records),hashlib.sha256(path.read_bytes()).hexdigest())
print("binary",hashlib.sha256(binary.read_bytes()).hexdigest())
