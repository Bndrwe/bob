"""Writes often.txt: which instructions of Bob run often. tools/strip leaves these as they are, and makes the rest shorter.

Usage: python3 tools/strip/often.py BOB_WITH_SYMBOLS [FOLDER]   needs valgrind, and some 20 minutes

Run it again when much has changed, and before a release. A function that has another size than it
has here stays as it is, all of it: the program gets larger. One that is not here at all counts as
seldom run: a new one, or one with a new name, may be slower until the list is made again. FOLDER
keeps the counts: what is there already is not counted again.

Each line has a function's name, its size, and the ranges in it that run often, in hexadecimal: how
many bytes after the end of the one before each starts, and how long it is.
"""
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1] / "examples"
# An instruction runs often if that is more than this part of all that ran, in any of the jobs.
OFTEN = 1e-5
# Ranges this near to each other are one.
NEAR = 12
PICTURES = "buildings v8_engine shader_showcase interior_table character_real animation"
FILES = "buildings.obj teapot.step teapot.stl teapot.3mf game_kit.usdz animation.glb"


def jobs():
    """The name and the arguments of each run. OUT is where the result goes."""
    for f in sorted(EXAMPLES.glob("*.pipe")):
        yield "eval_" + f.stem, ["eval", "-q", "--scene", "--out", "OUT.glb", f]
    for name in PICTURES.split():
        f = EXAMPLES / (name + ".pipe")
        yield "traced_" + name, ["render", "--size", "80x60", "--spp", "4", "--out", "OUT.png", f]
        yield "fast_" + name, ["render", "--fast", "--size", "160x120", "--out", "OUT.png", f]
    for name in FILES.split():
        stem, kind = name.split(".")
        yield "write_" + name.replace(".", "_"), ["eval", "-q", "--scene", "--out", "OUT." + kind, EXAMPLES / (stem + ".pipe")]
    yield "film", ["render", "--size", "64x48", "--spp", "2", "--frames", "3", "--out", "OUT.gif", EXAMPLES / "animation.pipe"]


def count(bob, folder, job):
    """Runs a job and gives how often the instruction at each address ran."""
    name, args = job
    out = folder / name
    if not out.is_file() or out.stat().st_size < 1000:
        args = [str(x).replace("OUT", str(folder / ("out_" + name))) for x in args]
        subprocess.run(["valgrind", "--tool=callgrind", "--dump-instr=yes", "--dump-line=no", "--callgrind-out-file=%s" % out, bob, *args],
                       check=True, capture_output=True, cwd=EXAMPLES)
        for made in folder.glob("out_%s.*" % name):
            made.unlink()
    counts, at, inside = {}, 0, False
    for line in out.open():
        if line[0] in "0+-*":
            place, n = line.split()[:2]
            at = int(place, 16) if line[0] == "0" else at if line[0] == "*" else at + int(place, 0)
            if inside:
                # What the function that is called took.
                inside = False
            else:
                counts[at] = counts.get(at, 0) + int(n)
        elif line.startswith("calls="):
            inside = True
    return counts


def main():
    whole = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(sys.argv[2] if len(sys.argv) > 2 else scratch).resolve()
        folder.mkdir(exist_ok=True)
        # Valgrind does not take the start's call that sets which signals wait: here it fails, which does no harm.
        data, call = whole.read_bytes(), bytes.fromhex("b80e0000000f05")
        assert data.count(call) == 1
        bob = Path(scratch, "bob")
        bob.write_bytes(data.replace(call, bytes.fromhex("48c7c0eaffffff")))
        bob.chmod(0o755)
        often = set()
        with ThreadPoolExecutor(2) as pool:
            for counts in pool.map(lambda job: count(bob, folder, job), jobs()):
                least = OFTEN * sum(counts.values())
                often.update(at for at, n in counts.items() if n > least)
    places = sorted(often)
    found, lines = {}, []
    table = subprocess.run(["nm", "-S", "--defined-only", whole], capture_output=True, text=True, check=True).stdout
    for start, size, _, name in sorted(set(re.findall(r"^(\w+) (\w+) ([tT]) (.*)$", table, re.M))):
        start, size = int(start, 16), int(size, 16)
        ranges = []
        for at in places[bisect_left(places, start):bisect_left(places, start + size)]:
            at -= start
            if ranges and at - ranges[-1][1] < NEAR:
                ranges[-1][1] = at + 1
            else:
                ranges.append([at, at + 1])
        found[name] = size, ranges
    # What is made of one function for different types has names that differ behind a `#`. If one of them
    # is in the list, so are the others: a new one, for which nothing is known, is left as it is.
    listed = {name.split("#")[0] for name, (_, ranges) in found.items() if ranges}
    for name, (size, ranges) in found.items():
        if name.split("#")[0] in listed:
            ends = [0] + [b for _, b in ranges]
            lines.append(" ".join([name, "%x" % size] + ["%x+%x" % (a - end, b - a) for (a, b), end in zip(ranges, ends)]) + "\n")
    (HERE / "often.txt").write_text("".join(sorted(lines)))
    print("%d functions, %d instructions" % (len([x for _, x in found.values() if x]), len(often)))


if __name__ == "__main__":
    main()
