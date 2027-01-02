"""Writes often.txt: which instructions of Bob run often. tools/strip leaves these as they are, and makes the rest shorter.

Usage: python3 tools/strip/often.py BOB_WITH_SYMBOLS [FOLDER]   needs valgrind and Pillow, and about an hour

Run it again when much has changed, and before a release. A function that has another size than it
has here stays as it is, all of it: the program gets larger. One that is not here at all counts as
seldom run: a new one, or one with a new name, may be slower until the list is made again. FOLDER
keeps the counts: what is there already is not counted again.

Each line has a function's name, its size, and the ranges in it that run often, in hexadecimal: how
many bytes after the end of the one before each starts, and how long it is. With a `-` between the two
a range runs only in a small job, and there not often: it may get a shorter form, but is not moved away.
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
OFTEN = 5.3e-5
# A small job is over before much runs often: what it takes is to read the code. All that one of these runs is in the list.
SMALL = "bolt vent_panel shelled_box washer"
# Cases for what is done when the first way does not work out.
RARE = "33_far 57_bevel 125_bevel 129_bevel 143_cut 146_coaxial 171_sharp 177_shell"
# Ranges this near to each other are one.
NEAR = 12
JOBS = HERE / "jobs"
FILES = "buildings.obj teapot.step teapot.stl teapot.3mf game_kit.usdz animation.glb"
FAST = "buildings v8_engine shader_showcase interior_table character_real animation"


def prepare(bob, folder):
    """Puts in the folder what the jobs read: their scripts, photographs and a model in each format."""
    from PIL import Image

    for f in JOBS.glob("*.pipe"):
        (folder / f.name).write_bytes(f.read_bytes())
    photo = Image.effect_mandelbrot((640, 480), (-2, -1.2, 1, 1.2), 60).convert("RGB")
    photo.save(folder / "p.jpg", quality=85)
    photo.save(folder / "p.png")
    photo.save(folder / "q.jpg", quality=85, progressive=True)
    # A sky, brighter at the top.
    sky = b"".join(bytes([90 + y, 120 + y, 200 - x % 40, 131 - y // 16]) for y in range(64) for x in range(128))
    (folder / "s.hdr").write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 64 +X 128\n" + sky)
    for kind in "glb stl ply obj 3mf".split():
        subprocess.run([bob, "eval", "-q", "--scene", "--out", "fine." + kind, "fine.pipe"], cwd=folder, check=True)


def jobs():
    """The name and the arguments of each run. OUT is where the result goes."""
    examples = sorted(EXAMPLES.glob("*.pipe"))
    for f in examples:
        yield "eval_" + f.stem, ["eval", "-q", "--scene", "--out", "OUT.glb", f]
    for name in FILES.split():
        stem, kind = name.split(".")
        yield "write_" + name.replace(".", "_"), ["eval", "-q", "--scene", "--out", "OUT." + kind, EXAMPLES / (stem + ".pipe")]
    for name in FAST.split():
        yield "fast_" + name, ["render", "-q", "--fast", "--size", "160x120", "--frames", "1", "--out", "OUT.png", EXAMPLES / (name + ".pipe")]
    for f in examples:
        if ".hdr" in f.read_text(encoding="utf-8"):
            # Its photographs have to be fetched first.
            continue
        size = "80x60" if f.stem in FAST.split() else "40x30"
        yield "traced_" + f.stem, ["render", "-q", "--size", size, "--spp", "4", "--frames", "1", "--out", "OUT.png", f]
    yield "film", ["render", "-q", "--size", "64x48", "--spp", "2", "--frames", "3", "--out", "OUT.gif", EXAMPLES / "animation.pipe"]
    for f in sorted(JOBS.glob("*.pipe")):
        yield "job_" + f.stem, ["eval", "-q", "--scene", "--out", "OUT.glb", f.name]
    for name in ("weather", "rain", "photo", "fog", "water"):
        yield "job_traced_" + name, ["render", "-q", "--out", "OUT.png", name + ".pipe"]
        yield "job_fast_" + name, ["render", "-q", "--fast", "--out", "OUT.png", name + ".pipe"]
    for kind in "step usdz 3mf stl svg".split():
        yield "job_write_" + kind, ["eval", "-q", "--scene", "--out", "OUT." + kind, "shapes.pipe"]
    yield "job_merge", ["eval", "-q", "--scene", "--merge", "--out", "OUT.glb", "shapes.pipe"]
    yield "job_json", ["eval", "--full", "cuts.pipe"]
    yield "job_visibility", ["eval", "--json", "--visibility", "weather.pipe"]
    yield "job_y4m", ["render", "-q", "--size", "64x48", "--spp", "2", "--frames", "2", "--out", "OUT.y4m", "body.pipe"]
    yield "job_inspect", ["inspect", "--json", "fine.glb"]
    yield "job_convert", ["convert", "fine.stl", "OUT.ply"]
    yield "job_rare", ["eval", "-q", *(f for name in RARE.split() for f in sorted((HERE.parents[1] / "bench/cases").glob(name + "*.pipe")))]
    yield "small_version", ["--version"]
    for name in SMALL.split():
        yield "small_" + name, ["eval", "-q", "--scene", "--out", "OUT.glb", HERE.parents[1] / "bench/tasks" / (name + ".pipe")]
    yield "job_tasks", ["eval", "-q", *sorted((HERE.parents[1] / "bench/tasks").glob("*.pipe"))]


def count(bob, folder, job):
    """Runs a job and gives how often the instruction at each address ran."""
    name, args = job
    out = folder / name
    if not out.is_file() or out.stat().st_size < 1000:
        args = [str(x).replace("OUT", str(folder / ("out_" + name))) for x in args]
        ran = subprocess.run(["valgrind", "--tool=callgrind", "--dump-instr=yes", "--dump-line=no", "--callgrind-out-file=%s" % out, bob, *args],
                             capture_output=True, text=True, cwd=folder)
        for made in folder.glob("out_%s*" % name):
            made.unlink()
        if ran.returncode:
            out.unlink(missing_ok=True)
            sys.exit("%s failed: %s" % (name, ran.stderr[-500:]))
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
        prepare(whole, folder)
        often, little = set(), set()
        with ThreadPoolExecutor(2) as pool:
            for (name, _), counts in zip(jobs(), pool.map(lambda job: count(bob, folder, job), jobs())):
                least = OFTEN * sum(counts.values())
                often.update(at for at, n in counts.items() if n > least)
                if name.startswith("small_"):
                    little.update(counts)
    places = sorted(often | little)
    found, lines = {}, []
    table = subprocess.run(["nm", "-S", "--defined-only", whole], capture_output=True, text=True, check=True).stdout
    for start, size, _, name in sorted(set(re.findall(r"^(\w+) (\w+) ([tT]) (.*)$", table, re.M))):
        start, size = int(start, 16), int(size, 16)
        ranges = []
        for at in places[bisect_left(places, start):bisect_left(places, start + size)]:
            sign, at = "+" if at in often else "-", at - start
            if ranges and at - ranges[-1][1] < NEAR:
                if ranges[-1][2] == sign:
                    ranges[-1][1] = at + 1
                    continue
                # What is between counts as the one that runs less.
                if sign == "+":
                    ranges[-1][1] = at
                else:
                    ranges.append([ranges[-1][1], at + 1, sign])
                    continue
            ranges.append([at, at + 1, sign])
        found[name] = size, ranges
    # What is made of one function for different types has names that differ behind a `#`. If one of them
    # is in the list, so are the others: a new one, for which nothing is known, is left as it is.
    listed = {name.split("#")[0] for name, (_, ranges) in found.items() if ranges}
    for name, (size, ranges) in found.items():
        if name.split("#")[0] in listed:
            ends = [0] + [b for _, b, _ in ranges]
            lines.append(" ".join([name, "%x" % size] + ["%x%s%x" % (a - end, sign, b - a) for (a, b, sign), end in zip(ranges, ends)]) + "\n")
    (HERE / "often.txt").write_text("".join(sorted(lines)))
    print("%d functions, %d instructions" % (len([x for _, x in found.values() if x]), len(often)))


if __name__ == "__main__":
    main()
