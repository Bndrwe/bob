#!/usr/bin/env python3
"""Static named views: PNG parity, one mesh BVH, export parity, validation.

    BOB=bazel-bin/bob python3 bench/test_multi_view.py

For GPU/Metal binaries named views deliberately run on the CPU; use a CPU
reference binary (or its --cpu flag via BOB_CPU_ARGS) for the parity checks.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BOB = Path(os.environ.get("BOB", ROOT / "bazel-bin" / "bob")).resolve()
CPU = shlex.split(os.environ.get("BOB_CPU_ARGS", ""))
GEOMETRY = """base = box(1, 1, .25, z0=0) | mat("blue_plastic")
ball = sphere(.32, at=(.2,.1,.55)) | mat("steel")
world(color=(.4,.5,.6), strength=.7)
light("area", at=(2,-3,3), look=(0,0,.3), power=60, size=1)
camera((2,-3,2), (0,0,.3), fov=37)
render(size=(64,48), spp=4, threads=2, seed=23)
"""
LIGHTING = """world(color=(.8,.3,.2), strength=.5)
light("point", at=(-2,2,2), power=30)
"""


def invoke(d, *args, ok=True):
    p = subprocess.run([str(BOB), *args, *CPU], cwd=d, capture_output=True,
                       text=True, timeout=120)
    if ok:
        assert p.returncode == 0, (args, p.stdout, p.stderr)
        return json.loads(p.stdout) if "--json" in args else p.stdout
    assert p.returncode != 0, (args, p.stdout, p.stderr)
    return p


def descriptor(name, output, pos="2,-3,2", target="0,0,.3", fov="37", size=None, lighting=None):
    s = f"{name};{output};{pos};{target};{fov}"
    if size is not None:
        s += f";{size}"
    if lighting is not None:
        s += f";{lighting}"
    return s


def run(d):
    (d / "scene.pipe").write_text(GEOMETRY)
    (d / "preset.pipe").write_text(LIGHTING)
    (d / "side.pipe").write_text(GEOMETRY + LIGHTING +
                                 "camera((-2,3,2), (0,0,.3), fov=42)\n")
    (d / "rear.pipe").write_text(GEOMETRY +
                                 "camera((3,2,1), (0,0,.3), fov=53)\n")
    for mode in ([], ["--fast"]):
        suffix = "fast" if mode else "trace"
        ref = f"base-{suffix}.png"
        side = f"side-{suffix}.png"
        rear = f"rear-{suffix}.png"
        invoke(d, "eval", "scene.pipe", "--scene", "--out", f"ref-{suffix}.glb",
               "--render", ref, "--json", *mode)
        invoke(d, "eval", "side.pipe", "--render", side, "--scene",
               "--size", "72x56", "--json", *mode)
        invoke(d, "eval", "rear.pipe", "--render", rear, "--scene", "--json", *mode)
        report = invoke(d, "eval", "scene.pipe", "--scene",
                        "--out", f"multi-{suffix}.glb",
                        "--render", f"base-multi-{suffix}.png",
                        "--view", descriptor("side", f"side-multi-{suffix}.png", "-2,3,2",
                                             fov="42", size="72x56", lighting="preset.pipe"),
                        "--view", descriptor("rear", f"rear-multi-{suffix}.png", "3,2,1", fov="53"),
                        "--view", descriptor("repeat", f"repeat-{suffix}.png"),
                        "--json", *mode)
        stats = report["render"]
        assert stats.count("bvh_reused=false") == 1, stats
        assert stats.count("bvh_reused=true") == 3, stats
        for single, multi in [(ref, f"base-multi-{suffix}.png"),
                              (side, f"side-multi-{suffix}.png"),
                              (rear, f"rear-multi-{suffix}.png"),
                              (ref, f"repeat-{suffix}.png"),
                              (f"ref-{suffix}.glb", f"multi-{suffix}.glb")]:
            assert (d/single).read_bytes() == (d/multi).read_bytes(), (single, multi)
        assert (d/ref).read_bytes() != (d/side).read_bytes()
        print(f"ok {suffix}: four stills, one BVH, exact PNG/GLB parity, isolated preset")
    # Without a legacy --render output, the first named view builds the BVH.
    report = invoke(d, "render", "scene.pipe", "--scene", "--fast", "--json",
                    "--view", descriptor("first", "first.png"),
                    "--view", descriptor("again", "again.png"))
    assert report["render"].count("bvh_reused=false") == 1
    assert report["render"].count("bvh_reused=true") == 1
    assert (d/"first.png").read_bytes() == (d/"again.png").read_bytes()
    fail = lambda *args: invoke(d, "eval", "scene.pipe", *args, ok=False)
    for bad in ["", "a;foo.png;1,2,3;0,0,0", descriptor("a","x.jpg"),
                descriptor("a","x.png",pos="1,2"), descriptor("a","x.png",pos="1,2,3,4"),
                descriptor("a","x.png",pos="nan,0,0"),
                descriptor("a","x.png",pos="0,0,.3"), descriptor("a","x.png",fov="180"),
                descriptor("a","x.png",size="0x64"), descriptor("a","x.png",size="1x4194305")]:
        fail("--view", bad)
    view = descriptor("first", "never.png")
    fail("--view", view, "--view", descriptor("first", "never2.png"))
    fail("--view", view, "--view", descriptor("second", "./never.png"))
    fail("--view", view, "--out", "./never.png")
    fail("--view", view, "--frames", "2")
    fail("--view", view, "--out-dir", ".")
    fail("--view", view, "--format", "glb", "--out", "./scene.pipe")
    fail("--view", descriptor("preset", "never.png", size="64x48", lighting="preset.pipe"),
         "--format", "glb", "--out", "./preset.pipe")
    try:
        os.link(d/"scene.pipe", d/"alias.pipe")
    except OSError:
        print("skip hard-link case: not supported by temporary filesystem")
    else:
        fail("--view", view, "--format", "glb", "--out", "alias.pipe")
    (d/"bad.pipe").write_text("hidden = box(1,1,1)\n")
    fail("--view", view, "--view", descriptor("bad", "never2.png", size="64x48",
                                              lighting="bad.pipe"), "--out", "never.glb")
    assert not any((d/p).exists() for p in ["never.png", "never2.png", "never.glb"])
    assert (d/"scene.pipe").read_text() == GEOMETRY
    assert (d/"preset.pipe").read_text() == LIGHTING
    print("ok invalid descriptors, duplicates, aliases, animation/batch and invalid later preset")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="bob-multi-view-") as tmp:
        run(Path(tmp))
