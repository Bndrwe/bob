#!/usr/bin/env python3
"""Build a standalone Apple Silicon Bob that renders with Metal. Nothing is installed."""
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

from compat import translate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLANG_DIR = ROOT / "tools" / "slang"
OUT = ROOT / "target" / "bob-metal"

SLANG_KERNELS = (
    ("kernel_trace.slang", "trace_pixels"),
    ("kernel_denoise_prepare.slang", "denoise_prepare"),
    ("kernel_denoise_paint.slang", "denoise_paint"),
    ("kernel_denoise_atrous.slang", "denoise_atrous"),
    ("kernel_resolve_color.slang", "resolve_color"),
    ("kernel_bloom_start.slang", "bloom_start"),
    ("kernel_bloom_pass.slang", "bloom_pass"),
    ("kernel_finish_image.slang", "finish_image"),
)


def _run_checked(cmd, *, cwd=None, env=None, label=""):
    """Run a build tool and print <=25 lines of real compiler error on failure."""
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        lines = msg.splitlines()[:25]
        head = f"{label or cmd[0]} failed (exit {proc.returncode})"
        detail = "\n".join(lines)
        raise RuntimeError(f"{head}:\n{detail}" if detail else head)
    return proc


def find_slangc():
    for candidate in (os.environ.get("SLANGC"), "/Users/rodrigosouza/.local/bin/slangc", shutil.which("slangc")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _isolate_msl(src: str, entry: str) -> str:
    anchor = "using namespace metal;"
    marker = f"[[kernel]] void {entry}("
    i = src.index(anchor) + len(anchor)
    j = src.index(marker)
    return (
        src[:i]
        + f"\nnamespace bob_{entry} {{\n"
        + src[i:j]
        + f"\n}}\nusing namespace bob_{entry};\n"
        + src[j:]
    )


def compile_slang_metallib(work: Path):
    """Compile canonical tools/slang/*.slang -> Metal MSL -> .air -> bob.metallib at build-time."""
    if os.environ.get("BOB_NO_SLANG") == "1" or not SLANG_DIR.is_dir():
        return None
    slangc = find_slangc()
    if not slangc:
        if os.environ.get("BOB_REQUIRE_SLANG") == "1":
            raise RuntimeError("slangc not found (expected /Users/rodrigosouza/.local/bin/slangc or on PATH)")
        print("WARN: slangc not found; falling back to embedded tools/metal/shaders/*.metal", file=sys.stderr)
        return None

    stage = work / "slang"
    stage.mkdir(parents=True, exist_ok=True)
    airs = []
    for filename, entry in SLANG_KERNELS:
        src_path = SLANG_DIR / filename
        msl_raw = stage / f"{entry}.raw.metal"
        msl_iso = stage / f"{entry}.metal"
        air = stage / f"{entry}.air"
        _run_checked(
            [slangc, str(src_path), "-I", str(SLANG_DIR), "-target", "metal",
             "-entry", entry, "-stage", "compute", "-o", str(msl_raw)],
            label=f"slangc ({entry})",
        )
        msl_iso.write_text(_isolate_msl(msl_raw.read_text(encoding="utf-8"), entry), encoding="utf-8")
        _run_checked(
            ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.0", "-fno-fast-math",
             "-Wno-unused-variable", "-Os", "-c", str(msl_iso), "-o", str(air)],
            label=f"xcrun metal ({entry})",
        )
        airs.append(str(air))

    lib = work / "bob.metallib"
    _run_checked(["xcrun", "-sdk", "macosx", "metallib", *airs, "-o", str(lib)], label="xcrun metallib")
    # Compress metallib with raw deflate (NSDataCompressionAlgorithmZlib) to stay well under 1.56 MB.
    raw = lib.read_bytes()
    comp = zlib.compressobj(level=9, wbits=-15)
    zbytes = b"BMZL" + comp.compress(raw) + comp.flush()
    zlib_out = work / "bob.metallib.z"
    zlib_out.write_bytes(zbytes)
    return zlib_out


def prepare(work):
    # All edits apply to temporary Rust files. Bob's Rattle inputs and its
    # Bazel build, proofs and release binary are never modified.
    translate(work)
    # Keep the integration points visible together. Fail on context drift.
    for patch in ("dispatch.patch", "frames.patch", "view.patch"):
        _run_checked(["patch", "-p0", "-f", "-F0", "-s", "-i", str(HERE / patch)],
                     cwd=work, label=f"patch ({patch})")
    (work / "cli").symlink_to(HERE, target_is_directory=True)
    (work / "render").symlink_to(HERE, target_is_directory=True)
    # Without --gpu, what Metal can't do is rendered on the CPU (auto.rs).
    cli = (work / "cli.rs").read_text(encoding="utf-8")
    cli, n = re.subn(r'(?:    if o\.metal && [^\n]+\{\n        return Err\(fail\(st\("Metal does not support[^\n]+\n    \}\n)+',
                     "    if o.metal {\n        auto::check(sc)?;\n    }\n", cli)
    edits = [("mod frames;\n", "mod auto;\nmod frames;\n"),
             ("render::device()?));", 'render::device().map_or_else(|e| e, |d| d + " (ray tracing)")));'),
             ('metal  {} (ray tracing)', 'metal  {}'),
             ('"--gpu" => o.metal = true,', '"--gpu" => o.metal = auto::ask(),'),
             ('"metal" | "gpu" => true,', '"metal" | "gpu" => auto::ask(),'),
             ("    let img = render::render(sc, &all, o.metal, clock(), start, sum, moment, last, held, &mut Vec::new()).map_err(fail)?;\n",
              "    let mut on = |metal| render::render(sc, &all, metal, clock(), start, sum, moment, last, held, &mut Vec::new()).map_err(fail);\n"
              "    let metal = o.metal && auto::metal(sc);\n"
              "    let img = match on(metal) {\n        Err(e) if metal && auto::instead(&e) => on(false)?,\n        image => image?,\n    };\n")]
    for old, new in edits:
        if n != 1 or cli.count(old) != 1:
            raise ValueError(f"cli.rs: expected once: {old!r}")
        cli = cli.replace(old, new)
    (work / "cli.rs").write_text(cli, encoding="utf-8")


def objects(work):
    """Compile Objective-C bridge + build-time Slang metallib, and return rustc link flags."""
    for name in ("Bridge", "View"):
        _run_checked(["xcrun", "clang", "-O3", "-Wall", "-fobjc-arc", "-arch", "arm64",
                      "-mmacosx-version-min=13.0", "-c", str(HERE / f"{name}.m"), "-o", f"{name}.o"],
                     cwd=work, label=f"clang ({name}.m)")
    # Clang's runtime supplies the @available check in Bridge.m. Some
    # rustc versions pass -nodefaultlibs and omit it at link time.
    runtime = subprocess.check_output(
        ["xcrun", "clang", "-print-file-name=libclang_rt.osx.a"], text=True).strip()
    flags = ["-C", "link-arg=Bridge.o", "-C", "link-arg=View.o", "-C", f"link-arg={runtime}",
             "-l", "framework=Foundation", "-l", "framework=Metal", "-l", "framework=Cocoa",
             "-l", "framework=QuartzCore", "-l", "objc"]
    metallib = compile_slang_metallib(work)
    if metallib is not None:
        os.environ["BOB_METALLIB"] = str(metallib)
        flags += ["--cfg", "bob_slang_metallib"]
    else:
        os.environ.pop("BOB_METALLIB", None)
    return flags


def main():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("Run this build on an Apple Silicon Mac with a native arm64 Python.")
    for tool in ("rustc", "xcrun", "patch"):
        if not shutil.which(tool):
            sys.exit(f"Missing {tool}. See tools/metal/README.md for prerequisites.")
    # The rest is shared with the builds for other systems.
    spec = importlib.util.spec_from_file_location("native", HERE.parent / "native/build.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.build("macos", OUT)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Metal build failed: {error}")
    except subprocess.CalledProcessError as error:
        msg = ((error.stderr or "") + "\n" + (error.stdout or "")).strip()
        lines = msg.splitlines()[:25]
        detail = "\n".join(lines)
        sys.exit(f"Metal build failed: {error}" + (f"\n{detail}" if detail else ""))
