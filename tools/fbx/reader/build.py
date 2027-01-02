"""Build the optional native FBX reader and writer on this machine."""
import argparse
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def module(path):
    spec = importlib.util.spec_from_file_location(path.parent.name + "_build", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare(stage, work):
    fbx = module(HERE.parent / "build.py")
    fbx.prepare(stage)
    native = module(stage / "tools/native/build.py")
    edit = fbx.edit
    edit(stage / "src/spec.txt", "Bob writes FBX and does not read it\\.", r"""FBX input is in metres.
 load("scene.fbx",parts=true) imports the scene and clips. Use part="name" for one mesh, clip="name" and time=seconds for a pose.
 shape="name",weight=1 sets a blend shape before linear skinning. See docs/FBX-reader.md for limits.""")
    subprocess.run([sys.executable, "tools/text/pack.py"], cwd=stage, check=True)
    native.translate(work)
    (work / "render").mkdir()
    shutil.copy(stage / "tools/metal/lanes.rs", work / "render")
    native.host(work)
    if sys.platform != "linux":
        native.words(work)
    if os.name == "nt":
        native.windows(work)

    # Keep both the stock build and the writer-only build dependency free.
    for name in ("Cargo.toml", "Cargo.lock", "fbx_read.rs", "fbx_load.rs", "fbx_inspect.rs"):
        shutil.copy(HERE / name, work)
    edit(work / "main.rs", "^mod read;$", "mod read;\nmod fbx_read;")
    edit(work / "read.rs", "^pub struct Loaded \\{$", r"\g<0>\n    pub fbx: Option<crate::fbx_read::Asset>,")
    edit(work / "rig.rs", "^impl Rig \\{$", r"""impl Rest {
    pub fn imported(p: V3, s: Share) -> Self {
        Self { p, s, n: V3::zero(), own: (0, rl(0.0)), hot: false }
    }
}

impl Rig {""")
    cli = work / "cli.rs"
    # A direct FBX conversion exports the neutral geometry and the initial
    # percent separately. A picture or an OBJ needs the evaluated geometry.
    edit(cli, r"^                it.assets.put\(load_file.*;$", r"""\g<0>
                if let Some(asset) = it.assets.last_mut().and_then(|f| f.fbx.as_mut()) {
                    asset.transfer = transfer_fbx(path, o)?;
                }""")
    shape = work / "fbx_shape.rs"
    edit(shape, r"^struct Shape \{$", r"\g<0>\n    initial: Real,")
    edit(shape, r"Shape \{ name, offsets:", "Shape { initial: rl(0.0), name, offsets:")
    edit(shape, r"^impl Track \{$", r"""\g<0>
    pub fn set_initial(&mut self, percent: Real) {
        self.shapes.last_mut().unwrap().initial = percent;
    }""")
    edit(shape, r"f.double\(rl\(0.0\)\);", "f.double(shape.initial);")
    edit(shape, r'f.number\("DeformPercent", rl\(0.0\)\);', 'f.number("DeformPercent", shape.initial);')
    edit(cli, r"^    put!\(out, if json .*;$", r"""    if let Some(asset) = &f.fbx {
        describe_fbx(asset, json, &mut out);
    }
\g<0>""")
    edit(cli, 'stl obj ply off 3mf glb gltf"', 'stl obj ply off 3mf glb gltf fbx"')
    edit(cli, r"read::Loaded \{ path,", "read::Loaded { fbx: None, path,")
    edit(cli, r"^    let f: &mut read::Loaded = &mut all;$", r"""\g<0>
    if k == 7 {
        crate::fbx_read::load(&data, f).map_err(|why| words!(&f.path, ": FBX: ", why))?;
        return Ok(all);
    }""")
    edit(cli, r"^    fbx_variants\(.*\?;$", r"""\g<0>
    if kind(&o.script, READS) == 7 {
        if let Some(asset) = it.assets.iter().find(|f| f.path == o.script).and_then(|f| f.fbx.as_ref()).filter(|a| a.transfer) {
            asset.sliders(&it.scene, chosen, &takes, &mut rec)?;
        }
    }""")
    lang = work / "lang.rs"
    edit(lang, r"^        // Primitives\.$", r"""        if matches!(name, "load" | "import") {
            if let Some(v) = self.load_fbx(a)? { return Ok(v); }
        }
\g<0>""")
    for path, module_name in [(lang, "fbx_load"), (cli, "fbx_inspect")]:
        with path.open("a", encoding="utf-8") as f:
            f.write(f'\ninclude!("{module_name}.rs");\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    target = ROOT / "target/reader"
    target.mkdir(parents=True, exist_ok=True)
    flags = ["-Awarnings"]  # As in tools/native/build.py
    if platform.machine().lower() in ("amd64", "x86_64"):
        flags.append("-Ctarget-cpu=x86-64-v3")
    if os.name == "nt":
        stack = "-Wl,--stack,16777216" if "windows-gnu" in subprocess.check_output(
            ["rustc", "-vV"], text=True) else "/STACK:16777216"
        flags.append("-Clink-arg=" + stack)
    with tempfile.TemporaryDirectory(prefix="fbx-read-") as directory:
        work = Path(directory)
        prepare(work / "stage", work)
        cmd = ["cargo", "build", "--locked", "--target-dir", str(target)]
        if not args.debug:
            cmd.append("--release")
        subprocess.run(cmd, cwd=work, check=True, env=dict(os.environ, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags)))
    exe = "bob-fbx-read" + (".exe" if os.name == "nt" else "")
    print(target / ("debug" if args.debug else "release") / exe)


if __name__ == "__main__":
    main()
