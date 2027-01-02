"""Translate Bob's Rattle modules to Rust 2021 in a disposable build directory.

This is specific to Bob. The Rust build keeps the runtime checks and does
not run Rattle's prover. The original .rt files remain the source of truth.
The builds for Metal, for graphics cards (../gpu) and for Windows and macOS (../native) start here.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def translate(work: Path, *, backend="cpu") -> None:
    """Every module of Bob as Rust in `work`, with the functions of Rattle's library that Rust's differ from."""
    modules = {p.stem: p for p in (ROOT / "src").glob("*.rt")}
    modules["kernel"] = ROOT / "kernel/src/lib.rt"
    modules["draw"] = ROOT / "src/render/draw.rt"
    for name, path in modules.items():
        (work / f"{name}.rs").write_text(convert(name, path.read_text(encoding="utf-8"), backend=backend), encoding="utf-8", newline="\n")
    shutil.copy(ROOT / "tools/native/elementary.rs", work)

_DELIMITERS = re.compile(r"""//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[(){}\[\];]""")

# rustc has no fstat: its own way to ask for the disk and the number of a file.
PLACE = """    use std::os::unix::fs::MetadataExt;
    let stat = std::fs::metadata(path).map_or(vec![], |m| {
        [m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64, m.ctime() as u64, m.ctime_nsec() as u64].map(u64::to_ne_bytes).concat()
    });
    let there = !stat.is_empty();
"""


def convert(name: str, source: str, *, backend="metal") -> str:
    """Adapt one module by stem, using 'kernel' for kernel/src/lib.rt."""
    def sub(pattern: str, replacement, expected: int = 1, label: str = "") -> None:
        nonlocal source
        source, count = re.subn(pattern, replacement, source, flags=re.M)
        if count != expected:
            raise ValueError(f"{name}: expected {expected} match(es) for {label or pattern!r}, found {count}")

    def edit(old: str, new: str, expected: int = 1) -> None:
        sub(re.escape(old), lambda _: new, expected)

    def binding(var: str, replace=None, prefix: str = "") -> str:
        return statement(rf"let\s+{var}\s*(?::[^=;]+)?=\s*" + prefix, replace)

    def statement(head: str, replace=None) -> str:
        # A semicolon inside a block, string or line comment does not end a statement.
        nonlocal source
        (start,) = re.finditer(r"^[ \t]*" + head, source, re.M)
        depth = 0
        for token in _DELIMITERS.finditer(source, start.start()):
            ch = token[0]
            if ch == ";" and depth == 0:
                expr = source[start.end():token.start()]
                if replace:
                    source = source[:start.start()] + replace(start[0], expr) + source[token.end():]
                return start[0] + expr + ";"
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                if not depth:
                    break
                depth -= 1
        raise ValueError(f"{name}: unterminated statement matching {head!r}")

    gap = r"(?:\s|//[^\n]*\n)*"

    def pattern(code: str) -> str:
        # Match literal code tokens across whitespace, line comments and trailing commas.
        parts = []
        tokens = re.findall(r"\w+|::|->|&&|\+=|\S", code)
        for i, token in enumerate(tokens):
            part = rf"\b{token}\b" if token.isidentifier() else re.escape(token)
            if token in (")", "}") and (tokens[i - 1].isidentifier() or tokens[i - 1] == ">"):
                part = r"(?:," + gap + ")?" + part
            parts.append(part)
        return gap.join(parts)

    def hook(code: str, replacement: str, prefix: str = r"^[ \t]*") -> None:
        sub(prefix + pattern(code), replacement, label=code)

    if name in ("csg", "export", "fall", "mesh", "ops", "sculpt"):
        # The renderer's lanes have what the traits give as methods.
        source = re.sub(r"^use std::simd::(?:cmp|num)::.*;$", "", source, flags=re.M)
        lanes = re.search(r"^use std::simd::\{?(.*?)\}?;$", source, flags=re.M)
        types = [x for x in lanes[1].split(", ") if x[-1].isdigit()]
        edit(lanes[0], "use crate::render::lanes::{%s, swizzle, swizzle_two};" % ", ".join(types))
        source = re.sub(r"simd_swizzle!\((\w+), \[", r"swizzle(\1, [", source)
        source = re.sub(r"simd_swizzle!\((\w+), (\w+), ", r"swizzle_two(\1, \2, ", source)

    # These attributes and the Drop derive are specific to Rattle. Restrict
    # substitutions to whole attribute lines, leaving strings/comments alone.
    source = re.sub(r"^#\[(?:total|unconfined|derive\(Drop\))\]$", "", source, flags=re.M)
    source = re.sub(r"^#\[derive\(Drop, (\w+(?:, \w+)*)\)\]$", r"#[derive(\1)]", source, flags=re.M)
    # Rattle only: a function that asks nothing of its arguments.
    if name != "render":
        source = source.replace(" + Unconditional)", ")")
    # Unstable in rustc. The room is there, so it is the same as push.
    source = re.sub(r"let _ = ([\w.]+)\.push_within_capacity\(", r"\1.push(", source)
    source = re.sub(r"^( *)(while .+) && (\w+)\.push_within_capacity\((\w+)\)\.is_ok\(\) \{$", r"\1\2 {\n\1    \3.push(\4);", source, flags=re.M)
    if name in ("main", "kernel"):
        edit('#![targets("x86_64-linux")]', "")
    if name == "kernel":
        edit("ghost { from std.List use Mem, Nodup, Perm };", "")
        # Rattle's own steps through a text; Rust has the whole check in its library.
        start = source.index("    let mut i = 0;\n    while i < bytes.len() {")
        end = "    Some(unsafe { std::str::from_utf8_unchecked(bytes) })\n"
        edit(source[start:source.index(end, start) + len(end)], "    std::str::from_utf8(bytes).ok()\n")
        # Bob's contracts are single-line annotations immediately before a body.
        source = re.sub(r"^    ensures \{ [^{}\n]+ \}$(?=\n\{)", "", source, flags=re.M)
    elif name == "main":
        # The heap is Rattle's too: the other programs have that of their system.
        edit("#[global_allocator]\nstatic HEAP: pool::Heap = pool::Heap;\n", "")
        edit("mod at;", "mod kernel;\nmod elementary;\nmod at;")
    elif name == "cli":
        # Rust gives the arguments as texts, and ends the program itself where one is none.
        start = source.index("    while let Some(a) = all.next_bytes() {")
        end = "\n    }\n"
        edit(source[start:source.index(end, start) + len(end)], "    for a in all {\n        args.put(a);\n    }\n")
        edit(" + Copy + Unconditional {", " + Copy {")
        # Rattle's write-failure handler takes a message and a source location.
        edit("core::panicking::abort_at(", "write_failed(", 3)
        start = source.index("    use std::os::{fd::AsRawFd, linux::fstat")
        edit(source[start:source.index("    let name = if there {", start)], PLACE)
        edit("film.into_inner().2", 'film.into_inner().expect("a frame panicked").2')
        edit("all.into_inner().2", 'all.into_inner().expect("a reader panicked").2')
        source = source.replace(".lock()", ".lock().unwrap()")
        source += '\nfn write_failed(msg: &str, _: &[u8]) -> ! { panic!("{msg}") }\n'
    if name == "cli" and backend != "cpu":
        hook("if sc.render.width.saturating_mul(sc.render.height)", "    if sc.render.width.max(8).saturating_mul(sc.render.height.max(8))")
        # The GPU queue has already prepared the frame where motion blur starts.
        hook("prepare_frame(it, src, o, now, n, fps, n > 1)?;", r"""\g<0>
    expose(it, src, o, k, n, fps, sum, t)
}

fn expose(it: &mut Interp, src: &str, o: &Opts, k: usize, n: usize, fps: usize, sum: &mut render::Past, t: std::time::Instant) -> Result<render::Image, Fail> {
    let now = rl(k.f64());""")
        source += "mod frames;\n"
        edit("struct Opts {", "struct Opts {\n    metal: bool,")
        if backend == "metal":
            default = "true"
            gpu = "o.metal = auto::ask();"
            device = '''"metal" | "gpu" => auto::ask(),
                    "cpu" => false,
                    _ => return Err(fail(st("--device expects metal or cpu"))),'''
            devices = r'say(&format!("metal  {}\n", render::device().map_or_else(|e| e, |d| d + " (ray tracing)")));'
            usage = r"view FILE.pipe   (live 3D window)\n  {p} devices\n  render and eval accept --gpu (default) or --cpu"
        else:
            default = "render::wanted()"
            gpu = 'o.metal = true; render::choose("")?;'
            device = '''"gpu" => { render::choose("")?; true }
                    "cpu" => false,
                    n => { render::choose(n)?; true }'''
            devices = "say(&render::devices());"
            usage = r"devices\n  render and eval accept --gpu (the default when there is a card), --device N or --cpu"
            edit("/* spec */", '_ if is(&args[1], "check") => crate::check::run(&args[2..], VERSION, PROJECT_URL).map_err(fail),\n        /* spec */')
        edit("Box::new(Opts {", "Box::new(Opts { metal: " + default + ",")
        hook('let k = pick(a,', '''        match a {
            "--cpu" => { o.metal = false; i += 1; continue; }
            "--gpu" => { %s i += 1; continue; }
            "--device" => {
                i += 1;
                o.metal = match args.get(i).ok_or_else(|| fail(st("--device needs a value")))?.as_str() {
                    %s
                };
                i += 1;
                continue;
            }
            _ => {}
        }
        let k = pick(a,''' % (gpu, device))
        edit("/* spec */", r'''_ if is(&args[1], "devices") => {
            say(&format!("cpu    {} threads\n", std::thread::available_parallelism().map_or(1, |x| x.get())));
            %s
            Ok(())
        }
        /* spec */''' % devices)
        edit(r"""say_s(words!(t!("bob "), VERSION, '\n', PROJECT_URL, '\n'));""", r'say(&format!("{} {}\n{}\n", render::program(), VERSION, PROJECT_URL));')
        edit("spec_text(t)", 'spec_text(t).replace("bob ", &format!("{} ", render::program()))')
        edit("fn usage()", r"""fn usage() -> String {
    let p = render::program();
    bob_usage().replace("bob ", &format!("{p} ")) + &format!("\n  {p} %s")
}

fn bob_usage()""" % usage)
        if backend == "metal":
            source += "mod auto;\nmod view;\n"
            edit("/* spec */", '_ if is(&args[1], "view") => view::run(&args),\n        /* spec */')
            hook("load_images(sc, &mut it.assets)", """    if o.metal {
        auto::check(sc).map_err(fail)?;
    }
    load_images(sc, &mut it.assets)""")
            hook("let img = render::render(sc, &all,", r"    let mut on = |metal| render::render(sc, &all, metal,")
            hook("sum, moment, last, held, &mut Vec::new());", r"""sum, moment, last, held, &mut Vec::new());
    let metal = o.metal && !sc.render.fast && last && moment == 0 && auto::metal(sc);
    let img = match on(metal) {
        Err(e) if metal && auto::instead(&e) => on(false),
        image => image,
    }.map_err(fail)?;""", prefix="")
        else:
            hook("let img = render::render(sc, &all,", "    let img = render::render(sc, &all, o.metal && !sc.render.fast,")
            hook("sum, moment, last, held, &mut Vec::new());", "sum, moment, last, held, &mut Vec::new()).map_err(fail)?;", prefix="")
            # After the first moment the card owns the partial sum. Replay from the original camera.
            edit("struct Opts {", "#[derive(Clone)]\nstruct Opts {")
            hook("let count = moments.f64();", r"\g<0>\n    let held = it.held;\n    let mut cpu = None;")
            binding("img", lambda head, args: "        let o = cpu.as_ref().unwrap_or(o);\n" + head + "match " + args.removesuffix("?") + """ {
            Err(e) if j > 1 && o.metal && sum.0.is_empty() && render::fallback(&e) => {
                cpu = Some(Opts { metal: false, ..o.clone() });
                it.held = held;
                j = 0;
                continue;
            }
            image => image?,
        };""", prefix=rf"(?={pattern('render_image(')})")
        hook("let _ = render::render(sc, &one,", "        let _ = render::render(sc, &one, false,")
        hook("held, &mut hair);", "held, &mut hair).map_err(fail)?;", prefix="")
        hook("render_frames(&mut it,", "frames::run(&mut it,", prefix="")
    elif name == "lang":
        edit("asked.span(", "asked.as_str().span(")
    elif name == "render":
        # Bob 1.0 uses portable SIMD, still unstable in rustc. Keep stable Rust installs working.
        edit("mod draw;", '#[path = "draw.rs"]\nmod draw;')
        edit("use std::simd::cmp::SimdPartialOrd;", "pub(crate) mod lanes;")
        edit("use std::simd::{f32x4, f32x8, f64x2, f64x4, u32x8, u64x4, simd_swizzle, Select};", "use lanes::{f32x4, f32x8, f64x2, f64x4, u32x8, u64x4};")
        source = re.sub(r"simd_swizzle!\((\w+), ", r"lanes::swizzle(\1, ", source)
        edit("use std::simd::num::SimdFloat;", "")
        edit("use std::simd::StdFloat;", "")
        edit(" + Copy + Unconditional,", " + Copy,")
        edit("(dyn Fn(usize) -> bool + Sync + Unconditional)", "(dyn Fn(usize) -> bool + Sync)")
        # Its locks can not be left broken by a panic, as the program ends with it.
        edit("use std::sync::{Arc, Mutex};", "use std::sync::Arc;\nuse lanes::Mutex;")
        # rustc's frames are larger than Rattle's, and Windows gives its first thread 16 MB as well.
        edit("scope.spawn_with_stack(1 << 23, move || while f(next.fetch_add(1, Ordering::Relaxed)) {});",
             'std::thread::Builder::new().stack_size(1 << 24).spawn_scoped(scope, move || while f(next.fetch_add(1, Ordering::Relaxed)) {}).expect("cannot start a thread");')
    elif name == "draw":
        edit("use std::simd::f32x4;", "use lanes::f32x4;")

    if name == "render" and backend != "cpu":
        edit("own: Vec<u64>,", "own: Vec<u64>,\n    bounds: Option<Vec<(V3, V3)>>,")
        edit("own: Vec::new(),", "own: Vec::new(), bounds: None,")
        statement(pattern("pieces("), lambda head, args: head + args + """;
        if let Some(bounds) = &mut self.bounds {
            bounds.resize(mats.len(), if bent { extent(&m.verts) } else { (plo, phi) });
        }""")
        # Restrict the dispatch edits to render's body, which closes at column zero.
        before, source, after = re.split(r"(?ms)(^pub fn render\b.*?^\})", source)
        hook("clock: impl Fn(std::time::Instant) -> Real", r"metal: bool, \g<0>", prefix="")
        hook("hair: &mut Hair) -> Image", "hair: &mut Hair) -> Result<Image, String>", prefix="")
        binding("film", lambda head, value: head + "!metal && (" + value + ");")
        hook("let first = made.meet(", r"    made.bounds = metal.then(Vec::new);\n\g<0>")
        statement(pattern("made.bvh.build("), lambda head, args: """        if !metal || rs.photo && sc.camera.focus <= rl(0.0) && rs.frames <= rl(1.0)
            || held.gain <= rl(0.0) && rs.meter && (rs.tonemap <= 2 || rs.tonemap >= 6) {
    %s%s;
        }""" % (head, args))
        # Dispatch after Bob has placed the flakes and drops.
        statement(pattern("ctx.exp ="), lambda head, value: head + value + """;
    if metal {
    %s
        return gpu::render(&ctx, &cam, made.bounds.as_ref().unwrap(), rs, [w, h, spp], exp, bl, nlights, (moment, last));
    }""" % binding("bl"))
        hook("Image { w, h, rgb, a, stats }", '    Ok(Image { w, h, rgb, a, stats: cat!(stats, " backend=cpu") })')
        source = before + source + after + "\nmod gpu;\npub use gpu::{device, program};\n"
    elif name == "text":
        edit("use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};", '#[path = "render/lanes.rs"]\nmod wide;')
        edit("use std::simd::u8x32;", "use wide::u8x32;")
    elif name == "math":
        edit("use std::simd::u32x8;", '#[path = "render/lanes.rs"]\nmod lanes;\nuse lanes::u32x8;')
        # Rattle's Drop bound means "owns a destructor"; Rust's Drop trait does not.
        source = re.sub(r"<T: (Default)?(?: \+ )?Drop>", lambda m: f"<T: {m[1]}>" if m[1] else "<T>", source)
        # What `put` promises to the prover.
        edit("    ghost with_last: { Self → T → Self };\n\n", "")
        edit("    ghost with_last = { λ old x. old ++ [ x ] };\n\n", "")
        edit("x: T)\n        ensures { self.new ≡ with_last self.old x };", "x: T);")
        # Unstable in rustc: the same but for speed.
        edit("if let Err(x) = self.push_within_capacity(x) {\n            self.put(x);\n        }", "self.push(x);")
    elif name == "export":
        edit("impl Iterator<Item = [u8; W]> + Drop)", "impl Iterator<Item = [u8; W]>)")
        if backend == "metal":
            for fn in ("crc_table", "crc", "adler"):
                sub(rf"^((?:pub\s+)?fn\s+){fn}(?=\s*\()", rf"\1bob_{fn}")
            source += """
#[path = "render/checksum.rs"]
mod checksum;
use checksum::{crc, crc_table};
pub use checksum::adler;
"""
    elif name == "files":
        edit("self.texts.span(", "self.texts.as_str().span(")
    elif name == "fall":
        edit("use std::num::MaybeNan;", "")
        edit("MaybeNan<f32>", "f32")
        source = source.replace("MaybeNan::<f32>::new(", "f32::from(")
    elif name == "fluid":
        edit("use std::simd::cmp::SimdPartialOrd;", "")
        edit("use std::simd::{Select, StdFloat};", "use crate::render::lanes::Mutex;")
        edit("use std::sync::Mutex;", "")
        source = source.replace("derive(Default, Drop)", "derive(Default)")
    elif name == "real":
        # Rust f64 already admits NaNs and float-to-integer casts saturate.
        edit("use std::num::MaybeNan;", "")
        edit("fn wide(x: f64) -> MaybeNan<f64>", "fn wide(x: f64) -> f64")
        edit("MaybeNan::new(x)", "x")
        edit("fn narrow(x: MaybeNan<f64>)", "fn narrow(x: f64)")
        edit("std::num::casts::FloatCast::cast(x)", "x as i64")
        edit("std::num::casts::FloatCast::cast(self.0)", "self.0 as _", 2)
        # As Rattle works them out: the system's own differ in the last bit.
        edit("x.$f($($y)?)", "crate::elementary::$f(x $(, $y)?)")
        edit("self.0.powi(e)", "crate::elementary::powi(self.0, e)")

    if name not in ("main", "kernel"):
        source = re.sub(r"(?<![\w:])kernel::", "crate::kernel::", source)

    # Keep rustc style allowances local to translated modules.
    if name != "main":
        source = "#![allow(unused_parens, unused_imports, unused_assignments, unused_comparisons, dead_code)]\n" + source
    return source
