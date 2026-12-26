"""Local Bob 1.0.1 Win64 CPU + AMD HIP (gfx1030). Builds a new exe, never installs it."""
import ast
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
from win64 import source_files, carry_windows_extensions, once
from comgr import compile_device

PR = '99446706a106ef596d0bf2ba6ff1d751d3d2951e'
PR_SHA = 'b93dbd45c3fcc4095fb701dff31c9d1b2c783cbcd85183327127aace07dcf9ac'


def load_rocm(cache):
    path = cache/'hip.zip'
    if not path.exists():
        subprocess.run(['curl.exe','-fsSL','--max-time','120',
                        'https://codeload.github.com/BenjaminHornung/bob/zip/'+PR,'-o',path],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PR_SHA:
        raise ValueError('Unexpected ROCm source archive')
    with zipfile.ZipFile(path) as z:
        if z.comment.decode() != PR:
            raise ValueError('Unexpected ROCm revision')
        base = 'bob-'+PR+'/tools/rocm/'
        return {p[len(base):]:z.read(p).decode('utf8') for p in z.namelist()
                if p.startswith(base) and p.endswith(('.py','.hip','.rs','.pipe'))}


def device_code(hip):
    # Same include order as the original translation unit, no HIP host headers.
    source = (HERE/'device.hip').read_text(encoding='utf8') + '\n'
    for name in re.findall(r'#include "(kernels/\w+\.hip)"', hip['bridge.hip']):
        code = re.sub(r'^#(?:include|pragma once).*$', '', hip[name], flags=re.M)
        source += f'\n#line 1 "{name}"\n{code}\n'
    source += '\n'.join(l for l in hip['bridge.hip'].splitlines() if l.startswith('static_assert('))

    # Radiance through dielectric interfaces, aligned with 1.0.1 render.rt.
    # Bump/refraction corrections after YichengQiao/bob fe5dda87debcf66ce93cb96c9d6dedcbd012e753.
    source = once(source,'F3 h = s.n;', 'F3 h = n;')
    source = once(source,'ggx_sample_h(s.n, m.rough', 'ggx_sample_h(n, m.rough')
    guard = 'if (dot(transmitted, s.ng) >= 0.0f) break;'
    source = once(source,guard,guard+'\n                    beta *= 1.0f / (eta * eta);')
    start = source.index('F3 g = F3(mat_fbm')
    end = source.index('\n            }',start)
    source = source[:start]+'''F4 noise = mat_fbm(F3(dot(q, f), dot(q, side) * 0.25f, q.z), 4);
                grad = (f * noise.x + side * (noise.y * 0.25f)) * fabsf(n.z);'''+source[end:]
    start = source.index('if (kind == SH_RIPPLE) {',source.index('float e = 0.025f / safeScale;'))
    end = source.index('\n            } else {',start)
    source = source[:start]+'g = grad * scale;'+source[end:]
    source = once(source, 'struct BvhNode { float4 lo; float4 hi; uint4 meta; };',
                  'struct BvhNode { float4 lo, hi, lo2, hi2; };')
    source = once(source,'sizeof(BvhNode) == 48','sizeof(BvhNode) == 64')
    # 1.0.1 added rectangular emitters. Store the second dimension in cone.z.
    source = once(source,'float v = (rng.f() - 0.5f) * size;', 'float v = (rng.f() - 0.5f) * l.cone.z;')
    source = once(source,'cosine * size * size','cosine * size * l.cone.z')
    source = once(source,'-dn * size * size','-dn * size * l.cone.z')
    source = once(source,'xyz(l.bitangent))) > 0.5f * size','xyz(l.bitangent))) > 0.5f * l.cone.z')
    source = source[:source.index('BOB_DEV bool closest_hit(')] + (HERE/'traverse.hip').read_text('utf8') + '\n' + source[source.index('BOB_DEV bool surface('):]
    start = source.index('    bool opaque = sc.cfg->options.z',source.index('BOB_DEV F3 visibility('))
    end = source.index('\n}',start)
    source = source[:start]+'''    F3 tr(1.0f);
    TriHit ignored;
    return walk<true>(sc,o,d,1e-7f,maxT,ignored,tr) ? F3(0.0f) : tr;'''+source[end:]
    return transparent_png(source).encode()


def transparent_png(source):
    # Keep the CPU convention: average only rays that hit, encode coverage
    # as straight alpha, and skip lens/bloom. An unused World field is the flag.
    source = once(source, 'Rng& rng, F3& albedo, F3& normal) {',
                  'Rng& rng, F3& albedo, F3& normal, bool& miss) {')
    source = once(source, 'if (!found) {\n                F3 skyColor',
                  'if (!found) {\n                miss |= bounce == 0;\n                F3 skyColor')
    source = once(source, 'const u32* order,', 'u32* coverage,')
    source = once(source, 'info, pixels, nodes, order};', '''info, pixels, nodes, nullptr};
    const bool clear = cfg->world.hdri.y > 0.0f;
    u32 hits = clear && job.x ? coverage[id] : 0u;''')
    source = once(source, 'F3 c = trace_path(sc, o, d, rng, albedo, normal);',
                  '''bool miss = false;
        F3 c = trace_path(sc, o, d, rng, albedo, normal, miss);
        if (clear && miss) continue;
        ++hits;''')
    source = once(source, '    outputs[id] = sum;', '''    if (clear) {
        coverage[id] = hits;
        // Map hit-only sums onto the existing fixed-spp denoiser inputs.
        // Preserve both the mean and the variance of that mean.
        if (hits && job.x + job.y == cfg->frame.z && hits < cfg->frame.z) {
            float n = float(cfg->frame.z);
            float scale = n / float(hits);
            F3 mean = xyz(sum.color) / float(hits);
            float l = lum(mean);
            float var = fmaxf(0.0f, sum.color.w / float(hits) - l*l);
            sum.color = f4(mean*n, n*(l*l + var*scale));
            sum.normal = f4(xyz(sum.normal)*scale, sum.normal.w);
            sum.albedo = f4(xyz(sum.albedo)*scale, sum.albedo.w);
        }
    }
    outputs[id] = sum;''')
    return once(source, 'to_byte(srgb.z), 255);', '''to_byte(srgb.z),
        cfg->world.hdri.y > 0.0f ? to_byte(float(__builtin_bit_cast(u32,out[i])) / float(cfg->frame.z)) : 255);''')


def patch_cli(src):
    src = once(src, 'struct Opts {', 'struct Opts {\n    gpu: bool,')
    src = once(src, 'let mut o = Opts { json:', 'let mut o = Opts { gpu: false, json:')
    src = once(src, '            "--json" => o.json = true,', '''            "--cpu" => o.gpu = false,
            "--gpu" => o.gpu = true,
            "--device" => {
                o.gpu = match next(i)?.as_str() {
                    "hip" | "rocm" | "gpu" => true,
                    "cpu" => false,
                    _ => return Err(st("--device expects hip or cpu")),
                };
                i += 1;
            }
            "--json" => o.json = true,''')
    src = once(src,'cli.span(4, n))',r'''cli.span(4, n), "\n  bob devices\n  render / eval: --gpu (HIP gfx1030), --cpu (default), --device hip|cpu")''')
    src = once(src,'        "spec" => {',r'''        "devices" => {
            say(&format!("cpu    {} threads (default)\n", std::thread::available_parallelism().map_or(1, |x| x.get())));
            say(&format!("hip    {}\n", render::device()?));
            Ok(())
        }
        "spec" => {''')
    src = once(src,'cat!("bob ", VERSION,', 'cat!("bob ", VERSION, " (local Win64 CPU + HIP gfx1030, slot/washer/bundle)",')
    src = once(src,'    let batch = o.scripts.len()', '''    if o.gpu && o.renders.is_empty() && !o.exts.iter().any(|s|matches!(s.as_str(),"png"|"gif"|"y4m")) {
        return Err(st("--gpu accelerates rendering only. Supply --render FILE.png or render --out FILE.png."));
    }
    let batch = o.scripts.len()''')
    return once(src, 'render::render(sc, &all, || rl(start.elapsed().as_secs_f64()) * 1000.0);',
                'render::render(sc, &all, o.gpu, || rl(start.elapsed().as_secs_f64()) * 1000.0)?;')


def patch_render(src, hip):
    # Reuse the checked, pinned PR's host scene construction. Preserve Bob's own CLI,
    # frame order and CPU implementation instead of its Linux CLI / linker changes.
    tree = ast.parse(hip['build.py'])
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('edit','patch_render')]
    ns = {}
    exec(compile(tree,'rocm/build.py','exec'),ns)
    src = ns['patch_render'](src)
    start = src.index('    // ROCm traverses a single-precision BVH')
    end = src.index('    };',start)
    src = src[:start]+'    let bvh = Bvh::build(tris, attrs);'+src[end+6:]
    src = once(src,'    // ROCm computes no alpha coverage: transparent frames use the CPU path.\n    let gpu = gpu && !rs.transparent;', '')
    return src


def packed_scene(source):
    # Replace the Linux FFI bridge. Keep the MIT-licensed packing and BVH code.
    source = source.replace('use std::ffi::{c_char, c_void};','use std::ffi::c_void;\nmod winhip;')
    source = source[:source.index('#[repr(C)]\nstruct Timings')] + source[source.index('const _: ()'):]
    source = source[:source.index('extern "C" {')] + source[source.index('fn text('):]
    source = source[:source.index('pub fn device()')] + '''pub fn device() -> Result<String, String> {
    winhip::device()
}

''' + source[source.index('fn blob<T>'):]
    source = once(source,'    let bounces = u32::try_from', '''    let begin = std::time::Instant::now();
    let bounces = u32::try_from''')
    source = source[:source.index('    let mut timing = Timings')] + '''    let packed_ms = begin.elapsed().as_secs_f64()*1000.0;
    // All ten arrays outlive the synchronous execution and the final image copy.
    let timing = unsafe {
        winhip::execute(&buffers,settings,rs.denoise && spp < 4096,&mut rgba,cfg.frame)
    }.map_err(|msg|format!("HIP: {msg} (use --cpu for the reference renderer)"))?;
''' + source[source.index('    let mut rgb = Vec::with_capacity'):]
    source = source[:source.index('    let stats = format!(')] + r'''    let stats = format!(
        "render backend=hip {w}x{h} spp={spp} bounces={bounces} tris={n} lights={nlights} device=\"{}\" pack={packed_ms:.3}ms upload={:.3}ms trace={:.3}ms finish={:.3}ms jobs={}",
        timing.name, timing.upload, timing.trace, timing.finish, timing.jobs
    );
''' + source[source.index('    Ok(Image { w, h, rgb'):]
    source = source[:source.index('/// One node of the single-precision')] + '''#[repr(C)]
struct BvhNode([F4;4]);

''' + source[source.index('#[repr(C)]\nstruct Blob'):]
    source = once(source,'size_of::<BvhNode>() == 48','size_of::<BvhNode>() == 64')
    source = source[:source.index('/// Median-split')] + (HERE/'pairs.rs').read_text('utf8') + '\n' + source[source.index('pub(super) fn render('):]
    source = once(source,'let (nodes, order) = build_bvh(&bvh.tris);','let (nodes, root) = pack_pairs(bvh)?;')
    source = once(source,'        blob(&order),','')
    source = once(source,'l.cos_in.to_f32(), 0.0, 0.0','l.cos_in.to_f32(), l.size2.to_f32(), 0.0')
    source = once(source,'all(|&x| x) as u32, 0]','all(|&x| x) as u32, root]')
    source = once(source,'[ctx.env.rot.to_f32(), 0.0, 0.0, 0.0]',
                  '[ctx.env.rot.to_f32(), rs.transparent as u32 as f32, 0.0, 0.0]')
    source = once(source,'if bloom.0 > 0.0 && h > 16_384','if !rs.transparent && bloom.0 > 0.0 && h > 16_384')
    source = once(source,'bloom.0.min(1.0) as f32, rs.lens.to_f32()',
                  'if rs.transparent { 0.0 } else { bloom.0.min(1.0) as f32 }, if rs.transparent { 0.0 } else { rs.lens.to_f32() }')
    source = once(source,'    Ok(Image { w, h, rgb, a: Vec::new(), stats })',
                  '''    let a = if rs.transparent { rgba.chunks_exact(4).map(|v| v[3]).collect() } else { Vec::new() };
    Ok(Image { w, h, rgb, a, stats })''')
    return source


def build(cache, rustc, dest, extension):
    if dest.exists():
        raise FileExistsError(dest)
    cache.mkdir(exist_ok=True,parents=True)
    dest.parent.mkdir(exist_ok=True,parents=True)
    repo = HERE.parents[1]
    paths = [*(repo/'src').glob('*.rt'),repo/'kernel/src/lib.rt',
             repo/'tools/metal/compat.py',repo/'tools/metal/lanes.rs']
    src = {p.relative_to(repo).as_posix():p.read_text('utf8') for p in paths}
    carry_windows_extensions(src,source_files(cache,'port'))
    hip = load_rocm(cache)
    ns = {}
    exec(compile(src['tools/metal/compat.py'],'upstream/compat.py','exec'),ns)
    with tempfile.TemporaryDirectory(prefix='bob-win-hip-') as tmp:
        wd = Path(tmp)
        mod = wd/'render'
        gpu = mod/'gpu'
        gpu.mkdir(parents=True)
        for key,value in src.items():
            if not key.endswith('.rt') or not (key.startswith('src/') or key=='kernel/src/lib.rt'):
                continue
            name = 'kernel' if key.startswith('kernel/') else Path(key).stem
            code = ns['convert'](name,value)
            if name=='cli':
                code = patch_cli(code)
            if name=='render':
                code = patch_render(code,hip)
            (wd/(name+'.rs')).write_text(code,encoding='utf8',newline='\n')
        (mod/'lanes.rs').write_text(src['tools/metal/lanes.rs'],encoding='utf8',newline='\n')
        (mod/'gpu.rs').write_text(packed_scene(hip['gpu.rs']),encoding='utf8',newline='\n')
        shutil.copyfile(HERE/'winhip.rs',gpu/'winhip.rs')
        kernel = device_code(hip)
        soft = compile_device(kernel)
        (gpu/'gfx1030.co').write_bytes(soft)
        extension(wd, kernel, soft)
        subprocess.run([rustc,'--edition=2021','-O','-C','target-cpu=x86-64-v3',
                        '-C','codegen-units=1','-C','strip=symbols','-C','link-arg=/STACK:16777216',
                        '-C','link-arg=/Brepro','main.rs','-o',wd/'bob.exe'],cwd=wd,check=True)
        shutil.copyfile(wd/'bob.exe',dest)
    print('SHA256',hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
    subprocess.run([dest,'--version'],check=True)
    subprocess.run([dest,'devices'],check=True)
