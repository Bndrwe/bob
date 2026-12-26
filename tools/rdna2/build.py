"""Build local Win64 Bob with separate software and hardware HIP modules."""
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent
import hip_build as base
from win64 import once
from optimize import optimize


def patch(path, *edits, append=''):
    code = path.read_text('utf8')
    for target, value in edits:
        code = once(code, target, value)
    path.write_text(code + append, 'utf8', newline='\n')


def sampled(kernel, balanced):
    s = once(kernel.decode(),'u32 bounce = 0, queued = 0, splits = 0;',
             'u32 bounce = 0, queued = 0, splits = 0, vertex = 0;')
    if balanced:
        begin = s.index('BOB_DEV F3 direct_sample(')
        end = s.index('BOB_DEV F3 sample_diffuse(',begin)
        sample = s[s.index('    LightSample ls;',begin):s.index('    if (ls.dist <= 0.0f',begin)]
        sample = once(sample, 'if (pdf <= 0.0f) return F3(0.0f);',
                      'if (pdf <= 0.0f) { LightSample bad = {}; return bad; }')
        s = (s[:begin]+'BOB_DEV LightSample candidate(const Scene& sc, F3 p, Rng& rng, u32 index) {\n'
             +sample+'    return ls;\n}\n\n'+s[end:])
    start = s.index('            for (u32 j = 0; j < nSamples; ++j) {')
    end = s.index('            float r = rng.f();',start)
    return (s[:start]+(HERE/('reservoir.hip' if balanced else 'lighting.hip')).read_text('utf8')+'\n'+s[end:]).encode()


def extend(wd, kernel, soft):
    patch(wd/'cli.rs',
        ('gpu: bool,','gpu: bool, rt: bool, light_mode: u32,'),
        ('Opts { gpu: false,','Opts { gpu: false, rt: false, light_mode: 0,'),
        ('"--gpu" => o.gpu = true,','"--gpu" => { o.gpu = true; o.rt = false; },'),
        ('"--cpu" => o.gpu = false,','''"--cpu" => { o.gpu = false; o.rt = false; },
            "--rt" => { o.gpu = true; o.rt = true; },
            "--light-mode" => {
                o.light_mode = match next(i)?.as_str() {
                    "full" => 0, "balanced" => 1, "preview" => 2,
                    _ => return Err(st("--light-mode expects full, balanced or preview")),
                };
                i += 1;
            },'''),
        ('o.gpu = match next(i)?.as_str() {','''let device = next(i)?;
                o.rt = matches!(device.as_str(), "hiprt" | "rt");
                o.gpu = match device.as_str() {
                    "hiprt" | "rt" => true,'''),
        ('    if o.gpu && o.renders.is_empty()', '''    if !o.gpu && o.light_mode>0 {
        return Err(st("--light-mode requires --gpu or --rt"));
    }
    if o.gpu && o.renders.is_empty()'''),
        ('--device expects hip or cpu','--device expects hip, hiprt or cpu'),
        ('--device hip|cpu','--rt (RDNA2 hardware intersections), --device hip|hiprt|cpu, --light-mode full|balanced|preview (GPU, full by default)'),
        ('render::render(sc, &all, o.gpu,','render::render(sc, &all, o.gpu, o.rt, o.light_mode,'),
        ('--gpu accelerates rendering only.', '--gpu and --rt accelerate rendering only.'),
        ('CPU + HIP gfx1030','CPU + HIP + RDNA2 RT gfx1030 lighting+CSG'),
        (r'say(&format!("hip    {}\n", render::device()?));',
         r'''say(&format!("hip    {}\n", render::device()?));
            say("hiprt  same gfx1030 GPU, RDNA2 hardware BVH4 + triangles (--rt)\n");'''))
    mod = wd/'render'
    patch(wd/'render.rs',
        ('gpu: bool, clock: C','gpu: bool, rt: bool, light_mode: u32, clock: C'),
        ('exp, bl, nlights);','exp, bl, nlights, rt, light_mode);'))
    patch(mod/'gpu.rs',
        ('nlights: usize,\n)','nlights: usize,\n    rt: bool,\n    light_mode: u32,\n)'),
        ('    let cfg = Config {', '''    let light_mode=if lights.len()>=4 {light_mode} else {0};
    let mode_name=["full","balanced","preview"][light_mode as usize];
    let cfg = Config {'''),
        ('jobs={}', 'jobs={} light_mode={mode_name}'),
        ('let (nodes, root) = pack_pairs(bvh)?;', '''let (nodes, root) = pack_pairs(bvh)?;
    let (hw,triangles,root) = if rt { pack_rt(&nodes,root,&vertices)? }
                              else { (Vec::new(),Vec::new(),root) };
    let vertices = if rt { Vec::new() } else { vertices };
    let nodes = if rt { Vec::new() } else { nodes };'''),
        ('blob(&vertices),','if rt { blob(&triangles) } else { blob(&vertices) },'),
        ('blob(&nodes),','if rt { blob(&hw) } else { blob(&nodes) },'),
        ('&mut rgba,cfg.frame)','&mut rgba,cfg.frame,rt,light_mode)'),
        ('let stats = format!(','''let backend = if rt {"hiprt"} else {"hip"};
    let stats = format!('''),
        ('render backend=hip ','render backend={backend} '),
        append='\n'+(HERE/'rt_nodes.rs').read_text('utf8'))
    gpu = mod/'gpu'
    patch(gpu/'winhip.rs',
        ('const CODE:', '''const GPU_CODE: [[&[u8];3];2] = [
    [CODE,include_bytes!("balanced-hip.co"),include_bytes!("preview-hip.co")],
    [include_bytes!("gfx1030-rt.co"),include_bytes!("balanced-rt.co"),include_bytes!("preview-rt.co")]
];
const CODE:'''),
        ("fn load(api: &'static Api)", "fn load(api: &'static Api, rt: bool, light_mode: u32)"),
        ('&mut module,CODE.as_ptr()', '&mut module,GPU_CODE[rt as usize][light_mode as usize].as_ptr()'),
        ('frame: [u32;4])','frame: [u32;4], rt: bool, light_mode: u32)'),
        ('Frame::load(api)?','Frame::load(api,rt,light_mode)?'),
        ('let cfg = buf[0];','''if rt && (buf[9] as usize % 128 != 0 || buf[1] as usize % 64 != 0) {
        return Err("Unaligned hardware BVH allocation".into());
    }
    let cfg = buf[0];'''))
    optimize(wd)
    code = kernel.decode()
    # Remove the software intersection functions from the RT translation unit.
    code = code[:code.index('BOB_DEV bool hit_tri(')] + code[code.index('BOB_DEV float reciprocal('):]
    # Shading, bevels and emissive triangles use the same triangle storage as RT.
    code = once(code,'BOB_DEV F3 geometric_normal(','''BOB_DEV void unpack_rt(const Scene& sc, u32 tri, float4 (&v)[3]) {
    const float4* p = sc.vertices + 4u * tri;
    v[0] = {p[0].x, p[0].y, p[0].z, 0.f};
    v[1] = {p[0].w, p[1].x, p[1].y, 0.f};
    v[2] = {p[1].z, p[1].w, p[2].x, 0.f};
}
BOB_DEV F3 geometric_normal(''')
    code = code.replace('const float4* v = sc.vertices + 3u * tri;', 'float4 v[3]; unpack_rt(sc,tri,v);')
    code = once(code, 'const float4* v = sc.vertices + e.tri * 3u;', 'float4 v[3]; unpack_rt(sc,e.tri,v);')
    code = code[:code.index('BOB_DEV float box_t(')] + code[code.index('BOB_DEV bool visible_through('):]
    code = (code[:code.index('// Surface rays need the closest hit.')]
            + (HERE/'rt_walk.hip').read_text('utf8') + '\n'
            + code[code.index('BOB_DEV bool closest_hit('):])
    obj = base.compile_device(code.encode())
    opcode = b'image_bvh64_intersect_ray'
    if (opcode in base.compile_device(soft,disassemble=True)
            or base.compile_device(obj,disassemble=True).count(opcode)<4):
        raise RuntimeError('Unexpected gfx1030 RT instruction count')
    (gpu/'gfx1030-rt.co').write_bytes(obj)
    # Keep full-sampling machine code unchanged when grouped sampling is off.
    for mode in ('balanced','preview'):
        for backend,src in [('hip',kernel),('rt',code.encode())]:
            obj = base.compile_device(sampled(src, mode=='balanced'))
            (gpu/f'{mode}-{backend}.co').write_bytes(obj)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--rustc',default='rustc.exe')
    args = p.parse_args()
    base.build(args.cache.resolve(),args.rustc,args.out.resolve(),extend)
