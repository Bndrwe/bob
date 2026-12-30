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


def extend(wd, kernel, soft):
    patch(wd/'cli.rs',
        ('gpu: bool,','gpu: bool, rt: bool,'),
        ('Opts { gpu: false,','Opts { gpu: false, rt: false,'),
        ('"--gpu" => o.gpu = true,','"--gpu" => { o.gpu = true; o.rt = false; },'),
        ('"--cpu" => o.gpu = false,','''"--cpu" => { o.gpu = false; o.rt = false; },
            "--rt" => { o.gpu = true; o.rt = true; },'''),
        ('o.gpu = match next(i)?.as_str() {','''let device = next(i)?;
                o.rt = matches!(device.as_str(), "hiprt" | "rt");
                o.gpu = match device.as_str() {
                    "hiprt" | "rt" => true,'''),
        ('--device expects hip or cpu','--device expects hip, hiprt or cpu'),
        ('--device hip|cpu','--rt (RDNA2 hardware intersections), --device hip|hiprt|cpu'),
        ('render::render(sc, &all, o.gpu,','render::render(sc, &all, o.gpu, o.rt,'),
        ('--gpu accelerates rendering only.', '--gpu and --rt accelerate rendering only.'),
        ('CPU + HIP gfx1030','CPU + HIP + RDNA2 RT gfx1030 optimized'),
        (r'say(&format!("hip    {}\n", render::device()?));',
         r'''say(&format!("hip    {}\n", render::device()?));
            say("hiprt  same gfx1030 GPU, RDNA2 hardware BVH4 + triangles (--rt)\n");'''))
    mod = wd/'render'
    patch(wd/'render.rs',
        ('gpu: bool, clock: C','gpu: bool, rt: bool, clock: C'),
        ('exp, bl, nlights);','exp, bl, nlights, rt);'))
    patch(mod/'gpu.rs',
        ('nlights: usize,\n)','nlights: usize,\n    rt: bool,\n)'),
        ('let (nodes, root) = pack_pairs(bvh)?;', '''let (nodes, root) = pack_pairs(bvh)?;
    let (hw,triangles,root) = if rt { pack_rt(&nodes,root,&vertices)? }
                              else { (Vec::new(),Vec::new(),root) };
    let vertices = if rt { Vec::new() } else { vertices };
    let nodes = if rt { Vec::new() } else { nodes };'''),
        ('blob(&vertices),','if rt { blob(&triangles) } else { blob(&vertices) },'),
        ('blob(&nodes),','if rt { blob(&hw) } else { blob(&nodes) },'),
        ('&mut rgba,cfg.frame)','&mut rgba,cfg.frame,rt)'),
        ('let stats = format!(','''let backend = if rt {"hiprt"} else {"hip"};
    let stats = format!('''),
        ('render backend=hip ','render backend={backend} '),
        append='\n'+(HERE/'rt_nodes.rs').read_text('utf8'))
    gpu = mod/'gpu'
    patch(gpu/'winhip.rs',
        ('const CODE:', 'const RT_CODE: &[u8] = include_bytes!("gfx1030-rt.co");\nconst CODE:'),
        ("fn load(api: &'static Api)", "fn load(api: &'static Api, rt: bool)"),
        ('&mut module,CODE.as_ptr()', '&mut module,(if rt {RT_CODE} else {CODE}).as_ptr()'),
        ('frame: [u32;4])','frame: [u32;4], rt: bool)'),
        ('Frame::load(api)?','Frame::load(api,rt)?'),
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


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--rustc',default='rustc.exe')
    args = p.parse_args()
    base.build(args.cache.resolve(),args.rustc,args.out.resolve(),extend)
