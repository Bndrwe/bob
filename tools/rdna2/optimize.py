"""Checked transformations for the Rust compatibility build. Keep Rattle sources usable."""
from pathlib import Path
import re
from win64 import once

HERE=Path(__file__).resolve().parent


def model(source):
    source=once(source,'                let ts = self.tools(&a)?;\n                for t in &ts {',
        '''                let ts = self.tools(&a)?;
                if let Some(result)=crate::csg::through_cuts(&base,&ts) {
                    return Ok(mesh_val(result));
                }
                for t in &ts {''')
    source=once(source,'m = union_all(parts);','m = crate::csg::placed_union(parts);')
    # Generate the matcher from upstream's table so aliases cannot drift.
    aliases=re.search(r'const ALIASES: &str = "([^"]+)";',source)
    table=aliases.group(1).split()
    choices=' | '.join('("'+k+'","'+v+'")' for k,v in (word.split(':') for word in table))
    source=once(source,aliases.group(0),f'fn alias(k:&str,n:&str)->bool {{ matches!((k,n),{choices}) }}')
    source=once(source,'has_pair(ALIASES, k, name)','alias(k,name)')
    source=once(source,'if !has_pair(&asked, name, "") {',
                'if !asked.split_ascii_whitespace().any(|word|word==name) {')
    source=once(source,'if let Value::Mesh(m) = &v {\n                        let mut mm = (**m).clone();',
                'if let Value::Mesh(m) = v {\n                        let mut mm = *m;')
    for op in ['translate(t)','scale(s)']:
        source=once(source,'                m.transformed(&Mat::'+op+')\n',
                    '                m.transform(&Mat::'+op+');\n                m\n')
    source=once(source,'pub enum Expr {','pub enum Expr {\n    Ready(usize),')
    source=once(source,'pub struct Interp {','pub struct Interp {\n    ready:Vec<Option<Box<Mesh>>>,')
    source=once(source,'Interp { scene: Scene::new()', 'Interp { ready:Vec::new(), scene: Scene::new()')
    source=once(source,'        prog.reverse();','        self.ready=plan_solids(&mut prog,self.strict);\n        prog.reverse();')
    source=once(source,'            Expr::Num(v) => Ok(Value::Num(*v)),',
                '''            Expr::Ready(i) => Ok(Value::Mesh(self.ready[*i].take().ok_or("Invalid precomputed solid")?)),
            Expr::Num(v) => Ok(Value::Num(*v)),''')
    source=once(source,'let mut m = make_cyl(r, h, segs);',
                'let mut m = make_cyl(r, h, arc_steps(a,r,segs,false)?);')
    source=once(source,'let mut m = make_pipe(ro, ri, h, segs);',
                'let mut m = make_pipe(ro, ri, h, arc_steps(a,ro,segs,false)?);')
    source=once(source,'let mut m = make_cone(r0, r1, h, segs);',
                'let mut m = make_cone(r0, r1, h, arc_steps(a,fmax(r0,r1),segs,false)?);')
    source=once(source,'            make_sphere(r, segs, rings)',
                '            make_sphere(r, arc_steps(a,r,segs,false)?, arc_steps(a,r,rings,true)?)')
    source=once(source,'let mut m = make_torus(big, r, segs, rings);',
                'let mut m = make_torus(big, r, arc_steps(a,big+r,segs,false)?, arc_steps(a,r,rings,false)?);')
    return source+'\n'+(HERE/'model.rs').read_text('utf8')


def render(source):
    # A subtree has its own node indices and a disjoint slice of the
    # permutation. Rebase interior indices and leaf offsets as it is linked.
    start=source.index('        let mut nodes: Vec<Node> = Vec::with_capacity(n);')
    end=source.index('        // Free the build temporaries',start)
    split=source[start:end].replace('(*idx.at(k))','idx[k]').replace('(*idx.at(a))','idx[a]')
    # Only fork at the root of each slice. Beyond this point the existing
    # iterative SAH code continues unchanged, including its tie-breaking.
    def fork_at_root(match):
        indent=match[1]
        return indent+'''if ni==0 && workers>1 && n>=32768 && mid>=1024 && n-mid>=1024 {
'''+indent+'''    let (left,right)=idx.split_at_mut(mid);
'''+indent+'''    let (a,b)=std::thread::scope(|scope|{
'''+indent+'''        let other=scope.spawn(||build_nodes(boxes,right,workers/2));
'''+indent+'''        let a=build_nodes(boxes,left,workers-workers/2);
'''+indent+'''        (a,other.join().expect("BVH worker failed"))
'''+indent+'''    });
'''+indent+'''    return join_nodes(nodes,a,b,mid);
'''+indent+'''}
'''+match[0]
    split,n=re.subn(r'^( +)let l = nodes\.len\(\);',fork_at_root,split,flags=re.M)
    if n!=2: raise ValueError('Unexpected SAH splitter')
    source=source[:start]+'''        let workers=if gpu {std::thread::available_parallelism().map_or(1,usize::from).min(8)} else {1};
        let nodes=build_nodes(&boxes,&mut idx,workers);
'''+source[end:]
    source=once(source,'        stack = Vec::new();\n','')
    source=once(source,'mut attrs: Vec<TriAttr>) -> Bvh {','mut attrs: Vec<TriAttr>, gpu:bool) -> Bvh {')
    source=once(source,'let (quads, first) = quads(&nodes, &tris);',
                '''let (quads,first) = if gpu {
            (Vec::new(),nodes.iter().map(|node|node.start).collect::<Vec<u32>>())
        } else {quads(&nodes,&tris)};''')
    source=once(source,'    let t_start = clock();','''    let t_start = clock();
    let warm = gpu.then(||std::thread::spawn(gpu::prepare));''')
    source=once(source,'let bvh = Bvh::build(tris, attrs);','''let bvh = Bvh::build(tris, attrs, gpu);
    if let Some(task)=warm {task.join().map_err(|_|"HIP initialization thread failed")??;}''')
    return source+'\n'+(HERE/'tree.rs').read_text('utf8')+'''
fn build_nodes(boxes:&[(V3,V3)],idx:&mut [usize],workers:usize)->Vec<Node> {
        let n=idx.len();
'''+split+'        nodes\n}\n'


def cli(s):
    s=once(s,'    let mut chosen: Vec<(String, Mesh)> = Vec::new();',
           '    let mut chosen: Vec<(&str, &Mesh)> = Vec::new();')
    s=once(s,'            chosen.push((st(n), m.clone()));','            chosen.push((n, m));')
    s=once(s,'            chosen.push((st(&sc.last), m.clone()));','            chosen.push((&sc.last, m));')
    s=once(s,'let refs: Vec<(&str, &Mesh)> = chosen.iter().map(|(n, m)| (n.as_str(), m)).collect();',
           'let refs = &chosen;')
    return s


def optimize(wd):
    gpu=wd/'render/gpu.rs'
    gpu.write_text(gpu.read_text('utf8')+'\npub(super) fn prepare()->Result<(),String>{winhip::prepare()}\n',
                   'utf8',newline='\n')
    for file,transform in [('lang',model), ('render',render), ('cli',cli)]:
        p=wd/(file+'.rs')
        p.write_text(transform(p.read_text('utf8')),'utf8',newline='\n')
    p=wd/'csg.rs'
    key='pub fn union_all(mut parts: Vec<Mesh>) -> Mesh {'
    csg=once(p.read_text('utf8'),key,key+'\n    if let Some(m)=separated_union(&parts) {return m;}')
    p.write_text(csg+'\n'+(HERE/'disjoint.rs').read_text('utf8')+'\n'+(HERE/'through.rs').read_text('utf8'),'utf8',newline='\n')
