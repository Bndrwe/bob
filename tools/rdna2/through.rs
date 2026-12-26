// Batch only separated, straight through holes in a single convex plate.
// The original operation remains the fallback and owns the inputs throughout.
struct Section {
    ring: Vec<[f64; 2]>,
    z0: f64,
    z1: f64,
    area: f64,
    perimeter: f64,
}

fn side(a: [f64;2], b: [f64;2], p: [f64;2]) -> f64 {
    (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
}

impl Section {
    fn edges(&self) -> impl Iterator<Item=([f64;2],[f64;2])> + '_ {
        self.ring.iter().copied().zip(self.ring.iter().copied().cycle().skip(1))
    }

    fn read(m: &Mesh, pad: f64) -> Option<Self> {
        let n = m.verts.len()/2;
        if !(3..=512).contains(&n) || m.verts.len()!=2*n || m.faces.len()!=n+2 {
            return None;
        }
        // Recognize the precise face conventions of make_box and revolve,
        // including winding. Equal bounds alone cannot rule out hidden cavities.
        let square = n==4 && m.faces.iter().map(Vec::as_slice).eq([
            &[0,2,3,1][..], &[4,5,7,6], &[0,1,5,4], &[2,6,7,3], &[0,4,6,2], &[1,3,7,5]
        ]);
        if !square {
            let end = n as u32;
            if !m.faces[n].iter().copied().eq((0..end).rev()) ||
               !m.faces[n+1].iter().copied().eq(end..2*end) { return None; }
            for i in 0..end {
                let j=(i+1)%end;
                if m.faces[i as usize] != [i,j,j+end,i+end] { return None; }
            }
        }
        let (z0,z1)=(m.verts[0].z.0,m.verts[n].z.0);
        if !z0.is_finite() || !z1.is_finite() || z1-z0<=pad {return None;}
        let mut ring=Vec::with_capacity(n);
        for i in 0..n {
            let (a,b)=(m.verts[i],m.verts[i+n]);
            if !a.x.0.is_finite() || !a.y.0.is_finite() || a.x!=b.x || a.y!=b.y ||
               a.z.0!=z0 || b.z.0!=z1 {return None;}
            ring.push([a.x.0,a.y.0]);
        }
        if square {ring.swap(2,3);}
        let mut area=0.0;
        let mut perimeter=0.0;
        for i in 0..n {
            let (a,b)=(ring[i],ring[(i+1)%n]);
            let length=(a[0]-b[0]).hypot(a[1]-b[1]);
            if length<=pad {return None;}
            // Convexity and simplicity, including rejection of star polygons.
            for (k,&p) in ring.iter().enumerate() {
                if k!=i && k!=(i+1)%n && side(a,b,p)<=pad*length {return None;}
            }
            perimeter+=length;
            area+=0.5*side(ring[0],a,b);
        }
        Some(Self{ring,z0,z1,area,perimeter})
    }
}

fn split_boxes(parts:&[Mesh], pad:f64) -> bool {
    let mut boxes:Vec<_>=parts.iter().map(Mesh::bbox).collect();
    boxes.sort_unstable_by(|a,b| a.0.x.0.total_cmp(&b.0.x.0));
    for (i,&(lo,hi)) in boxes.iter().enumerate() {
        for &(b,c) in &boxes[i+1..] {
            if b.x.0>hi.x.0+pad {break;}
            if boxes_overlap(lo,hi,b,c,rl(pad)) {return false;}
        }
    }
    true
}

pub(crate) fn through_cuts(base:&Mesh, ts:&[Mesh]) -> Option<Mesh> {
    if !(8..=1024).contains(&ts.len()) || std::env::var_os("BOB_SERIAL_CUTS").is_some()
        || ts.iter().map(|t|t.verts.len()).sum::<usize>()>65536 {return None;}
    let (lo,hi)=base.bbox();
    let pad=(1.0+hi.sub(lo).len().0)*1e-6;
    let plate=Section::read(base,pad)?;
    let mut net_area=plate.area;
    let mut perimeter=plate.perimeter;
    if !split_boxes(ts,pad) {return None;}
    for t in ts {
        let hole=Section::read(t,pad)?;
        if hole.z0>=plate.z0-pad || hole.z1<=plate.z1+pad {return None;}
        for (a,b) in plate.edges() {
            let min=pad*(a[0]-b[0]).hypot(a[1]-b[1]);
            if hole.ring.iter().any(|&p|side(a,b,p)<=min) {return None;}
        }
        net_area-=hole.area;
        perimeter+=hole.perimeter;
    }
    let mut cutters=ts[0].clone();
    for t in &ts[1..] {cutters.append(t);}
    // Never apply the generic nudge retry to a combined cutter.
    let result=boolean_try(base,&cutters,Op::Subtract,false);
    let r=report(&result);
    let height=plate.z1-plate.z0;
    let (a,b)=result.bbox();
    // Areas and volumes shrink quadratically and cubically with the unit
    // scale. An absolute tolerance here could hide a missing small bore.
    let close=|x:f64,y:f64| x.is_finite() && y.is_finite() && y>0. && (x-y).abs()<=1e-9*y;
    let extent=hi.sub(lo).len().0;
    let in_bounds=|v:V3| v.len().0<=1e-9*extent;
    if !r.watertight || r.shells!=1 || r.genus!=ts.len() as i64 ||
        r.boundary_edges!=0 || r.nonmanifold_edges!=0 || r.volume.0<=0.0 ||
        !in_bounds(a.sub(lo)) || !in_bounds(b.sub(hi)) ||
        !close(r.volume.0,net_area*height) || !close(r.area.0,2.*net_area+perimeter*height) {
        return None;
    }
    Some(result)
}

// A placement list contains translated copies of ONE primitive. Test individual
// bounds so staggered rows can be joined even if row envelopes overlap.
pub(crate) fn placed_union(parts:Vec<Mesh>) -> Mesh {
    if (16..=2048).contains(&parts.len()) && !parts[0].verts.is_empty() &&
        std::env::var_os("BOB_SERIAL_PLACEMENTS").is_none() {
        let (lo,hi)=parts[0].bbox();
        if split_boxes(&parts,(1.+hi.sub(lo).len().0)*1e-6) {
            let mut m=parts[0].clone();
            for part in &parts[1..] {m.append(part);}
            let v=m.verts.len();
            split_nonmanifold(&mut m);
            if m.verts.len()==v && is_watertight(&m) {return m;}
        }
    }
    union_all(parts)
}
