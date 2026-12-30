// Binned SAH and primitive order come from Bob. Collapse two binary levels
// into one four-child node. No spatial splitting (transparent crossings must
// be counted once). See AMD RDNA 2 ISA, tables 49 and 50.
fn pack_rt(pairs: &[BvhNode], root: u32, verts: &[F4])
    -> Result<(Vec<[u32;32]>,Vec<[u32;16]>,u32),String> {
    let n = verts.len()/3;
    if n == 0 { return Ok((Vec::new(),Vec::new(),0)); }
    if n > (1<<25) { return Err("RT leaf index exceeds 25 bits, use --gpu".into()); }
    // Low three bits select the hardware node type. Boxes hold up to four
    // software tags returned in near-first order. A leaf tags a run of 1..16
    // consecutive 64-byte triangles, with count minus one in bits 31..28.
    fn encode(id:u32, depth:usize, pairs:&[BvhNode], out:&mut Vec<[u32;32]>)
        -> Result<u32,String> {
        if id>>27 != 0 {
            return Ok((((id>>27)-1)<<28) | ((id & 0x07ff_ffff)<<3));
        }
        let mut children = [([0f32;4],[0f32;4]);4];
        let mut len = 0;
        let p = &pairs[id as usize].0;
        for j in [0,2] {
            let child = p[j][3].to_bits();
            if child>>27 == 0 {
                let c = &pairs[child as usize].0;
                for k in [0,2] {
                    children[len] = (c[k],c[k+1]);
                    len += 1;
                }
            } else {
                children[len] = (p[j],p[j+1]);
                len += 1;
            }
        }
        let pending = depth + len - 1;
        if pending > 96 { return Err("RT traversal stack would exceed 96, use --gpu".into()); }
        let index = out.len();
        out.push([0;32]);
        let mut node = [0u32;32];
        for (i,(lo,hi)) in children.iter().enumerate() {
            let active = i < len;
            node[i] = if active { encode(lo[3].to_bits(),pending,pairs,out)? } else { u32::MAX };
            for k in 0..3 {
                node[4+i*6+k] = if active {lo[k]} else {f32::MAX}.to_bits();
                node[7+i*6+k] = if active {hi[k]} else {f32::MIN}.to_bits();
            }
        }
        out[index] = node;
        Ok(((index as u32)<<4) | 5)
    }
    let mut words = Vec::with_capacity(pairs.len()/2);
    let rt_root = encode(root,0,pairs,&mut words)?;
    let mut triangles = Vec::with_capacity(n);
    for (i,v) in verts.chunks_exact(3).enumerate() {
        let mut dst = [0;16];
        for k in 0..4 {
            dst[k*3..k*3+3].copy_from_slice(&v[k.min(2)].map(f32::to_bits)[..3]);
        }
        dst[12..16].copy_from_slice(&[0,i as u32,i as u32,9]);
        triangles.push(dst);
    }
    Ok((words,triangles,rt_root))
}
