// Pack Bob's existing binned-SAH nodes; leaf vertices and attributes have
// already been permuted together. The high five bits store the leaf count.
fn pack_pairs(bvh: &super::Bvh) -> Result<(Vec<BvhNode>, u32), String> {
    if bvh.tris.is_empty() { return Ok((Vec::new(),0)); }
    if bvh.tris.len() >= 1<<27 { return Err("HIP triangle limit exceeded".into()); }
    let tag = |(index,count): (u32,u32)| -> Result<u32,String> {
        if count == 0 { return Ok(index); }
        if count > 16 { return Err("Oversized BVH leaf".into()); }
        Ok((count << 27) | index)
    };
    let mut nodes = Vec::with_capacity(bvh.pairs.len());
    for pair in &bvh.pairs {
        let b = pair.b.map(|v| v.to_array().map(|x| x as f32));
        let bounds = |j:usize,side:usize,t:u32| {
            [b[side][j],b[side+2][j],b[side+4][j],f32::from_bits(t)]
        };
        nodes.push(BvhNode([bounds(0,0,tag(pair.kid[0])?),bounds(0,1,0),
                            bounds(1,0,tag(pair.kid[1])?),bounds(1,1,0)]));
    }
    let root = tag(bvh.root)?;
    // Reject pathological depth on the host instead of dropping branches on the GPU.
    let mut todo = vec![(root,0u32)];
    while let Some((node,depth)) = todo.pop() {
        if node >> 27 != 0 { continue; }
        if depth >= 64 { return Err("HIP BVH depth exceeds 64. Use --cpu.".into()); }
        let pair = &nodes[node as usize].0;
        for j in [0,2] { todo.push((pair[j][3].to_bits(),depth+1)); }
    }
    Ok((nodes,root))
}
