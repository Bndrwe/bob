// Keep sibling nodes adjacent. The roots occupy slots 1 and 2 and
// descendants are copied in pairs. The GPU uses leaf starts directly.
fn join_nodes(mut out:Vec<Node>, mut left:Vec<Node>, mut right:Vec<Node>, mid:usize)->Vec<Node> {
    out[0].start=1;
    let right_offset=left.len()+1;
    for (nodes,internal,leaf) in [(&mut left,2,0),(&mut right,right_offset,mid)] {
        for node in nodes {
            node.start+=if node.count==0 {internal as u32} else {leaf as u32};
        }
    }
    out.push(left[0]);
    out.push(right[0]);
    out.extend_from_slice(&left[1..]);
    out.extend_from_slice(&right[1..]);
    out
}
