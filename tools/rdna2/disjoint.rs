// Prove that every *pair of groups* in the original balanced union is
// separated. Looking only at individual boxes can change the merge path.
fn separated_union(parts:&[Mesh]) -> Option<Mesh> {
    if parts.len()<4 || parts.iter().any(|m|m.faces.is_empty()) {return None;}
    let mut groups:Vec<_>=parts.iter().map(Mesh::bbox).collect();
    while groups.len()>1 {
        let mut n=0;
        for i in (0..groups.len()).step_by(2) {
            let (mut lo,mut hi)=groups[i];
            if i+1<groups.len() {
                let (b,c)=groups[i+1];
                let margin=(1.0+hi.sub(lo).len()+c.sub(b).len())*1e-6;
                if boxes_overlap(lo,hi,b,c,fmax(EPS,margin)) { return None; }
                lo=lo.min(b);
                hi=hi.max(c);
            }
            groups[n]=(lo,hi);
            n+=1;
        }
        groups.truncate(n);
    }
    // Append in the same order with the first mesh's material. Defer fan
    // validation to the end only when no vertex or edge needs repair.
    let mut combined=parts[0].clone();
    for part in &parts[1..] {combined.append(part);}
    let n=combined.verts.len();
    split_nonmanifold(&mut combined);
    if combined.verts.len()!=n || !is_watertight(&combined) {return None;}
    Some(combined)
}
