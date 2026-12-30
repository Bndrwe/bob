// Run with rustc --edition=2021 --test test_nodes.rs in a scratch directory.
type F4 = [f32;4];
struct BvhNode([F4;4]);
include!("rt_nodes.rs");

fn leaf(start:u32,len:u32)->u32 { (len<<27)|start }

fn binary(left:u32,right:u32)->BvhNode {
    BvhNode([[1.,2.,3.,f32::from_bits(left)],[4.,5.,6.,0.],
             [7.,8.,9.,f32::from_bits(right)],[10.,11.,12.,0.]])
}

#[test]
fn empty_and_leaf() {
    let (b,t,r)=pack_rt(&[],0,&[]).unwrap();
    assert!(b.is_empty() && t.is_empty() && r==0);
    let verts=[[1.,2.,3.,0.],[4.,5.,6.,0.],[7.,8.,9.,0.]];
    let (b,t,r)=pack_rt(&[],leaf(0,1),&verts).unwrap();
    assert!(b.is_empty() && r==0 && t.len()==1);
    let points:[f32;12]=[1.,2.,3.,4.,5.,6.,7.,8.,9.,7.,8.,9.];
    assert_eq!(&t[0][..12],&points.map(f32::to_bits));
    assert_eq!(&t[0][12..],&[0,0,0,9]);
}

#[test]
fn four_children_keep_counts_and_primitive_order() {
    let pairs=[binary(1,2),binary(leaf(0,16),leaf(16,1)),binary(leaf(17,1),leaf(18,2))];
    let (b,t,r)=pack_rt(&pairs,0,&[[0.;4];60]).unwrap();
    assert_eq!(r,5);
    assert_eq!(b.len(),1);
    assert_eq!(&b[0][..4],&[0xf000_0000,16<<3,17<<3,0x1000_0000|(18<<3)]);
    let bounds:[f32;6]=[1.,2.,3.,4.,5.,6.];
    assert_eq!(&b[0][4..10],&bounds.map(f32::to_bits));
    assert_eq!(&t[19][12..],&[0,19,19,9]);
}

#[test]
fn missing_children_and_nested_box() {
    let pairs=[binary(1,leaf(3,1)),binary(2,leaf(2,1)),binary(leaf(0,1),leaf(1,1))];
    let (b,_,r)=pack_rt(&pairs,0,&[[0.;4];12]).unwrap();
    assert_eq!(r,5);
    assert_eq!(&b[0][..4],&[21,16,24,u32::MAX]);
    assert_eq!(&b[1][..4],&[0,8,u32::MAX,u32::MAX]);
    assert!(f32::from_bits(b[1][16])>f32::from_bits(b[1][19]));
}

#[test]
fn reject_excess_pending_siblings_before_dispatch() {
    // Deep chain with one continuation and three pending leaves per box.
    let mut pairs=Vec::new();
    let single=leaf(0,1);
    for level in 0..33u32 {
        let i=level*3;
        pairs.push(binary(i+1,i+2));
        pairs.push(binary(if level==32 {single} else {i+3},single));
        pairs.push(binary(single,single));
    }
    assert!(pack_rt(&pairs,0,&[[0.;4];3]).unwrap_err().contains("stack"));
    assert!(pack_rt(&pairs,3,&[[0.;4];3]).is_ok());
}
