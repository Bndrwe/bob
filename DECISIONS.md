# BOB-GP-01 design choices
- Concatenate positional meshes using Mesh::append. List conversion can trigger union_all. Grouping flattens geometry and retains no hierarchy, per-child materials or editable child transforms. Overlaps double-count volume. Use add for a solid union.
- Support pivot=(x,y,z) only on rot and rotate. Reuse T(p) R T(-p) in current mesh coordinates. Reject ambiguous centers and malformed pivots. Preserve legacy origin behavior and user-defined parameter names.
- Use inferred lexical edges for Rattle navigation. The index can miss overloaded functions and include false matches. Its counts are not coverage.
- Compare against independently rotated corners with tolerance for rounded CLI JSON, and compare the whole result against origin. A one-unit shift must fail. Bounds alone cannot establish vertex correspondence.

## BOB-SG-02
Use immutable reference-counted nodes to share branches. Compute world = parent_world * local per occurrence. Local = T(position) T(pivot) Rz Ry Rx S T(-pivot). Avoid decomposition under inherited nonuniform scale. Three.js Object3D and Group serve as the independent reference (https://threejs.org/manual/en/scenegraph.html). Guard traversal at 64 levels and 65,536 expanded mesh instances. These limits do not bound the size of individual meshes.

## BOB-IK-03
Solve the two-link XY problem analytically using atan2 and the factored triangle area, then filter both elbow signs against local limits. Never clip a requested pose to a different target. Use Three.js r180 Bone forward kinematics to verify the independent solution. Keep the solver separate from mesh creation. Geometry examples are illustrative overlapping shells.
