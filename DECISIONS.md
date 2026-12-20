# BOB-GP-01 design choices
- Concatenate positional meshes using Mesh::append. List conversion can trigger union_all. Grouping flattens geometry and retains no hierarchy, per-child materials or editable child transforms. Overlaps double-count volume. Use add for a solid union.
- Support pivot=(x,y,z) only on rot and rotate. Reuse T(p) R T(-p) in current mesh coordinates. Reject ambiguous centers and malformed pivots. Preserve legacy origin behavior and user-defined parameter names.
- Use inferred lexical edges for Rattle navigation. The index can miss overloaded functions and include false matches. Its counts are not coverage.
- Compare against independently rotated corners with tolerance for rounded CLI JSON, and compare the whole result against origin. A one-unit shift must fail. Bounds alone cannot establish vertex correspondence.

## BOB-SG-02
Use immutable reference-counted nodes to share branches. Compute world = parent_world * local per occurrence. Local = T(position) T(pivot) Rz Ry Rx S T(-pivot). Avoid decomposition under inherited nonuniform scale. Three.js Object3D and Group serve as the independent reference (https://threejs.org/manual/en/scenegraph.html). Guard traversal at 64 levels and 65,536 expanded mesh instances. These limits do not bound the size of individual meshes.

## BOB-IK-03
Solve the two-link XY problem analytically using atan2 and the factored triangle area, then filter both elbow signs against local limits. Never clip a requested pose to a different target. Use Three.js r180 Bone forward kinematics to verify the independent solution. Keep the solver separate from mesh creation. Geometry examples are illustrative overlapping shells.

## BOB-IK-04
Keep geometry-independent solving in src/ik.rt. The language adapter in src/lang.rt owns argument parsing and path traversal. Three.js stays a test-only dependency. Enumerate signed radius and elbow branches, pick valid equivalent turns nearest the seed, filter joint steps and minimize squared angular change. At a vertical target keep the previous feasible yaw. At a folded origin retain feasible yaw and elevation. Greedy selection has no lookahead, velocity planning, independent tool orientation or collision model. A discontinuity can still occur without a suitable step cap.

## BOB-IK-05
Share candidate enumeration in src/ik.rt. Isolate spherical wrist mathematics in src/wrist.rt. Use the rotated offset to find the wrist center, then remove forearm rotation from target orientation. Compare equivalent Euler branches by six-axis displacement. With aligned axes split the observable correction equally across roll and yaw. This is a local choice. Degenerate arm poses retain the spatial solver's representative yaw or elevation. No path lookahead, physical wrist stops or collision model. The script adapter owns argument handling and path iteration.

## BOB-MP-06
Keep plan6 separate from greedy ik6_path. src/planner.rt performs layered search with predecessor tracking. Sample feasible singular wrist splits at the ends and midpoint of the hard-stop interval. src/collision.rt inflates the capsule radius by a midpoint motion bound and recursively subdivides uncertain edges. At depth ten, reject unresolved edges. This can reject valid motion. Detours receive twice the sum of the two squared changes so splitting a straight edge cannot lower its cost.
