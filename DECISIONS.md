# BOB-GP-01 design choices
- Concatenate positional meshes using Mesh::append. List conversion can trigger union_all. Grouping flattens geometry and retains no hierarchy, per-child materials or editable child transforms. Overlaps double-count volume. Use add for a solid union.
- Support pivot=(x,y,z) only on rot and rotate. Reuse T(p) R T(-p) in current mesh coordinates. Reject ambiguous centers and malformed pivots. Preserve legacy origin behavior and user-defined parameter names.
- Use inferred lexical edges for Rattle navigation. The index can miss overloaded functions and include false matches. Its counts are not coverage.
- Compare against independently rotated corners with tolerance for rounded CLI JSON, and compare the whole result against origin. A one-unit shift must fail. Bounds alone cannot establish vertex correspondence.
