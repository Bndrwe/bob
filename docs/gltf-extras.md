# Exporting custom glTF extras

Bob's geometry can carry small consumer-defined metadata without changing its
appearance. The part operator `tag()` accepts two independent optional keyword
lists of key/value pairs:

```
_beam = box(1,0.2,0.1) | mat("steel")
beam = _beam | tag(node=[("component","beam"),("part_id",12)],
                   material=[("finish","galvanized"),("inspection",true)])
copy = beam | move(2,0,0) | tag(node=[("part_id",13)])
```

Run `bob eval --scene --out example.glb example.pipe`. The first list is
written as `nodes[].extras`; the second as `materials[].extras`. This is
not a glTF extension, skinning scheme, or a rendering parameter, and does not
alter the corresponding glTF PBR properties.

Keys are quoted strings 1–64 UTF-8 bytes. `bob_` is reserved for Bob-owned
extras. Values are finite Bob numbers, quoted strings up to 1024 UTF-8 bytes,
or the boolean literals `true` and `false`. Up to 128 distinct keys are
allowed in each object. Both lists may be omitted or empty; repeated keys
override only that key, including zero and false. Nested lists/objects and
arbitrary expressions producing meshes or skeletons are rejected. Keys are
ordered deterministically when exported, independent of insertion order.

Tags follow a part through ordinary copies, transforms, material edits and
instancing. Node-only metadata does not change exported material identity.
Material metadata is included in material deduplication, so differently
tagged materials remain separate even when their PBR appearance is equal;
identical metadata with reordered keys can share the same material.
Existing Bob-owned extras can coexist. Parts with any tags are intentionally
left separate by `--merge`, with the usual skipped-parts notice, because
atlas merging would otherwise discard their identity or metadata.

Combining parts into one shape (boolean/join operations) keeps the resultant
part's single material and metadata, rather than combining all input tag
objects. Tag the result after such operations when it needs a new identity.
Tags are export-only: this does not parse extras during GLB loading or
promise preservation in STL/OBJ/other exporters.

Regression: `BOB=/path/to/bob python3 bench/test_export_tags.py`; optionally
set `BOB_BASELINE` to a pristine v1.4 binary for exact untagged export parity.
