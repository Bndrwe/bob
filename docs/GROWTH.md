# Procedural tree surfaces

This experimental Bob-Pipe primitive builds indexed rings and foliage from a deterministic seed. It does not load another application or a vegetation DLL.

```text
trunk = stem(seed=42, sides=32, intervals=48)
```

The default part is raw wood. Set branches above zero to add a crown. Use part="wood" or part="leaves" to generate shaded growth. Authored attributes are in metres, Y up, with bottom-left UVs. The standard mesh remains Z up. Export preserves the source indices, normals, TEXCOORD_0 and linear _PIGMENT values on unmodified surfaces. Pigment can exceed one.

## High resolution profile

This is a specialized ring layout. For a paired export put wood first and leaves second, with the same recipe and seed. Both parts must be selected. Use the same number of sides and intervals on both.

```text
wood = stem(part="wood",seed=42,branches=10,forks=5,sides=128,intervals=144,surfaceRoots=0.7)
leaves = stem(part="leaves",seed=42,branches=10,forks=5,sides=128,intervals=144,surfaceRoots=0.7)
```

```sh
bob eval --full --scene --height-map height.png --out tree.glb tree.pipe
bob eval --full --scene --height-map height.png --plant-maps maps --out painted.glb tree.pipe
```

Height input is an unfiltered, single-channel, 4096-square, 16-bit PNG. Detail uses three reduced height bands. Wood alone exports the intermediate rings and twigs. The paired path adds lateral shoots, folded leaves, surface scatter, fruit, junction corrections and UV splits. It can require several GiB of memory. The layout and allocation limits still need broader testing.

Optional fruitSites points pair with fruitOffsets values (fraction along the last segment, lateral direction). Each point selects a shoot tip within 1 cm. Optional jointAnchor limits the local collar correction to the first fork within 25 mm of that point. Both are in growth coordinates.

The painted profile expects all eight parts. Supply bark_basecolor.png, bark_normal.png, bark_roughness.png and the corresponding leaf files in maps. Base colour is pre-exposed by 1.6 in linear light, with foliage opacity stored in alpha. Roughness maps use green for roughness and zero blue for metallic. The three lines of profile.txt set scene title, generator metadata and image name prefix. Use Bob for the generator unless reproducing an existing profile. The exported GLB contains mesh and material data. Studio scenes, cameras and .blend serialization are separate.

## Procedural textures

The optional tree-maps command creates a 4096-square bark surface with displacement and a 2048-square leaf atlas with four different silhouettes. It also writes six PNGs for the painted material profile. Use a fresh directory since the command overwrites its named outputs. The generator takes no mesh or texture inputs.

```sh
mkdir maps
bob tree-maps maps
printf 'Tree\nBob\ntree_\n' > maps/profile.txt
bob eval --full --scene --height-map maps/source_bark_height.png --plant-maps maps --out tree.glb tree.pipe
```

## Tests

Run python tools/test_growth.py /path/to/bob for input validation, ring counts, repeatability and exported attributes. Run python tools/test_tree_maps.py /path/to/bob for the full texture test. Native Rattle compilation and proofs remain unverified. The development comparison used a temporary Rust compatibility build with proof annotations removed.
