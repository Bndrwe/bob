"""AAA Quixel/UE5 visual judge rubric constants, prompts, thresholds, and fix hints.

License: MIT.
"""

from __future__ import annotations

PASS_COMPOSITE = 7.5
PASS_MIN_AXIS = 6.5
CG_SLOP_CAP = 6.0
FLAG_THRESHOLD = 0.45
FLAT_FRAME_LUMA_STD = 2.0
FLAT_FRAME_EDGE_MEAN = 0.25

# Reference comparison penalty thresholds (--ref)
REF_PALETTE_DE_LIMIT = 12.0
REF_PERCEPTUAL_DIST_LIMIT = 0.30
REF_FFT_MICRO_MIN_BASE = 0.08
REF_FFT_MICRO_RATIO_MIN = 0.60
REF_FFT_MICRO_DROP_MAX = 0.10

RELIEF_SLOP_FLAGS: tuple[str, ...] = (
    "flat_painted_texture",
    "blobby_displacement",
    "procedural_voronoi_slop",
    "coarse_bristle_shell",
    "synthetic_noise_contour",
    "missing_contact_ao",
)

CG_SLOP_FLAGS: frozenset[str] = frozenset({
    "clay_look",
    "broccoli_canopy",
    "pinecone_feathers",
    "stick_limbs",
    "floating_parts",
    "flat_painted_texture",
    "blobby_displacement",
    "procedural_voronoi_slop",
    "coarse_bristle_shell",
    "synthetic_noise_contour",
    "missing_contact_ao",
})

FLAG_THRESHOLDS: dict[str, float] = {
    "clay_look": 0.42,
    "broccoli_canopy": 0.45,
    "pinecone_feathers": 0.45,
    "stick_limbs": 0.45,
    "floating_parts": 0.48,
    "bad_framing": 0.50,
    "flat_painted_texture": 0.45,
    "blobby_displacement": 0.45,
    "procedural_voronoi_slop": 0.42,
    "coarse_bristle_shell": 0.42,
    "synthetic_noise_contour": 0.42,
    "missing_contact_ao": 0.45,
}

# Strict AAA Quixel / Unreal Engine 5 photographic rubric calibration
GRADE_VALUES: dict[str, float] = {"A": 1.0, "B": 2.8, "C": 4.8, "D": 7.4, "E": 9.5}

AXIS_PROMPTS: dict[str, str] = {
    "organic_realism": (
        "Strictly judge photographic realism against real Quixel Megascans / Unreal Engine 5 film renders.\n"
        "A) Clay, play-doh, plasticine, crude toy, or broken CGI\n"
        "B) Dated 2005-2012 game graphics, plastic CG shading, sparse shell bristles, or synthetic procedural noise\n"
        "C) Noticeable mid-tier CGI / indie game render that still clearly looks computer-generated\n"
        "D) High-end modern AAA photorealistic render with believable natural variation and grounding\n"
        "E) Indistinguishable from a real DSLR photograph or path-traced Quixel/UE5 film frame\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "anatomy_silhouette": (
        "Strictly judge natural silhouette, macro-form breakup, and physical grounding against real photography.\n"
        "A) Broken, blobby, crude sticks, or primitive boxes/blocks pasted on flat planes\n"
        "B) Stiff, blocky, low-poly, or ungrounded shapes lacking natural erosion and organic breakup\n"
        "C) Simple stylized or basic game silhouette with visible geometric regularity\n"
        "D) Well-proportioned natural silhouette with realistic edge breakup and grounded contact\n"
        "E) Lifelike AAA photogrammetry-grade form, silhouette, and physical integration\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "material_microdetail": (
        "Strictly judge PBR microdetail (fine soil grains, mineral fractures, real grass blades, moss, bark, feathers) vs Quixel/UE5.\n"
        "A) Smooth clay blob, flat painted texture, solid broccoli mass, or chunky pinecone plates\n"
        "B) Coarse sparse bristles (scrub-brush/stubble shell), synthetic Voronoi contour lines, or plastic noise\n"
        "C) Blurry or repetitive game texture with weak high-frequency micro-detail\n"
        "D) Crisp multi-scale PBR micro-geometry, natural roughness variation, and fine organic blades/grains\n"
        "E) Photorealistic Quixel/UE5 micro-geometry, sub-pixel grain, and physically accurate PBR response\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "lighting_composition": (
        "Strictly judge physical lighting, deep contact ambient occlusion (AO) where objects meet ground, contrast, and framing.\n"
        "A) Flat harsh CG lighting, missing contact AO shadows under bases, or broken framing\n"
        "B) Weak studio/game lighting with pale ungrounded object-to-ground seams and low dynamic range\n"
        "C) Acceptable neutral lighting, but soft/missing contact crevices or dated CG look\n"
        "D) Natural directional sunlight, rich dynamic range, and crisp dark contact AO in base crevices\n"
        "E) Cinematic UE5/photographic lighting, deep physically grounded contact AO, and masterful composition\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
}

SLOP_PROMPTS: dict[str, str] = {
    "clay_look": "Does this 3D render look like clay, play-doh, plastic, dated CGI, or a low-poly game asset? Answer Yes or No:",
    "broccoli_canopy": "Does this image show a tree canopy shaped like a solid green blob or broccoli instead of individual leaves? Answer Yes or No:",
    "pinecone_feathers": "Does this image show bird feathers shaped like chunky pinecone scales or stiff plates? Answer Yes or No:",
    "stick_limbs": "Do the legs, roots, or limbs look like crude sticks, tubes, or blocky pegs? Answer Yes or No:",
    "floating_parts": "Are any parts visibly floating or disconnected from the body or ground? Answer Yes or No:",
    "bad_framing": "Is the main subject badly cropped, off-center, or mostly cut off? Answer Yes or No:",
    "flat_painted_texture": "Is a flat 2D pattern painted onto a smooth cylinder, cone, sphere, or flat ground plane? Answer Yes or No:",
    "blobby_displacement": "Do any surfaces look like lumpy, glossy, puffed-up blobs, corn kernels, or crumpled bumpy balls with dark pinched creases? Answer Yes or No:",
    "procedural_voronoi_slop": "Do any rocks, terrain, or objects show generic Voronoi cells, crumpled foil texture, or mottled airbrushed CGI blotches? Answer Yes or No:",
    "coarse_bristle_shell": "Does the grass, turf, moss, or fur look like sparse, coarse, stiff bristles, stubble, or scrub-brush hairs poking out of flat ground (shell texturing artifacts)? Answer Yes or No:",
    "synthetic_noise_contour": "Do rock faces, strata, or terrain show artificial dark contour lines, procedural Voronoi cracks, terraced noise steps, or repetitive synthetic blotches on smooth faces? Answer Yes or No:",
    "missing_contact_ao": "Do rocks, blocks, or objects resting on the ground lack deep dark contact ambient occlusion shadows right where their bases touch the ground, making them look pasted on? Answer Yes or No:",
}

FIX_HINTS: dict[str, str] = {
    "clay_look": "Eliminate clay/plastic/dated-CG look: add multi-scale silhouette breakup, micro-roughness variation, and photorealistic PBR detail.",
    "broccoli_canopy": "Replace solid blob/broccoli canopy with alpha-cutout or geometric individual leaf clusters, open air gaps, and visible interior twigs.",
    "pinecone_feathers": "Replace chunky overlapping plate/pinecone feathers with sleek overlapping plumage contours, barb texture, and smooth wing-to-body transitions.",
    "stick_limbs": "Replace crude stick/tube legs or roots with organic tapered anatomy, joint articulation, and natural ground flare.",
    "floating_parts": "Ground and weld all disconnected or floating sub-parts with proper anatomical attachment and contact shadows.",
    "bad_framing": "Reframe camera to center the full subject with balanced margins and clean three-quarter readability.",
    "flat_painted_texture": "Replace flat 2D painted textures on smooth primitives with real 3D overlapping geometry, layered relief, and true silhouette detail.",
    "blobby_displacement": "Eliminate blobby/corncob/meatball vertex displacement and dark pinched crevices: lower naive heightfield amplitude, use directional overlapping relief, and fix normals.",
    "procedural_voronoi_slop": "Eliminate obvious Voronoi cells, crumpled aluminum-foil noise, and airbrushed CGI blotches: build multi-scale physically grounded surface detail and natural roughness.",
    "coarse_bristle_shell": "Eliminate sparse coarse shell bristles (scrub-brush/stubble look): increase strand density, taper blades with varied bend/clumping, and add dense undergrowth base coverage.",
    "synthetic_noise_contour": "Eliminate synthetic dark noise/Voronoi contour lines and stepped strata bands: blend multi-octave fracture micro-grain with physically eroded edges instead of smooth faces with etched dark lines.",
    "missing_contact_ao": "Add real contact ambient occlusion and crevice darkening where rocks/blocks meet the ground, plus skirt/debris transition so objects are physically grounded.",
    "is_utility": "Image flagged as utility/non-aesthetic by Apple Vision; improve composition, contrast, and visual polish.",
}
