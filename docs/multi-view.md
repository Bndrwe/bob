# Repeatable static camera renders

A static modeling script can be evaluated once and rendered from several
named cameras, without launching a process and building the mesh BVH for each:

    bob eval model.pipe --scene --out model.glb \
      --view "front;front.png;0,-4,2;0,0,0.5;40" \
      --view "side;side.png;4,0,2;0,0,0.5;40;640x480" \
      --view "lit;lit.png;3,-3,2;0,0,0.5;35;800x600;lighting.pipe"

Pass each semicolon-separated descriptor as a single quoted argument. The
camera position and target use the source scene's XYZ coordinates and units
(Z up); FOV is in degrees. PNG filenames and view names must be distinct.
The optional extent overrides the base script or --size. To pass a lighting
preset, specify the extent first. Semicolons are delimiters, not escaped
filename characters.

The optional preset is a separate Pipe file containing only direct world(),
sky(), sun(), and light() calls with literal arguments. It starts with the
base world and lights; world fields override and light calls append. It cannot
change the HDRI image, create geometry, invoke user functions or change
camera/render settings. The base lighting is restored for every next view.
Each still is metered separately. --render base.png also renders the
script's camera before the named stills. --out has its normal meaning
and exports the original scene/camera. --json includes the render statistics
in invocation order; bvh_reused=false identifies the initial BVH build,
and true identifies its reuse.

Named views support stills only: no batch/variants, animation clips, multiple
frames, or motion blur (unless --fast disables it). Metal/GPU builds render
these named stills on the CPU because this feature reuses the CPU mesh BVH,
not device-specific acceleration structures. Existing invocations without
--view use exactly the ordinary renderer path.

The input script and presets cannot be overwritten by named-view jobs; aliases
and duplicates, including case-only output names, are rejected. All preset
syntax and supported directives are checked before writing any output. As
with normal Bob commands, a later render or file I/O failure can leave
outputs that were already written.
