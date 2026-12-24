# Wrap flat 3MF for PrusaSlicer MMU

`bob_slicer_project.py` is a standard-library-only formatter for an existing core 3MF file.
It does not require a Bob binary or a running session. Use a millimetre model containing one
named build item per flat, already-positioned mesh, with core base materials and one display
colour per printable part. Bake build transforms first. The script deliberately rejects
transforms and instances it cannot preserve instead of silently moving parts.

```sh
python3 tools/bob_slicer_project.py flat.3mf project.3mf \
  --settings '{"slots":{"body":1,"trim":2},"modifiers":{"dense_core":85},"layer":0.25,"nozzle":0.5}'
```

## From a Bob model

Bob 1.2 writes the input directly. Set `units("mm")` and give each part its colour:

```sh
printf 'units("mm")\nbody=mat(box(30,30,4),color=(1,0,0))\ntrim=mat(box(10,10,4,at=(0,0,4)),color=(0,0,1))\n' \
  | bob eval --scene --out flat.3mf -
python3 tools/bob_slicer_project.py flat.3mf project.3mf --settings '{"slots":{"body":1,"trim":2}}'
```

- The formatter writes PrusaSlicer MMU model/settings metadata. Slots are consecutive, 1 through
  at most 5. Colours are display hints, not physical material selections. Modifier values specify
  a local infill percentage. The switch and purge estimates assume uniform layer height and do
  not predict the exact toolpath.
- The parts become one assembly; coordinates and their relative placement stay unchanged. A
  standard 3MF reader sees the geometry but may show modifiers as ordinary meshes. A slicer needs
  the corresponding vendor metadata to interpret them as modifiers.
- `--thumbnail path.png` optionally attaches an existing PNG. The project is published only once
  complete, without replacing an existing file. The output directory needs hard-link support.
- This is not a printer profile, hardware compatibility check, or ready-to-send toolpath. Pick
  compatible machine and filament profiles in the slicer and inspect the print preview before
  sending it to a printer. Bambu Studio AMS projects are outside this formatter’s scope.

```sh
python3 bench/test_slicer_project.py
PRUSA_SLICER=/path/to/prusa-slicer python3 bench/test_slicer_project.py
```

The optional PrusaSlicer check opens, re-exports, and slices a synthetic two-colour assembly.
It checks millimetre bounds, layer/nozzle configuration, colour and extruder assignments,
modifier infill, and the presence of both tools in generated G-code.
