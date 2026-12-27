Bob 1.3.2

- **Smaller:** the Linux program is 1,265,689 bytes, with every feature still in it.
- **Motion blur:** films with `shutter=` take 51 to 79 % less time at 96 samples in three test films, with less noise.
- **Faster pictures:** four test scenes take about 9 % less time on average, three of them with clearly less noise.
- **Render fast is faster:** `--fast` takes about 20 % less time on average over 11 test scenes.
- **Fur in files:** `fur(export=true)` puts strands into GLB, STL, OBJ and the other mesh files, as closed tubes. In a GLB they move with the skeleton.
- **Loading:** OBJ files of quads with UVs load in about a quarter of the time, big PNG textures in a fifth less. `load()` now keeps the UVs of a GLB.
- **Pictures for agents:** through MCP, a 1024x1024 render reaches the agent about 4 times as fast.
- **Fur on hidden parts:** strands on a part with `alpha=0` are drawn.
- **Bevels:** `bevel` on parts with very short edges gives the same solid wherever the part stands and however it is turned.
- **Models far from the origin:** volumes, lofts and flat sketches stay right there.
- **Empty cuts:** `shell` of an empty intersection stays empty.
- **Reading files:** 3MF files made of several models, and GLB files with packed positions, load as they should.
- **Batches:** two names of one file can no longer overwrite each other, also on drives that ignore upper and lower case. MCP refuses such script names before anything is written.
- **MCP:** a part called `a_tip` before `a_0` no longer breaks the report.
- **Live preview:** it says so when no port is free, and the same script started from another folder is a preview of its own.
- **GLB tools:** faster, right tile sizes for scenes in millimetres, and a file that was cut short is refused. Wide textures keep their proportions. `glb_shapes.py` makes shapes of parts that move by a pivot, a group or `inst()`.
- **Color converter:** quoted text, piped alpha values and named arguments are handled correctly.
- **OptiX tool:** scenes with pivots load, and rounded edges stay round where two parts touch.

Thanks to sangcodex, YichengQiao, Adam Hamilton and jzeng151 for fixes and reports.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,265,689 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
