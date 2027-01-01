Bob 2.0

- **Water:** `fluid()` makes a part water or honey that pours, splashes and settles. Try [pour](https://github.com/bndrwe/bob/blob/main/examples/pour.pipe).
- **Cloth:** `cloth()` drapes tablecloths, hangs curtains and lets flags fly in the wind.
- **Soft bodies:** `soft()` makes jelly, cushions and rubber balls that squash and spring back.
- **Joints:** `hinge()`, `slider()`, `push()` and `rope()` make doors, drawers, motors, springs, swings and chains.
- **Sculpting:** `sculpt()` shapes a solid like clay, stroke by stroke, and it stays closed for printing.
- **Trees and leaves:** `tree("oak", 6)` grows a whole tree, `leaves()` puts leaves on anything. Bob draws the leaves itself.
- **Faces:** `morph()` mixes named shapes, so a face can blink, talk and smile, also in a GLB.
- **CAD:** STEP files keep cones and the bores of gears round, with their real radius.
- **Camera:** `camera(roll=)` tilts the view.
- **Fewer tokens:** an AI sends 65 % fewer over 12 test jobs from the command line, 48 % fewer through MCP (estimated count, the conversation sent with each call included). One call now checks a script and shows the picture, and all errors come in one run, each with its fix.
- **Faster:** measured on the examples against 1.4, STEP files take 24 % less time on average, GLB files 13 %, quick pictures 7 %, ray traced ones 6 %.
- Many fixes in the tools, the live preview, textures, batch runs and the graphics card program.

Thanks to Adam Hamilton, SalmanDEmad, YichengQiao, jzeng151, SiveAlice, sep-zxy, ochyai, narutoFyy, jpb1311, jasonzFong, Simon Driescher, Shiwang, SIVASAI, Jackzigen and Muhammad Rauf.

The proved program for 64-bit Linux is `bob-linux-x86_64` (1,299,010 bytes). Install: see the [README](https://github.com/bndrwe/bob#readme).
