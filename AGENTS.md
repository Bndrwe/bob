# Working in this fork
Read PROJECT.md, STATUS.md and DECISIONS.md first. Confirm the branch and working tree. Keep upstream and release binaries unchanged. Evaluator dispatch and argument checks live in src/lang.rt. Mesh concatenation lives in src/mesh.rt. Rebuild and run bench/dust_groups.py before accepting examples. Check graph inferences against source. Record failed controls, verification scope and next steps in STATUS.md. Never add generated datasets, local caches or credentials.

For scene graph changes also run bench/dust_scene.cjs as documented in PROJECT.md. Keep both eval splits separate.

For IK run bench/dust_arm.cjs as documented in PROJECT.md.

For spatial IK keep the solver independent from scene types and run bench/dust_spatial.cjs as documented in PROJECT.md.

Keep wrist math in src/wrist.rt. Run bench/dust_wrist.cjs and all prior generators after changing shared IK code.

Keep planning and collision geometry separate. Run bench/dust_plan.cjs with the earlier generators.
