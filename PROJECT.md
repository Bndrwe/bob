# Bob geometry fork
BOB-GP-01 adds separate shells and explicit rotation centers to the Rattle evaluator. Start with [status](STATUS.md) and [design choices](DECISIONS.md).

## Build and verify
Use upstream 38c5000 with the anthropics/rattle checkout at 3237c1496 linked at third_party/rattle. The compiler belongs under rattle/build/rattle inside that checkout. The local test used Bazel 9.3.1 and compiler SHA256 f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0.

    bazel build //:bob_with_symbols
    python3 bench/dust_groups.py bazel-bin/bob_with_symbols
    python3 tools/rattle_graph.py
    graphify path op part_op --directed

The generator writes synthetic chat examples in .dust-out. Train uses two boxes. Eval reserves three boxes and unseen angles. Keep eval out of tuning. These test geometry and syntax on a single template. Confirm the target Dust tokenizer and chat format before training. The upstream dist binary lacks these features.

## BOB-SG-02 scene graph
Use immutable node values for nested transforms. Assign the baked mesh to make it visible.

    arm = node(box(2,1,1), position=(2,0,0))
    copy = node(arm, rotation=(0,0,90))
    rig = bake(node(arm,copy,position=(3,0,0)))

All keywords take triples. Rotation uses degrees applied X then Y then Z (Three.js Euler ZYX). Position, pivot and rotation default to zero. Scale defaults to ones and must be positive. Each node must contain at least one mesh or node. Reuse a value under different parents without modifying the original. Bake concatenates geometry, discarding hierarchy and per-child materials. This is a static evaluator, with no live mutation, animation controls or hierarchical file export.

### Reference test
Use Node 26 and Three.js r180 as a test dependency only.

    npm install --prefix "$HOME/.cache/aya-work/bob-reference" --ignore-scripts --no-audit --no-fund three@0.180.0
    NODE_PATH="$HOME/.cache/aya-work/bob-reference/node_modules" node bench/dust_scene.cjs bazel-bin/bob_with_symbols

The scene-train and scene-eval JSONL files in .dust-out supplement the original splits. Held-out cases use different angles and a shared subtree under a second parent. These synthetic box prompts test a narrow skill. No model performance is implied.

## BOB-IK-03 planar arm
Run the reference tests with Three.js installed as above.

    NODE_PATH="$HOME/.cache/aya-work/bob-reference/node_modules" node bench/dust_arm.cjs bazel-bin/bob_with_symbols
    bazel-bin/bob_with_symbols eval --json examples/arm_ik.pipe
    bazel-bin/bob_with_symbols eval --render .dust-out/arm.gif --size 640x480 --spp 8 examples/arm_motion.pipe

ik2(x,y,l1,l2,shoulder=(-180,180),elbow=(-180,180),bend=0) returns [shoulder,relative elbow] in degrees about +Z. Links extend along local +X. The target is the wrist center in shoulder space. Lengths range from 0.0001 through 10000. Specify ordered inclusive limits within [-180,180]. Bend 1 selects positive elbow, -1 negative, 0 tries positive then negative. At equal-length origin the solver chooses the feasible shoulder closest to zero. Unreachable or disallowed goals raise errors. No continuity optimization, obstacle checks, dynamics or hardware control.

Synthetic arm-train and arm-eval supplement the other four JSONL files. Held-out cases reserve new lengths, angles and automatic branch selection. This is a narrow code benchmark. Three.js Bone forward transforms independently supply targets and reference vertices.

## BOB-IK-04 spatial wrist placement

    q = ik3((3,2,4),4,3,previous=(30,65,-80),elbow=(-150,0))
    qs = ik3_path([(3,2,4),(3,2,4.1)],4,3,previous=q,max_step=8)

The result is [yaw, elevation, relative elbow] in degrees. Use rotation=(0,-q[1],q[0]) on the root, then position=(l1,0,0) and rotation=(0,-q[2],0) on the child. Links point along local +X. Targets are in the shoulder frame. See examples/spatial.pipe for a deterministic 96-frame loop.

The optional yaw, pitch and elbow bounds are ordered pairs within [-180,180]. Omitted bounds allow continuous turns up to one million degrees either way. Lengths are in [0.0001,10000]. Supply previous to choose the starting branch. Without a seed the solver favors the pose closest to zero and starts enforcing max_step after the first solution. max_step is a positive per-axis degree cap between samples, not a speed. Densify a path when the cap prevents a solution. Path errors for infeasible poses identify the zero-based sample. Each path call starts fresh.

    NODE_PATH="$HOME/.cache/aya-work/bob-reference/node_modules" node bench/dust_spatial.cjs bazel-bin/bob_with_symbols
    bazel-bin/bob_with_symbols eval --render .dust-out/spatial.y4m --size 720x480 --spp 8 examples/spatial.pipe

Three.js r180 Bone reference tests compare independent forward transforms and exported vertices. The spatial-train and spatial-eval JSONL splits contain single poses plus short trajectories. Held-out data changes lengths, yaw ranges and sequence lengths. Keep all eval splits separate.

## BOB-IK-05 six-axis tool poses

    s = ik6(((4,1,2),(30,20,10)),4,3,tool=(1,0,0))
    qs = ik6_path([((4,1,2),(32,20,10))],4,3,previous=s,max_step=10,tool=(1,0,0))

A goal contains tool position and XYZ Euler degrees in the arm base frame (Rz Ry Rx). The optional tool triple points from wrist center to tool tip in local tool coordinates. Default is zero. The result is a pair of triples. Use the first for the arm as in ik3. Use the second as the local rotation of a node at the end of the lower link. See examples/wrist.pipe. Pass the whole pair as previous. max_step caps each of six axes between consecutive samples. Only the first three axes have optional hard stops. Wrist rotation is unrestricted.

    NODE_PATH="$HOME/.cache/aya-work/bob-reference/node_modules" node bench/dust_wrist.cjs bazel-bin/bob_with_symbols
    bazel-bin/bob_with_symbols eval --render .dust-out/wrist.y4m --size 720x480 --spp 8 examples/wrist.pipe

Training has 144 poses and 12 paths. Evaluation has 64 poses with off-axis offsets and 12 paths crossing wrist singularities. The reference compares exported vertices and all three rotated basis vectors using Three.js r180. Maximum basis vector distance is dimensionless. Keep evaluation files out of training.

## BOB-MP-06 constrained planning for animation
Use plan6 with the goal pairs from ik6_path. Supply previous as the initial pair of joint triples. See examples/avoid.pipe for a complete animation.

    p = plan6([((7,0,0),(15,0,0))],4,3,previous=((0,0,0),(0,0,0)),wrist_roll=(-30,30),obstacles=[((3,2,0),0.5)],radius=0.2)

The planner returns the start, each goal solution and possibly an extra detour knot per segment. Interpolate linearly in joint space. The six inclusive degree stops yaw, pitch, elbow, wrist_roll, wrist_pitch and wrist_yaw default to [-180,180]. max_step bounds each axis per segment. The search minimizes squared joint changes across retained candidates. A blocked edge tries a midpoint with a shoulder elevation offset of 0, ±15, ±35 or ±65 degrees. A failure means this limited search found no route.

Up to 256 goals and 64 static spheres are supported. Model each sphere as (center,radius) in the shoulder frame. The shared capsule radius defaults to 0.1 for both links and the wrist-to-tip segment. Include geometry thickness and desired clearance. Geometry in the renderer does not create obstacles automatically. Animated examples are simulations. There is no mesh or self collision, dynamics, velocity planning, moving obstacle support or hardware safety guarantee.

    NODE_PATH="$HOME/.cache/aya-work/bob-reference/node_modules" node bench/dust_plan.cjs bazel-bin/bob_with_symbols
    bazel-bin/bob_with_symbols eval --render .dust-out/avoid.y4m --size 720x480 --spp 8 examples/avoid.pipe

The plan-train and plan-eval sets use different sweep angles and sphere positions. Evaluation includes vertical obstacle offsets. Both use the same template. Additional tests cover a blocked sweep, tool-only intersection, gimbal lock, exact stops, tangency and a branch choice across two targets.
