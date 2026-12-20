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
