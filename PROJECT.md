# Bob geometry fork
BOB-GP-01 adds separate shells and explicit rotation centers to the Rattle evaluator. Start with [status](STATUS.md) and [design choices](DECISIONS.md).

## Build and verify
Use upstream 38c5000 with the anthropics/rattle checkout at 3237c1496 linked at third_party/rattle. The compiler belongs under rattle/build/rattle inside that checkout. The local test used Bazel 9.3.1 and compiler SHA256 f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0.

    bazel build //:bob_with_symbols
    python3 bench/dust_groups.py bazel-bin/bob_with_symbols
    python3 tools/rattle_graph.py
    graphify path op part_op --directed

The generator writes synthetic chat examples in .dust-out. Train uses two boxes. Eval reserves three boxes and unseen angles. Keep eval out of tuning. These test geometry and syntax on a single template. Confirm the target Dust tokenizer and chat format before training. The upstream dist binary lacks these features.
