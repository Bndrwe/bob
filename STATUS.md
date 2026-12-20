# BOB-GP-01
Branch aya/groups-pivots based on Bndrwe/bob 38c5000. Fork maintainer owns integration.

The unproved build passed 72 train and 48 held-out geometry cases, 120 shifted controls, seven invalid calls and one nested overlap test. The initial variadic call failed argument counting. Explicit positional consumption fixed it. CLI rounding of 10.81218 to 10.81 required scale-aware comparisons.

Sculta comparisons and formal proofs remain outstanding. Next check transformed vertices for asymmetric mixed shapes, then compare nested group behavior with Sculta. No model weights trained.
