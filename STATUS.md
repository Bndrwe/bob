# BOB-MP-06
Branch aya/motion-planning based on 92842d2. Fork maintainer owns integration. Unproved build passed all six generators. 732 training and 332 evaluation records. 34056 sampled configurations, 13 negative controls. Zero-length tool reference fixed using point distance. Next evaluate more varied obstacle layouts and time parametrization. No weights trained or formal proofs run. See PROJECT.md.

# BOB-IK-05
Branch aya/wrist-6dof based on 8702cf8. Fork maintainer owns integration. Unproved build passed five generators, 636 train and 296 evaluation examples. Wrist verification covered 1664 vertices, 158 path samples and seven invalid requests. Graphify now resolves the inferred solve_pose path. No weights trained. Next test wrist stops and paths where greedy selection encounters a later stop. See PROJECT.md.

# BOB-IK-04
Branch aya/spatial-ik based on dc39577. Owner is the fork maintainer. Unproved build passed four generators and 700 examples total. Spatial tests checked 3328 vertices, 513 trajectory samples and 10 invalid requests. Largest position error below 1.5e-11. No weights trained. Next test continuity when a locally feasible branch leads to a later joint stop. See PROJECT.md for reproduction.

# BOB-IK-03
Branch aya/arm-ik on e56df5f. Unproved Rattle build passed all three generators. Arm tests cover 120 training and 48 held-out poses, 6720 vertices, seven limit and singularity checks and nine rejected inputs. All six files total 420 examples. The 48-frame demo targets a circle. No model training or formal proof. Next test continuity across targets near angle wrap and multi-axis rigs. Fork maintainer owns integration.

# BOB-SG-02
Branch aya/scene-graph extends BOB-GP-01 d4f00e0. Fork maintainer owns integration. See PROJECT.md for build and reproduction steps.

Unproved Rattle build passed both generators. Three.js r180 agreed on 1,728 OBJ vertices across 96 training and 36 held-out scenes within 1.07e-14 scene units. All 132 reversed-order centroid controls differed and 10 invalid inputs were rejected. Original 72 train and 48 eval hashes remained unchanged. No weights trained.

Remaining work includes mixed primitives, per-child appearance, Sculta comparisons and formal verification. Next add a multi-part joint fixture with a non-box mesh and compare vertex positions before considering animation.
