# Same-device control repeat plan

**Frozen before diagnostic repeat: 27 November 2026.** Purpose: measure whether the fresh seed-17 control reproduces on the current Quadro T2000/runtime, separating same-process seed repeatability from historical cross-machine attribution. This is a duplicate control, not a new candidate configuration, does not alter the two predeclared candidates or their selection rule, and will not be used to claim a model improvement.

- Repeat exact `raw_rot5_control`: seed 17, ImageNet `ResNet18_Weights.DEFAULT`, raw grayscale input, train-only `RandomRotation(5)`, train-frequency class-weighted cross-entropy, Adam `1e-4`, batch 16, maximum 8 epochs, patience 5, best validation macro-F1 checkpoint.
- Same fixed train/validation partitions and input/metric path; do not construct/read the test partition.
- Run only on the current machine/runtime and write under `runs/raw_rot5_control_repeat/seed_17/` without overwriting the original control or any archive.
- Compare exact validation predictions/probabilities, best epoch, accuracy, macro-F1, balanced accuracy and per-class counts with `runs/raw_rot5_control/seed_17/`.
- A match supports repeatability of this current setup only. A difference measures same-device nondeterminism or an unrecorded runtime difference; neither outcome identifies why historical RTX 3050 runs differ.