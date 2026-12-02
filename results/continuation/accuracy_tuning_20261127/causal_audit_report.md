# Historical versus fresh control audit

**Status: cause unresolved.** The historical raw + RandomRotation(5) control averaged 96.91% validation accuracy across seeds 17, 42 and 2026. The fresh matched control on the current Quadro T2000 averaged 95.87%, a difference of -1.04 percentage points. This is a real difference in the saved validation predictions, but the available evidence does not establish why it occurred.

## Checks completed

- Historical and fresh prediction files each contain the same 960 unique validation paths, with labels and class order aligned to the fixed split manifest. Recomputed metrics agree with the saved manifests. No path, label, row-alignment or reporting error explains the gap.
- Source and protocol review found the same essential training recipe and checkpoint-selection rule. A controlled first-batch/first-update comparison of the historical Stage 4 path and the tuning runner matched paths, labels, tensors, initial model state and logits, loss, gradients, and post-update state for seeds 17, 42 and 2026.
- A same-device seed-17 control repeat reproduced the validation predictions and selected checkpoint exactly. The full seed-17 replay through the repository's actual `run_augmentation_experiment` function also matched the fresh control's validation predictions byte-for-byte and its selected checkpoint SHA-256 (`7104431c6776507f6447a4574107dd7d1cb2c5928ce4e120dab65729a8215943`). The saved history files use different column names and timing fields; the epoch metrics were verified to match.
- The available frozen seed-17 checkpoint reproduces all 960 archived predicted classes, but not identical probabilities (mean absolute probability difference `4.04e-5`, maximum `0.00352`). The original seed-17 per-run checkpoint is absent, as are the historical seed-42 and seed-2026 checkpoints, so exact replay of those historical runs is not possible.
- The current run records Python 3.11.9, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, CUDA 12.4, cuDNN 90100 and a Quadro T2000. The historical manifests identify an RTX 3050 Laptop GPU but do not record the historical library/runtime versions. The current seed-17 repeat demonstrates reproducibility on the current setup, not across the historical and current platforms.

## Interpretation

A hardware or runtime/kernel effect is plausible, but unproven. Missing historical checkpoints for two seeds and incomplete historical environment metadata prevent attribution to GPU, libraries, nondeterminism, or another unrecorded difference. Confidence is high in the measured validation gap and the same-device replay checks; confidence in any causal explanation is low. No further tuning or hardware-cause claim is justified from these artifacts.

## Tuning decision

Both tested candidates improved mean validation accuracy relative to the fresh matched control: the 12-epoch ceiling by `+0.66pp`, and Adam weight decay `1e-4` by `+1.01pp`. Neither passed every predeclared promotion guardrail. The 12-epoch candidate tied control macro-F1 on seed 2026 and reduced seed-42 Very Mild recall by `2.68pp`; the weight-decay candidate reduced seed-2026 Very Mild recall by `2.38pp`, exceeding the 2pp limit. Keep `checkpoints/resnet18_frozen_winner.pth` as the website checkpoint; do not promote either candidate.

All results are image-level validation results from a split used for model selection. They do not establish patient-level performance, clinical validity or generalization. The test partition was not loaded for this audit or tuning batch. Moderate class support is only 10 validation images per seed.
