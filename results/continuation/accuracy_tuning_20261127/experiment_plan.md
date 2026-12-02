# Exploratory image-level accuracy tuning plan

**Plan frozen before training: 27 November 2026.** This is image-level experimentation on the fixed Phase 1 train/validation partitions only. It is not patient-level or clinical evidence. No test images, labels, or predictions will be loaded.

## Integrity and reference

Split: 4,480 train / 960 validation / 960 previously consulted test; CSV SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Selected frozen checkpoint SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` remains untouched. Reference is the historical raw grayscale + train-only ±5° class-weighted ResNet-18, seed 17/42/2026, Adam 1e-4, batch 16, maximum 8 epochs, validation-only best-macro-F1 checkpoint, patience 5. Historical three-seed mean validation accuracy is 96.91% (SD 1.11 percentage points), macro-F1 97.66% (SD 0.87 points). The existing cross-seed rule is retained: every seed must improve macro-F1, no accuracy or balanced-accuracy decrease, no >2-point per-class recall/F1 loss, and **no Moderate recall loss**.

## Existing validation observations (not a new evaluation)

The saved training histories reach their best validation checkpoints at epochs 7, 8 and 5 for seeds 17, 42 and 2026. The final epoch validation macro-F1 was 97.57%, 98.10% and 91.42%, respectively; seed 2026’s validation loss rose from 0.1158 at its best epoch to 0.2482 by epoch 8 while train loss continued downward. Saved predictions show 24, 23 and 42 errors, mainly between Non Demented and Very Mild Demented. Moderate support is 10 validation images per seed; archived correct counts are 10/10 for each. These are image-level validation observations from a repeatedly used selection partition.

## Arms, hypotheses and fixed settings

| Arm | Seeds | One-factor difference / hypothesis | Budget |
|---|---|---|---|
| Rerun control `raw_rot5_control` | 17, 42, 2026 | Exact established recipe; establishes same-GPU matched baseline. | 8 epochs max, patience 5. |
| Candidate A `raw_rot5_epochs12` | 17, 42, 2026 | Raise only maximum epoch ceiling 8→12. Hypothesis: the epoch-5/7/8 peaks and late validation fluctuations may permit a later recovery; early stopping still limits wasted epochs. | 12 epochs max, patience 5. |
| Candidate B `raw_rot5_wd1e-4` | 17, 42, 2026 | Add only Adam weight decay `1e-4` (decoupled AdamW is **not** substituted). Hypothesis: seed-2026 late train/validation divergence may be reduced. | 8 epochs max, patience 5. |

All arms use identical ImageNet-pretrained torchvision ResNet-18, four-class head, raw grayscale decoded with OpenCV, replicated to RGB, PIL/torchvision resize 224×224, ToTensor and ImageNet normalization; RandomRotation(5) on training images only; inverse-frequency class-weighted cross-entropy derived from the training partition only; Adam base LR `1e-4` except Candidate B is unchanged; batch size 16; shuffle/generator seeded per run; deterministic cuDNN request and benchmark disabled. Validation is resize/normalize only. Checkpoint is the best validation macro-F1 epoch (strict improvement); stop after five validation non-improvements. No class mapping, architecture, split, transform or selection-rule change.

**Comparison rule:** compare each candidate to the same-device control by matching seeds. A candidate is guardrail-eligible only if macro-F1 improves for all three seeds, no seed’s accuracy or balanced accuracy falls, no non-Moderate class recall/F1 declines by >0.02 absolute, and Moderate recall never declines. Report accuracy gains even if a candidate fails this rule. If neither candidate passes, retain the current frozen winner. Do not select by the single best seed.

## Outputs and limits

Run order is control 17/42/2026, Candidate A 17/42/2026, Candidate B 17/42/2026. All artifacts go only to this new folder. Every run saves its history, best epoch/checkpoint/hash, validation predictions, confusion matrix, per-class metrics, exact configuration, seed, library/device versions and split/checkpoint identities. The runner must stream only train/validation manifest rows; it must never construct a test dataset or import Stage 7 evaluation code. If runtime or hardware blocks a run, record the exact failed run and preserve completed runs.

The validation set has been used repeatedly for recipe and model selection; further tuning can overfit it. The nine runs are training seeds/configurations on one image-level split, not independent patients. No new-patient, calibration, clinical or external performance claim is permitted. The prior 960-image test split is explicitly excluded from this tuning round.
