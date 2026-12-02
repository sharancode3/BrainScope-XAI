# Accuracy tuning final status | 27 November 2026

**Nine of nine predeclared runs completed** on the Phase 1 train/validation split. No test partition was loaded. The Phase 1 split CSV, original images, old checkpoints/reports and live website model were not changed.

## Results

Same-device rerun control (Quadro T2000): mean validation accuracy **95.87% ± 0.89pp**, macro-F1 **96.91% ± 0.44pp**, balanced accuracy **96.89% ± 0.46pp** (sample SD over seeds 17/42/2026).

| Configuration | Mean accuracy ± SD | Mean macro-F1 ± SD | Mean balanced accuracy ± SD | Mean paired accuracy change vs control |
|---|---:|---:|---:|---:|
| Matched rerun control | 95.87% ± 0.89pp | 96.91% ± 0.44pp | 96.89% ± 0.46pp | — |
| 12-epoch ceiling | 96.53% ± 0.61pp | 97.40% ± 0.47pp | 97.42% ± 0.38pp | +0.66pp |
| Adam weight decay 1e-4 | 96.88% ± 0.83pp | 97.50% ± 0.59pp | 97.38% ± 0.58pp | +1.01pp |

| Configuration | Seed | Accuracy | Macro-F1 | Balanced accuracy | Moderate correct / 10 |
|---|---:|---:|---:|---:|---:|
| Matched rerun control | 17 | 96.77% | 97.37% | 97.20% | 10/10 |
| Matched rerun control | 42 | 95.00% | 96.48% | 96.36% | 10/10 |
| Matched rerun control | 2026 | 95.83% | 96.88% | 97.11% | 10/10 |
| 12-epoch ceiling | 17 | 96.98% | 97.79% | 97.30% | 10/10 |
| 12-epoch ceiling | 42 | 96.77% | 97.54% | 97.85% | 10/10 |
| 12-epoch ceiling | 2026 | 95.83% | 96.88% | 97.11% | 10/10 |
| Adam weight decay 1e-4 | 17 | 97.71% | 98.17% | 97.91% | 10/10 |
| Adam weight decay 1e-4 | 42 | 96.04% | 97.04% | 96.77% | 10/10 |
| Adam weight decay 1e-4 | 2026 | 96.88% | 97.29% | 97.45% | 10/10 |

Both candidates raised mean accuracy versus the **fresh matched control**. The weight-decay arm raised accuracy on all three seeds (+0.94 / +1.04 / +1.04pp) and macro-F1 on all three (+0.81 / +0.56 / +0.41pp). However, seed 2026 Very Mild recall fell by **2.38pp**, exceeding the predeclared 2pp class guardrail. The 12-epoch arm’s seed 2026 macro-F1 tied control (not an improvement), and seed 42 Very Mild recall fell by **2.68pp**. Moderate stayed 10/10 in all selected checkpoints, but this class has only ten validation images.

**Recommendation: keep** `checkpoints/resnet18_frozen_winner.pth` (SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`). Neither new candidate passes the full, unchanged selection guardrails. No new checkpoint is nominated for website/backend integration.

## Historical control discrepancy

The historical control mean was 96.91%, versus 95.87% for the fresh matched control (-1.04pp). This difference is present in the saved image-level validation predictions; all rows, paths, labels, class order and recomputed metrics check out. The historical Stage 4 implementation and fresh runner match at the first optimizer update for all three seeds. A full Stage 4 seed-17 replay reproduced the fresh control's predictions and checkpoint byte-for-byte, and a same-device repeat did too.

**Cause remains unresolved.** Hardware/runtime differences are plausible, but cannot be attributed: historical library versions are missing, and historical per-run checkpoints for seeds 42 and 2026 are unavailable. The available seed-17 frozen checkpoint reproduces labels but not probabilities exactly. Confidence is high in the measured gap and replay results, low in any explanation for the gap. See the [causal audit report](causal_audit_report.md). No further tuning is justified by this comparison.

## Interpretation and limitations

These are image-level validation results from a partition used repeatedly for model selection; further tuning can overfit it. Candidate effects above are paired to the fresh same-device control; the historical cross-hardware difference is unresolved and is not attributed to either tested hyperparameter.

This does not establish patient-level accuracy, clinical validation, new-person performance or generalization. The previously consulted test set was not used. Moderate support is 10 images per seed. The full [plan](experiment_plan.md), [paired report](comparison_report.md), [seed summary](run_summary.csv), per-run manifests, validation predictions, curves, confusion matrices, logs and checkpoints are stored under this folder. The original frozen checkpoint and live model remain unchanged.
