# Controlled validation comparison

Exploratory image-level model development on the fixed Phase 1 validation partition. Validation has been used repeatedly for selection; these results can overfit that partition. No test partition was loaded.

## Across-seed metrics (mean ± sample SD; percentages)

| Configuration | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Matched rerun control | 95.87 ± 0.89% | 96.89 ± 0.46% | 96.91 ± 0.44% |
| 12-epoch ceiling | 96.53 ± 0.61% | 97.42 ± 0.38% | 97.40 ± 0.47% |
| Adam weight decay 1e-4 | 96.88 ± 0.83% | 97.38 ± 0.58% | 97.50 ± 0.59% |

## Paired candidate deltas vs same-device control (percentage points)

| Candidate | Seed 17 | Seed 42 | Seed 2026 | Mean delta | Guardrail result |
|---|---:|---:|---:|---:|---|
| 12-epoch ceiling accuracy | +0.21 | +1.77 | +0.00 | +0.66 | fails: macro_f1_improves_every_seed, no_class_recall_or_f1_loss_over_2pp, eligible_under_predeclared_rule |
| Weight decay 1e-4 accuracy | +0.94 | +1.04 | +1.04 | +1.01 | fails: no_class_recall_or_f1_loss_over_2pp, eligible_under_predeclared_rule |

Paired deltas for the other selection metrics, also in percentage points:

| Candidate / metric | Seed 17 | Seed 42 | Seed 2026 | Mean delta ± sample SD |
|---|---:|---:|---:|---:|
| 12-epoch balanced accuracy | +0.10 | +1.49 | +0.00 | +0.53 ± 0.83 |
| 12-epoch macro-F1 | +0.42 | +1.06 | +0.00 | +0.49 ± 0.53 |
| Weight-decay balanced accuracy | +0.71 | +0.41 | +0.34 | +0.49 ± 0.20 |
| Weight-decay macro-F1 | +0.81 | +0.56 | +0.41 | +0.59 ± 0.20 |

## Per-seed metrics and Moderate support

| Configuration | Seed | Best epoch | Accuracy | Macro-F1 | Balanced accuracy | Moderate correct / 10 | Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| raw_rot5_control | 17 | 8 | 96.77% | 97.37% | 97.20% | 10/10 | `7104431c6776507f6447a4574107dd7d1cb2c5928ce4e120dab65729a8215943` |
| raw_rot5_control | 42 | 8 | 95.00% | 96.48% | 96.36% | 10/10 | `ff3f24511205d2e03d207b90bf066f703673b331a52115a0d0091d6d8bae44c1` |
| raw_rot5_control | 2026 | 4 | 95.83% | 96.88% | 97.11% | 10/10 | `e5e137b3e45e10bb2eca95472eeb47afdc2bf4231f5bc547664b475072f9463c` |
| raw_rot5_epochs12 | 17 | 10 | 96.98% | 97.79% | 97.30% | 10/10 | `ed4dca6f7fdd512b15a8042454ba0a9ce85ec22663f2f57c8c34f2d472257c05` |
| raw_rot5_epochs12 | 42 | 11 | 96.77% | 97.54% | 97.85% | 10/10 | `0ff5ed833347156231674079761c05d696ea67dd8e762c55c4ad1202ce3e8796` |
| raw_rot5_epochs12 | 2026 | 4 | 95.83% | 96.88% | 97.11% | 10/10 | `e5e137b3e45e10bb2eca95472eeb47afdc2bf4231f5bc547664b475072f9463c` |
| raw_rot5_wd1e-4 | 17 | 8 | 97.71% | 98.17% | 97.91% | 10/10 | `a60b5ad0387666357d23bbf068029f651b252d2a02414c315a62c33a9ffe3b71` |
| raw_rot5_wd1e-4 | 42 | 5 | 96.04% | 97.04% | 96.77% | 10/10 | `b4de01a005fd54340dc186cb6f6d5cfb7fa0a6871646ec82ef90eb5ab4af525c` |
| raw_rot5_wd1e-4 | 2026 | 8 | 96.88% | 97.29% | 97.45% | 10/10 | `03b41513305d947bf761873c79cec69cb6bcd9aebd3eefe78af5d1be3eb19faa` |

## Guardrail interpretation

12-epoch arm Very Mild recall/F1 violations: `[{"seed": 42, "class": "Very Mild Demented", "recall_delta_pp": -2.67857142857143, "f1_delta_pp": 2.2209007704638295}]`.
Weight-decay arm Very Mild recall/F1 violations: `[{"seed": 2026, "class": "Very Mild Demented", "recall_delta_pp": -2.3809523809523725, "f1_delta_pp": 1.1622146694063584}]`.
Both candidates improved mean validation accuracy versus the same-device control, but neither satisfies every predeclared cross-seed/class guardrail. Moderate support is only ten validation images per seed; 10/10 is not stable clinical evidence.

## Recommendation

Retain the existing frozen Phase 1 selected checkpoint. Do not nominate either tuning checkpoint as a replacement under the predeclared rule. The weight-decay arm has the strongest repeatable accuracy gain, but its seed-2026 Very Mild recall drops by more than two percentage points; the 12-epoch arm ties control macro-F1 at seed 2026 and exceeds the Very Mild recall-loss guardrail at seed 42.

The matched rerun control mean may differ from the historical RTX 3050 runs because this batch ran on the Quadro T2000. All candidate comparisons above use the fresh same-device control. These are image-level validation results, not patient-level, clinical, external or test-set results. The fixed validation set was used for selection and further tuning may overfit it.
