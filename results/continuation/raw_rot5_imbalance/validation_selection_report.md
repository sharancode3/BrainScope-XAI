# Raw + ±5° balancing comparison

Fixed split: 4,480 train / 960 validation / 960 test, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`.
Only validation images were used to choose a balancing method. The test set was previously consulted in older experiments and was not evaluated for this choice.

| Strategy | Accuracy mean ± SD | Balanced accuracy mean ± SD | Macro-F1 mean ± SD | Moderate recall minimum |
| --- | ---: | ---: | ---: | ---: |
| imb_class_weighted | 96.91% ± 1.11% | 97.69% ± 1.02% | 97.66% ± 0.87% | 100.0% |
| imb_unweighted | 95.28% ± 1.52% | 95.59% ± 2.01% | 95.83% ± 1.39% | 90.0% |
| imb_balanced_sampler | 96.70% ± 0.98% | 97.59% ± 0.36% | 97.59% ± 0.59% | 100.0% |

Selected: **imb_class_weighted**, seed **17** checkpoint `checkpoints/resnet18_frozen_winner.pth`.
An alternative must improve macro-F1 for every seed, avoid accuracy/balanced-accuracy decreases, and avoid >2-point class recall/F1 losses or any Moderate recall loss.
Full per-seed accuracy, balanced accuracy, macro-F1, precision, recall, F1 for each class, and calibration metrics are in `validation_comparison.csv`.

## Softmax calibration assessment

Selected strategy validation ECE (10 equal-width bins): 0.0118 mean across three seeds; multiclass Brier score: 0.0472; negative log likelihood: 0.0891.
These are descriptive validation measurements. No calibration model or clinical threshold was fitted. A softmax score must not be presented as a reliable probability of correctness.
Archived probability columns have at most 1.41×10⁻⁷ row-sum drift from floating-point serialization; this does not materially change the reported calibration metrics.

## Limits

The Moderate validation class has only 10 images. Subject overlap across splits is unknown because subject IDs are unavailable. An independent subject-identified dataset is needed for a stronger claim about new people.
