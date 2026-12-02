# Phase 1 validation reliability appendix (descriptive)

This is a bounded re-analysis of **archived seed-17 validation probabilities**, not new inference. The same validation partition was used in model selection. It has no patient IDs, and this analysis does not measure calibration on independent patients. No Phase 1 test predictions/images were read.

- Unit: image; N = 960.
- Accuracy: 0.9750; macro-F1: 0.9823; balanced accuracy: 0.9830.
- Multiclass NLL: 0.071063; multiclass Brier: 0.036984.
- Top-label ECE: 0.012257 using 10 fixed equal-width bins `[0.0,0.1), ..., [0.9,1.0]`.
- Exact-zero true-class scores clipped for numerical log loss: 0.
- No patient-clustered interval: patient IDs are absent. No calibrator was fitted; no threshold or deferral curve was selected.

## Per-class image support and scores

| Dataset label | Support | Precision | Recall | F1 | One-vs-rest ECE (10 bins) |
|---|---:|---:|---:|---:|---:|
| Mild Demented | 134 | 0.9851 | 0.9851 | 0.9851 | 0.005045 |
| Moderate Demented | 10 | 1.0000 | 1.0000 | 1.0000 | 0.000642 |
| Non Demented | 480 | 0.9852 | 0.9708 | 0.9780 | 0.013327 |
| Very Mild Demented | 336 | 0.9563 | 0.9762 | 0.9661 | 0.014327 |

## Top-label reliability bins

| Confidence interval | Images | Mean score | Observed accuracy |
|---|---:|---:|---:|
| [0.0, 0.1) | 0 | not estimable | not estimable |
| [0.1, 0.2) | 0 | not estimable | not estimable |
| [0.2, 0.3) | 0 | not estimable | not estimable |
| [0.3, 0.4) | 0 | not estimable | not estimable |
| [0.4, 0.5) | 2 | 0.4863 | 1.0000 |
| [0.5, 0.6) | 15 | 0.5441 | 0.5333 |
| [0.6, 0.7) | 13 | 0.6581 | 0.4615 |
| [0.7, 0.8) | 25 | 0.7452 | 0.8400 |
| [0.8, 0.9) | 25 | 0.8524 | 0.9200 |
| [0.9, 1.0] | 880 | 0.9910 | 0.9955 |

ECE is a bin-dependent summary, not proof of reliable probabilities; consult the bins and proper scores as well. These image-level descriptive values inherit model-selection reuse and unknown patient clustering. They do not support referral safety, clinical reliability or generalization to new people.

Archived probability file SHA-256: `d00c96d826a34d08d0aa5b132929335912d0a182ef9b8aab5c8b2910bb42773f`. Split-file SHA-256: `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`.
