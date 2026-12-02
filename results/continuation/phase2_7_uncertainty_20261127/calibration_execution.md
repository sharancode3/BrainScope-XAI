# Calibration execution record

## Calibration not fitted; patient-level assessment not run

The Phase 2.2/2.3 patient-data and governance gates remain closed. No authorized patient cohort, independently reserved calibration-fit patients, separate assessment patients, approved reference mapping, patient aggregation, adequate rare-class support or approved harm criteria exist. No calibrator was fitted; no patient-level reliability assessment or external evaluation was run; no threshold was selected or deployed.

As a bounded descriptive appendix only, the runner re-read **archived seed-17 validation probabilities** from `results/experiments/raw_rot5_seed17/val_predictions.csv`. It verified 960 unique paths mapped to the validation split and that the saved predicted index matches the archived probability argmax. It did not load model weights, compute new logits, open image bytes, access test predictions/images or fit any transform. Validation was used in model selection, so this is not independent calibration evidence.

Observed archived validation image-level summary: accuracy 97.50%, macro-F1 98.23%, balanced accuracy 98.30%, multiclass NLL 0.071063, multiclass Brier 0.036984, top-label 10-bin ECE 0.012257. Image supports: Mild 134, Moderate 10, Non 480, Very Mild 336. This reproduces the selected-seed row in the prior validation comparison. No patient-level confidence interval is reported; patient IDs are absent. See [appendix and reliability bins](phase1_descriptive_appendix.md), [machine-readable output](phase1_validation_reliability.json) and the [pinned source manifest](../../experiments/raw_rot5_seed17/run_manifest.json).

These are exploratory, model-selection-partition descriptions, not calibrated probabilities, independent reliability validation or estimates for new patients. No new test-set inference was run.
