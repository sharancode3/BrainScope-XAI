# Reliability analysis protocol | prespecified proposal

This plan does not authorize data access or establish patient-level reliability. A future study starts only after [all gates](gate_reassessment.md) pass and model, input, patient aggregation and analysis are frozen.

## Unit and data split

Primary unit is one eligible patient’s prespecified index examination. All slices/series/visits are grouped by custodian-verified patient key. Keep model-training, model-selection/tuning, calibration-fit and calibration-assessment patients disjoint. Reserve an independent external cohort with a custodian; do not use it to pick calibration method, bins, thresholds, models or preprocessing. A partition used in model selection is not an independent calibration assessment. Report image-level and patient-level analyses separately; repeated images must never count as independent patients.

## Metrics and fixed summaries

Before any outcome access, version class order, code and these definitions:

- Multiclass negative log-likelihood: mean negative log of the reference-class probability; clip only exact/underflow zeros at documented machine epsilon for numerical stability and report the zero count.
- Multiclass Brier: mean per-patient sum across classes of squared probability minus one-hot reference.
- Top-label reliability: 10 equal-width bins fixed on `[0,1]`, including the right endpoint in the final bin. For each bin report patient count, mean top score and observed accuracy; empty bins are “not estimable.” Top-label ECE is the patient-count-weighted absolute gap over these fixed bins.
- Classwise reliability: same fixed bins per class probability versus one-vs-rest outcome; report class patient support, counts, mean score and observed fraction. Absent classes are not estimable.
- In the same report include accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1 with numerators and denominators, and confusion matrix. Calibration scores do not replace classification or class-harm metrics.

Review reliability diagrams and NLL/Brier alongside ECE; a lower ECE alone does not demonstrate reliable probabilities. Calibration may change scores without changing predicted class or accuracy. Specify handling of tied scores, invalid/non-finite/negative/out-of-range scores and rows not summing to one; reject invalid rows instead of silently renormalizing. Report missing labels/exclusions and every class support. If class or site support is insufficient, mark not estimable; do not report a perfect metric for an absent class.

## Uncertainty and stratification

For a future adequately supported patient cohort, give patient-cluster bootstrap intervals (resample patients, preserving paired model predictions); where supported, stratify/resample by site and show site-specific estimates. Do not bootstrap images as if they were people. Number of sites, smallest-class patient support and precision target need statistical/clinical approval before the protocol locks. Report scanner vendor/model, field strength, sequence/protocol and missingness strata where disclosure rules and support allow; small cells remain suppressed. With current image-only validation rows and no patient IDs, no patient-level uncertainty interval is defensible.

## Method selection and fit

Do not fit in Phase 2.7. If gates later pass, prespecify **one** primary simple method (candidate: scalar temperature scaling on genuine logits) and a fixed optimizer/bounds. Fit temperature on a dedicated calibration-fit patient group after the classifier and aggregation are frozen. Evaluate once on separate calibration-assessment patients; do not refit or choose method/bins on assessment outcomes. If only probabilities remain, they are not original logits; temperature scaling must be applied at inference from the frozen model’s logits, not retrofitted to a rounded archive. Compare against the uncalibrated patient baseline on exactly the same assessment patients using NLL, Brier, fixed-bin reliability, accuracy and per-class harms with paired patient intervals. No validation-selected Phase 1 numbers are independent calibration evidence.
