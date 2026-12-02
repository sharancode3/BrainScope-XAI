# Comparison fairness and isolation rules

This specification inherits the unresolved Phase 2.2 [partition gates](../phase2_2_data_readiness_20261127/partition_plan.md), Phase 2.3 [patient protocol](../phase2_3_baseline_20261127/patient_prediction_protocol.md) and [frozen-weight distinction](../phase2_3_baseline_20261127/frozen_baseline_contract.md). It does not override them or authorize data access.

## Same information and cases

1. Make one approved cohort eligibility list and one deterministic index exam per patient, independent of labels/model output. B and C receive the same input pixels, slice list, sequence, conversion, transform parameters, training labels and exclusion decisions. Arm A, if validly comparable, receives the same Phase 2 input only through its frozen four-class contract. If a different conversion is required, review it first; do not tune A or feed one arm extra views/clinical metadata.
2. Keep patient/linkage groups, every visit, exam, series, reconstruction, slice and derived image wholly within train or tune. Verify disjoint patient keys before release. If cross-source/site linkage is unresolved, do not pool or claim independent patients. External locked cases remain inaccessible to model developers and development pipelines.
3. Use a single locked prediction aggregator: all slices from the prespecified eligible primary series; arithmetic mean of per-slice softmax at exam; one index-exam prediction per patient. No max-slice, best-slice or label-informed sampling. Train with per-exam-averaged slice loss so varying slice counts do not multiply a patient’s training weight.

## Equal training and selection opportunities

- B and C share Torchvision `ResNet18_Weights.DEFAULT` backbone initialization per seed, output-head initialization policy, class weights derived from train patients only, Adam, batch 16, same train-only rotation, LR candidates `5e-5` and `1e-4`, 20-epoch ceiling, patience four, training patient order/seed, metric code and tuning protocol.
- Each arm receives the same six runs (three seeds × two LR choices), identical maximum epochs and comparable compute/time cap. Record any failure, early stop and hardware deviation. If a shared batch size must change, amend before execution and apply it to both; no extra tuning run for C.
- Arm A is one immutable checkpoint with no trainable parameters or training seed. Report it separately as transfer, not as the B baseline, not as a replicate and not as a trained arm.
- Select learning rate/checkpoint only on the patient-disjoint tune set, using macro-F1 and the preapproved class-recall guardrail. Report all candidates and seeds. Use paired patient predictions; do not count seeds, slices, visits or exams as extra independent patients.

## Endpoints, uncertainty and harms

Primary: patient-level tuning macro-F1 and paired C−B difference; show each seed and the across-seed summary. Secondary: patient-level balanced accuracy, accuracy, confusion matrix, and per-class precision/recall/F1 with denominators. Predefine paired patient bootstrap within site where feasible. Report site/scanner/protocol strata and missingness without exposing small cells. If a label class or site has inadequate support, label it **not estimable**; if sites and classes are confounded, state that the contrast cannot be identified.

Clinical lead and biostatistician must approve minimum per-class patient support and per-class recall non-inferiority margins before any training/tune access. These numerical values are unresolved; do not invent them here. A missing/failed guardrail or non-estimable class blocks an attention-win claim and retains the simpler B. Macro-F1 does not replace class-harm review.

## Evaluation firewall

Only train groups may determine learned weights. Tune groups may determine LR/checkpoint and development comparison only; they cannot fit probability calibration. Calibration would require a separate reserved partition and later authorization. Do not open the external locked cohort until all model weights, transform and aggregation versions, mapping, exclusions, primary analysis and interval method are frozen. The custodian evaluates under a separate future gate; no debugging, threshold selection, preprocessing/model comparison or repeated access. Phase 1’s consulted internal test set never regains final-test status.
