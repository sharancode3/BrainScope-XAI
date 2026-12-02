# Phase 2.7 final status | 27 November 2026

**Score provenance and reliability-analysis software are prepared; patient-level calibration/deferral readiness remains blocked.** The only empirical appendix is a descriptive re-analysis of archived Phase 1 seed-17 validation probabilities from a partition already used in model selection. It is image-level, not an independent patient assessment.

## Completed

- [Gate reassessment](gate_reassessment.md): patient-level permissions, linkage, labels, calibration/assessment groups, support, harm criteria and external custodian remain absent.
- [Score provenance](score_provenance.md): logits-to-softmax source, serialization/display rounding, model separation, absence of calibrator/dropout/threshold, and explicit PDF score wording.
- [Reliability protocol](analysis_protocol.md): fixed 10-bin definitions, NLL/Brier, per-class support, patient clustering, missingness and future calibration split rules.
- [Software checks](software_checks.md): ten passing synthetic reliability/selective-risk tests; group aggregation prevents images from inflating patient count.
- [Descriptive validation appendix](phase1_descriptive_appendix.md) and [JSON metrics](phase1_validation_reliability.json): archived probabilities only, with source hashes and selection-set caveat.
- [Calibration execution](calibration_execution.md): not fitted; patient-level assessment not run.
- [Deferral readiness](deferral_readiness.md): no threshold selected or deployed; the historic 80% suggestion was not reused.
- Added [reliability helpers](../../../src/evaluation/reliability.py), [synthetic tests](../../../src/evaluation/test_reliability.py), and the [archived-validation runner](../../../src/evaluation/run_phase27_validation_appendix.py). The runner is limited to the selected seed-17 validation probability CSV and refuses non-validation paths.

Updated [src/inference/report_generator.py](../../../src/inference/report_generator.py) wording so the PDF section, score column and per-prediction caption explicitly say “Uncalibrated softmax.” The website already labels live selected/reference values accordingly. No model/API score behavior, score values or website controls changed. A synthetic-only PDF wording smoke artifact is in `pdf_wording_smoke/`.

## Verification

`python -m unittest src.evaluation.test_reliability -v`: 10 synthetic checks passed. The bounded archived-validation runner reproduced the seed-17 row in `validation_comparison.csv`: accuracy 97.50%, macro-F1 98.23%, balanced accuracy 98.30%, ECE10 0.012257, Brier 0.036984, NLL 0.071063. Ten Moderate validation images limit interpretation. These are selection-partition metrics, not independent calibration evidence. No test predictions/images, patient IDs or external cohort were read. No calibrator was fitted. No threshold was chosen or deployed.

Final checks: selected checkpoint and fixed split digests/counts verified; no dataset, checkpoint, archived prediction, historical report or original PDF changed; `node --check frontend/app.js`, Python compilation, synthetic unit tests, document links and `git diff --check` pass. Existing user edits are preserved.

## Next responsible action

Institutional PI/data steward must document cohort-specific authority, ethics/consent determination and approved storage; custodian must provide stable pseudonymous patient/exam linkage and disjoint development groups; clinical lead must approve reference definitions/timing and assessment mapping; statistician/clinical lead must approve class support, harm limits and review-capacity criteria; an independent custodian must reserve the external cohort. Only then freeze a patient-level classifier/prediction rule, fit one prespecified calibrator on separate calibration patients and assess once on independent patients. Keep the external cohort sealed. No model or workflow phase is authorized by this report.
