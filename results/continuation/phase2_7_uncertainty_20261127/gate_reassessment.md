# Phase 2.7 gate reassessment | 27 November 2026

**Decision: calibration and patient-level reliability assessment blocked.** Rechecked the latest [Phase 2.2 gates](../phase2_2_data_readiness_20261127/decision_gates.md), [Phase 2.3 status](../phase2_3_baseline_20261127/final_status.md), [Phase 2.6 status](../phase2_6_volume_20261127/final_status.md), and current checkout. No new authorizations, patient cohort, independent groups or clinical policy were supplied.

| Requirement | Evidence now | Status |
|---|---|---|
| Specific cohort permission and approved storage | Phase 2.2 [governance record](../phase2_2_data_readiness_20261127/provenance_and_governance.md) reports none; current filename/data inventory found no approval or controlled-storage record. | **Closed / unresolved** |
| Patient/exam linkage and patient-disjoint partitions | Phase 1 manifest remains image-only; Phase 2.2 made no assignments; Phase 2.3 baseline did not run. No new crosswalk supplied. | **Closed** |
| Approved reference labels, target population and timing | Phase 1 folder labels lack clinical source/assessor/timing; no new clinical mapping or reference table. | **Closed** |
| Frozen model, transform and patient prediction rule | The Phase 1 selected checkpoint is frozen and hash-matched; the patient-level index/exam aggregation protocol remains proposed, not applied. | **Partly ready** |
| Separate development calibration patients not used for model selection | No such patient partition exists. Phase 1 validation was used for model/recipe selection and cannot be relabeled as an independent calibration cohort. | **Closed** |
| Separate internal assessment group | None designated; the Phase 1 internal test was previously consulted and has no patient IDs. It is not a new independent assessment group. | **Closed** |
| Adequate unique-patient and per-class support | No patient counts or site-class counts can be computed. The Phase 1 validation Moderate class has 10 images, not known independent people. | **Unassessable / closed** |
| Approved harm and review-burden criteria | No clinical/statistical sign-off or workflow limits documented. | **Closed / unresolved** |
| External cohort and independent custodian | None designated or opened, per Phase 2.2/2.6. | **Closed / unresolved** |

No patient-level calibrator was fit or assessed. The only bounded empirical addition in this phase reuses the already archived 960 **validation images** and probabilities, with no new inference. That partition was used in model selection. No test prediction, test image or external cohort was read for this appendix. See [appendix](phase1_descriptive_appendix.md), [score provenance](score_provenance.md) and [execution decision](calibration_execution.md).
