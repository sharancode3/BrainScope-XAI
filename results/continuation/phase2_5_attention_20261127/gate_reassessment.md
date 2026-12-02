# Phase 2.5 execution-gate reassessment | 27 November 2026

## Decision

**Empirical comparison blocked. No model was trained, loaded for Phase 2 scoring, tuned or evaluated.** The current repository still has no documented authorized patient-level development cohort. The only MRI dataset in `BrainX/Dataset` remains the Phase 1 6,400 JPEG files and its unchanged four-column image split. The new Phase 2.4 PNGs, PDFs and JSONs are validation-derived application screenshots/runs, not patient-level data or approvals.

| Required gate | Current evidence reviewed | Status |
|---|---|---|
| 1. Permission for this cohort and proposed research use | Phase 2.2 [provenance and governance record](../phase2_2_data_readiness_20261127/provenance_and_governance.md) reports no release-specific authorization, DUA receipt or institutional determination. Current checkout filename inventory found no new authorization, consent/waiver, IRB/ethics determination or approved release record. Public provider documentation is not a project grant. | **Closed / unresolved** |
| 2. Approved storage and de-identification | Phase 2.2 describes safeguards as proposed, not deployed. No approved controlled storage location or de-identification approval/runbook supplied. | **Closed** |
| 3. Stable patient, exam, series and cross-source linkage | [Phase 1 manifest](../../../Dataset/splits/splits.csv) contains only `image_path,class_name,label,split`. The [Phase 2.2 inventory](../phase2_2_data_readiness_20261127/data_inventory.md) found no trusted mapping. No new mapping or approved cross-source custodian link found. Do not infer identity from Phase 1 names or hashes. | **Closed** |
| 4. Approved reference categories and timing | Phase 1 labels are folder labels without reference source, assessor, diagnostic criteria or MRI-relative timing. No Phase 2 crosswalk approval or source assessment table has appeared. | **Closed** |
| 5. Index-exam rule and usable acquisition metadata | Phase 2.3’s [patient prediction protocol](../phase2_3_baseline_20261127/patient_prediction_protocol.md) is proposed only. No eligible exam/series/site/scanner/protocol data exist to apply its rules. | **Closed** |
| 6. Patient-disjoint train and tuning groups | Phase 2.2 [partition plan](../phase2_2_data_readiness_20261127/partition_plan.md) assigned no records. No verified patient keys or linkage groups supplied. The manifest validator has only synthetic test fixtures; it was not run on the Phase 1 manifest or any real cohort. | **Closed** |
| 7. Adequate unique-patient support by class and site | Unique Phase 2 patient/class/site counts cannot be calculated. Phase 1 has 6,400 images, not known numbers of patients; its 64 Moderate folder images cannot establish patient support. | **Closed / unassessable** |
| 8. Reserved independent external cohort and custodian | Phase 2.2 identifies no external cohort, custodian, access firewall or non-overlap evidence. No external cohort was opened. Phase 1’s previously consulted internal test set is not eligible. | **Closed / unresolved** |

## Current local checks

- Rechecked `Dataset/splits/splits.csv`: 4,480 train / 960 validation / 960 previously consulted internal test **images**; SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`.
- Rechecked frozen checkpoint `checkpoints/resnet18_frozen_winner.pth`: SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`.
- Current extension scan still found no DICOM, NIfTI, NRRD, MGH/MGZ or compressed data archive. Phase 2.4’s extra image files are app/test outputs within its isolated result folder.
- No validator was run against Phase 1, any locked cohort or a purported patient dataset. No external data or test pixels/labels were inspected.

The protocol below is a **proposed design for review**, not an authorized or frozen trial protocol. Close no gate based on this design alone.
