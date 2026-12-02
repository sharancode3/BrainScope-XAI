# Baseline execution record

## Not run: patient-level data/authorization gate closed

No inference or performance metric was produced for Phase 2. The current repository contains the Phase 1 image folders and its image-level manifest, but Phase 2.2 and this reassessment establish no permitted development cohort with trustworthy patient/exam/series keys, approved reference mapping, index exams or patient-disjoint partitions. The external custodian is also absent. The [Phase 1 test split](../../../Dataset/splits/splits.csv) was not used for development, inference, debugging or cohort design.

The selected checkpoint itself was **hashed only**, not loaded or scored in this phase. Its SHA-256 matches [frozen_baseline_contract.json](frozen_baseline_contract.json). No patient counts, class support, exclusions, site effects, confusion matrix, macro-F1, balanced accuracy, accuracy or uncertainty interval are therefore available. Historical Phase 1 image metrics are not Phase 2 results. The eight passing synthetic validator tests are software checks, not observations on MRI or patients.

Execution may be reconsidered only after a responsible institutional lead documents authorization and approved storage; the custodian supplies a de-identified development cohort with verified linkage and site/acquisition fields; a clinical lead approves label/reference provenance and mapping; the cohort meets the [partition and class-support gates](../phase2_2_data_readiness_20261127/decision_gates.md); and a locked, versioned 2D input/index/aggregation protocol is approved. A missing or mismatched class mapping means stop, not relabel to fit the frozen network.
