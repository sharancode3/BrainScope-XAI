# Stage 07 Report: Probability Calibration & External Evaluation Gate

- **Audit Date:** 2026-12-07
- **Gate Verdict:** **`NOT READY / BLOCKED`** — No calibrator fitted, no threshold selected, and no external evaluation executed. All model scores remain strictly labeled **`uncalibrated softmax`**.
- **Frozen Analysis Manifest:** [frozen_analysis_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage07_reliability_external_gate_2026-12-07/frozen_analysis_manifest.json)

---

## 1. Prerequisite Gate Check (Why Calibration & External Evaluation Cannot Run)

| Required Stage 07 Prerequisite | Current Repository & Governance Evidence | Status |
|---|---|---|
| **Patient-linked authorized cohort** | `Stage 05` Gates 1–3 failed (`splits.csv` contains 6,400 JPEGs without patient/exam IDs or DUA/IRB approval). | **MISSING / BLOCKED** |
| **Explicitly reserved calibration patient group** | `phase2_7/calibration_execution.md` & `gate_reassessment.md` confirm `0` reserved calibration patients exist (`calibrator_fitted=false`). | **MISSING / BLOCKED** |
| **Separate locked external evaluation cohort** | No external custodian or unseen cohort exists; the 960 Kaggle `test` split was previously consulted in historical runs (`claim_ledger.md #03`) and cannot act as an untouched external test. | **MISSING / BLOCKED** |
| **Authorized deferral/triage clinical protocol** | `phase2_7/deferral_readiness.md` confirms intended use, rare-class support floors, clinical harm margins, and review capacity are unresolved (`threshold_selected=false`). Historical Phase 1 `80%` threshold suggestion is retired. | **MISSING / BLOCKED** |

---

## 2. Score Status & Bounded Descriptive Validation Record (`EXPLORATORY ONLY`)

- **Current Score Status:** Output scores from `checkpoints/resnet18_frozen_winner.pth` (`6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`) are **`uncalibrated softmax`** probabilities (`score_type: "uncalibrated_softmax"` verified in Stage 04 backend & PDF outputs).
- **Methodological Principle Preserved:** Even when future reserved calibration patients permit fitting a prespecified calibrator (e.g., temperature scaling), calibration improves **probability alignment (NLL/Brier/ECE)** and does **not** guarantee higher classification accuracy (or fix class imbalance / subject-level generalization gaps).
- **Archived Selection-Set Descriptive Summary (`phase1_validation_reliability.json`):** The only probability-reliability calculation completed in Phase 2 (`origin/phase2:results/continuation/phase2_7_uncertainty_20261127/phase1_validation_reliability.json`) re-analyzed the **previously used 960-image Seed-17 validation set** with zero new inference (`calibrator_fitted: false`, `threshold_selected: false`, `patient_level_reliability_evaluated: false`, `external_cohort_accessed: false`):
  - **Image-Level Selection-Set Accuracy:** `97.50%` | **Macro-F1:** `98.23%` | **Balanced Accuracy:** `98.30%`
  - **Descriptive Uncalibrated Probability Metrics:** Multiclass **NLL = `0.071063`**, Multiclass **Brier = `0.036984`**, 10-bin Top-Label **ECE = `0.012257`** (`Moderate` support = **10 images**).
  - **Interpretation Firewall:** These metrics are **exploratory, image-level, selection-partition descriptions only**. They do **not** establish calibrated probabilities, diagnostic accuracy, guaranteed sensitivity, clinical benefit, or deployment readiness.

---

## 3. Prespecified Single-Pass Evaluation Plan (For Future Use Only After Gate Clearance)

No evaluation or calibration fitting is permitted until a new cohort clears Stage 05 Gates 1–7. Once unlocked:
1. **Freeze Before Access:** Lock model weights (`checkpoint_sha256`), `raw_image_to_tensor` preprocessing, 4-class label order, prespecified patient/index-exam aggregation rule, single candidate calibrator (`temperature_scaling` or approved alternative), and exclusion criteria in a signed manifest (`frozen_analysis_manifest.json`).
2. **Fit Once on Reserved Calibration Patients:** Fit the single candidate calibrator strictly on the separate development `calibration` group (never on `external_locked` or repeated slices). Compare pre- vs. post-calibration **NLL, Multiclass Brier, fixed 10-bin ECE, and class/site-wise reliability diagrams**.
3. **One-Time Locked External Assessment:** Execute **exactly one** pass on the custodian-held `external_locked` cohort with zero refitting, threshold searching, or code changes afterward. Report unique patient/class/site/scanner counts, missingness, exclusions, site-specific estimates, patient-level accuracy/macro-F1/balanced accuracy/confusion counts, and **patient-clustered bootstrap 95% CIs**. Mark any absent class **`not estimable`** (never `100%`). Stop immediately after that single locked pass.
