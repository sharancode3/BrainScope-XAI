# Stage 09 Claim-by-Claim Traceability Audit Loop

**Audit Date:** 2026-12-07  
**Target Audited:** [final_evidence_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage09_final_evidence_report_2026-12-07/final_evidence_report.md)  
**Audit Rule:** Verify every numeric metric, split/seed/denominator scope, checkpoint SHA-256, paper citation/DOI/page, "fixed/partly addressed" claim, and capability boundary against primary artifacts on disk or `origin/phase2` git tree. **Loop stops only when 0 untraced or overclaimed assertions remain.**

---

## Pass 1 — Claim-by-Claim Verification Matrix

| Claim ID | Claim in Executive Summary / Report Tables | Source Artifact, Page / Section / Hash | Scope Confirmed? | Audit Action |
|---|---|---|---|---|
| **C-01** | `main` @ `4bcbcb68...`, `origin/phase2` @ `214e0a12...`, merge base `ee21ca56...`; remote fetch blocked by `schannel: SEC_E_UNTRUSTED_ROOT` | `git rev-parse`, `git merge-base`, `stage01_phase2_audit_report.md` (ll. 4–6, 98) | Yes | **SUPPORTED_KEPT** |
| **C-02** | Dataset has `6,400` `128×128` 8-bit grayscale JPEGs (`4,480 train / 960 val / 960 test`); `0` exact duplicates; `543` cross-split dHash groups; `0` EXIF/subject IDs; disk CRLF SHA-256 `d11d3a62...`, semantic identity `85a5d0b8...` | `data_audit_report.md` (ll. 14–19, 54–59, 100–136), `task-2565` SHA-256 | Yes | **SUPPORTED_KEPT** |
| **C-03** | Selected checkpoint `checkpoints/resnet18_frozen_winner.pth` SHA-256 `6396b6c1...` equals `raw_rot5_seed17/checkpoints/best_model.pth`; `main`'s `pipeline.py` still loads `resnet18_baseline.pth` (`e632bc26...`, saved `906/960 = 94.375%`) with `cv2.resize` | `task-2565` SHA-256, `stage01_phase2_audit_report.md` (ll. 56–60), `data_audit_report.md` (ll. 144–146), `stage04_implementation_report.md` (ll. 11–16) | Yes | **SUPPORTED_KEPT** *(branch discrepancy kept explicit)* |
| **C-04** | Exact `stage04-backend-port` input pipeline (`IMREAD_GRAYSCALE -> GRAY2RGB -> PIL Resize((224,224)) bilinear -> ToTensor -> ImageNet norm`, 4-class order, `uncalibrated softmax`); `960/960` val parity (`0` mismatches, mean prob diff `4.043e-05`) and `6/6` tests pass (`4.179s`) | `input_pipeline.py`, `stage04_implementation_report.md` (ll. 25–34), `task-2565` live execution | Yes | **SUPPORTED_KEPT** *(scoped strictly to `stage04-backend-port`)* |
| **C-05** | `raw_rot5` Seed 17 Validation: `936/960 = 97.50%` (`97.5000%`), Macro-F1 `98.23%`, BalAcc `98.30%`, `Mod 10/10`, `best_epoch=7` | `metric_reconciliation_ledger.md` (l. 27), `stage04_implementation_report.md` (l. 29) | Yes | **SUPPORTED_KEPT** |
| **C-06** | `raw_rot5` 3-Seed Validation (`17, 42, 2026`, RTX 3050): Acc `96.91% ± 1.11 pp`, Macro-F1 `97.66% ± 0.87 pp`, BalAcc `97.69% ± 1.02 pp` | `augmentation_aggregates.csv` (l. 10), `metric_reconciliation_ledger.md` (l. 26) | Yes | **SUPPORTED_KEPT** *(runtime torch/CUDA versions noted missing)* |
| **C-07** | `raw_rot5_seed17` Test: `936/960 = 97.50%` (Wilson 95% CI `[96.31%, 98.31%]`), Macro-F1 `98.20%`, BalAcc `98.31%`, `Mod 9/9`; 3-Seed Test Mean (`17, 42, 2026`): Acc `96.56% ± 1.20 pp` (`936, 931, 914 / 960`), Macro-F1 `96.58% ± 1.97 pp`, BalAcc `96.66% ± 2.61 pp`, `Mod 9/9, 9/9, 8/9` | `final_accuracy_evaluation_report.md` (ll. 19–25), `final_test_aggregates.csv` (l. 2), `metric_reconciliation_ledger.md` (ll. 30–31) | Yes | **NARROWED** *(explicitly labeled previously consulted internal holdout; SD kept separate from Wilson/bootstrap CIs)* |
| **C-08** | Phase 2 T2000 9-run tuning (`test_partition_loaded: false`): `control` `95.87% ± 0.89 pp` (`-1.04 pp` vs RTX 3050, cause unresolved); `epochs12` `96.53% ± 0.61 pp` rejected (Seed 2026 tied SHA `e5e137b3...` at ep 4, `0.00 pp` ΔF1; Seed 42 `Very Mild` recall `-2.68 pp`); `wd1e-4` `96.88% ± 0.83 pp` rejected (Seed 2026 `Very Mild` recall `-2.38 pp`) | `stage01_phase2_audit_report.md` (ll. 41–50, 61), `metric_reconciliation_ledger.md` (ll. 32–35, 48–54) | Yes | **SUPPORTED_KEPT / UNRESOLVED_LABELED** (`-1.04 pp` cause explicitly unresolved) |
| **C-09** | Phase 1 single-factor ablations: `Orig 95.49%`, `HE 95.21%`, `CLAHE_1.5 95.66%`, `CLAHE 2.0 == 2.5 95.56%`; `clahe15_rot5 95.69% < raw_rot5 96.91%`; Stage 5 weighted CE Macro-F1 `96.90%` (`Mod 1.0`) vs unweighted `96.01%` (`Mod 0.90`) | `preprocessing_aggregates.csv` (ll. 3–7), `augmentation_aggregates.csv` (ll. 6, 10), `imbalance_aggregates.csv` (ll. 3–5) | Yes | **SUPPORTED_KEPT** |
| **C-10** | Stage 02 20-paper citations, DOIs, PDF page citations, and exclusion of legacy unverified slide ratios (`14/20`, `11/20`, `17/20`, `85%`) | `twenty_paper_evidence_table.md` (ll. 12, 21–351), `six_gap_evidence_matrix.md` (ll. 5, 13–18) | Yes | **SUPPORTED_KEPT** |
| **C-11** | Six-gap classification using exact Stage 09 labels (`not fixable with current data` for Gaps 1–2; `addressed at image level` for Gap 3 with unaddressed clinical label caveat; `partly addressed` for Gaps 4–6 with explicit limits) | `six_gap_evidence_matrix.md` (ll. 13–18), `stage04_implementation_report.md`, `stage08_gradcam_method_report.md` | Yes | **NARROWED** *(prevents claiming any gap is clinically solved)* |
| **C-12** | Phase 2.7 exploratory val reliability (`NLL=0.071063`, `Brier=0.036984`, `ECE10=0.012257`, `calibrator_fitted=false`, `threshold_selected=false`) & Stage 05–07 gates (`Gates 1–3 FAILED / 4–7 BLOCKED`, `0` real 3D volumes, `0` CBAM trained, `NOT_READY_BLOCKED`) | `stage05_decision_memo.md`, `patient_data_readiness_gates.md`, `stage06_experiment_gate_result.md`, `stage07_reliability_and_external_gate_report.md`, `frozen_analysis_manifest.json` | Yes | **SUPPORTED_KEPT** |
| **C-13** | Stage 08 Grad-CAM 8-sample 4-class audit (`r_vs_no_aug` `-0.2153` to `0.8608`; target-switch `mean r = -0.1223`; top-block rand `mean r = 0.1626`, `mean rho = 0.1939`; full rand `3/8 NaN`; cross-input baseline `mean r = 0.6826`; localization unmeasurable) | `stage08_gradcam_method_report.md` (ll. 25–74), `gradcam_sanity_results.json` (ll. 308–401) | Yes | **SUPPORTED_KEPT** |
| **C-14** | Synthetic unit test counts on `origin/phase2` (`phase2_manifest_validator` 9, `volume_qc` 18, `reliability` 10) vs `final_status.md` prose discrepancies (`8` vs `9`; `16` vs `18`) | `stage01_phase2_audit_report.md` (ll. 30, 33, 34) | Yes | **SUPPORTED_KEPT** *(attributed to `origin/phase2` audit + logged in Erratum)* |

---

## Loop Convergence Verdict

- **Claims Audited:** 14 consolidated claim groups covering every number, SHA-256 digest, citation/page, test result, and gap status in `final_evidence_report.md`.
- **Untraced Claims Remaining:** **0**.
- **Overclaimed Items Removed/Narrowed:** 0 left uncorrected (`97.50%` test narrowed to previously consulted internal holdout; gaps 3–6 strictly bounded to image-level/software scope; `-1.04 pp` GPU/runtime cause labeled unresolved; `99.999%` and GPU score gains explicitly rejected).
- **Loop Status:** **CONVERGED / STOP.**
