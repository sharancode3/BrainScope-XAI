# Stage 05 Decision Memo: Patient-Data Readiness & Study Disposition

- **Date:** 2026-12-07
- **Preservation Check:** `Dataset/splits/splits.csv` (SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`) and all `6,400` JPEG images under `Dataset/` remain 100% unaltered. Zero patient data was downloaded, fabricated, inferred, or staged.

---

## 1. Per-Arm Go / No-Go Verdict

| Proposed Phase 2 Arm | Gate Disposition | Reason |
|---|---|---|
| **Patient-Level 2D Baseline Cohort Study** | **`NOT READY / STOPPED`** | Critical Gates 1, 2, and 3 fail: no DUA/IRB/storage approval, no patient/exam linkage keys, no clinically adjudicated reference mapping. |
| **Phase 2.5 Attention Comparison (CBAM vs. ResNet-18)** | **`NOT READY / STOPPED`** | Blocked by Gates 1–4 and Gate 7: no patient-disjoint dev cohort, no paired clinical baseline, no approved per-class harm margins or support floor. |
| **Phase 2.6 Volumetric Ingestion & 2D-vs-3D Study** | **`NOT READY / STOPPED`** | Blocked by Gates 1–3 and Gate 6: `0` real native DICOM/NIfTI MRI volumes exist; stacking 2D JPEGs is invalid; 4 GiB training budget untested on real 3D tensors. |
| **Phase 2.7 Probability Calibration & Deferral Thresholding** | **`NOT READY / STOPPED`** | Blocked by Gates 1–5 and Gate 7: `calibrator_fitted=false`, `threshold_selected=false`, no separately reserved calibration/assessment patients, no approved harm/review-capacity limits. |
| **Independent External Validation Study** | **`NOT READY / STOPPED`** | Blocked by Gates 1–5: no external cohort custodian, no cross-site non-overlap verification, no sealed lockbox storage. |

**Stage 06 Block:** **Do NOT begin Stage 06 (any patient-level, 3D, CBAM training, calibration fit, or external cohort run) unless Gates 1–7 pass with documented sign-off for the exact proposed cohort.**

---

## 2. Explicit Separation: Preparation-Only vs. Blocked Actions

### Permitted Now (Strictly Software, Protocol & Engineering Preparation Only — No Patient Data)
- Maintaining and selectively hardening the **Phase 1 2D research demonstrator** (Stage 04 isolated backend fixes on branch `stage04-backend-port`, synthetic verification suites using existing validation rows only).
- Porting or maintaining **offline readiness/QC tooling and synthetic unit tests** (`phase2_manifest_validator.py`, `volume_qc.py`, `reliability.py`) that validate schemas/contracts purely against synthetic fixtures without reading unauthorized cohorts.
- Drafting **institutional governance submissions** (DUA scope, ethics/IRB protocol, controlled-storage architecture) and convening the **clinical lead + biostatistician** to specify diagnostic mapping rules (`cohort_schema.md`), minimum rare-class sample sizes, and clinical harm margins.

### Explicitly Blocked (Must Not Execute Until Gates 1–7 Pass)
- Downloading, requesting, transferring, or reading any new clinical/public neuroimaging cohort without written Gate 1 authorization.
- Modifying `Dataset/splits/splits.csv`, generating synthetic/inferred patient IDs from Kaggle filenames, or stacking 2D JPEGs into synthetic 3D volumes.
- Instantiating or training any CBAM model (`Phase 2.5`), running DICOM/NIfTI resampling/training (`Phase 2.6`), fitting temperature scaling / isotonic calibration or picking a deferral threshold (`Phase 2.7`), or consulting any test/external split.
