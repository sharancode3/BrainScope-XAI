# STAGE 16 — Final Continuation Report: What Improved and What Remains Unproven

**Project:** `BRAINSCOPE-XAI`  
**Stage:** Stage 16 (Final Continuation Synthesis — Zero New Training, Zero Test Inspection)  
**Artifact Directory:** `results/continuation/stage16_final_continuation_report_2026-12-07/`  
**Classification:** **2D Image-Level Research Demonstrator** (`independent_confirmation: false`, `calibrator_fitted: false`)

---

## Executive Summary

Across Stages 10–15, software verification and controlled exploratory experiments improved **reproducibility, backend-checkpoint parity, and reused-validation optimization performance**, while **patient-level generalization, clinical probability calibration, anatomical localization, and external clinical validity remain unproven**:

1. **Software & Selected Deployment State (`stage11-selected-backend` vs. `main`):** On an isolated worktree branch `stage11-selected-backend` (commit `ed6c9cb`, `9` files changed, `+1153/-755`), the inference backend was updated and verified against `checkpoints/resnet18_frozen_winner.pth` (`SHA-256 = 6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`) using deterministic PIL `Resize((224,224))` parity (`960/960` validation rows matched, `0` mismatches, `mean_abs_diff = 4.043259863877631e-05`, `6/6` contract tests passing in `4.076s`), with unlinked `he`/`clahe` scores set to `None`/`"Unverified"` and `"independent_confirmation": false`. Meanwhile, the `main` branch (`4bcbcb6`) remains untouched and still points to legacy `resnet18_baseline.pth` (`906/960`, `94.38%` previously consulted internal test accuracy).
2. **Controlled GPU Benchmarks (`21` RTX 3050 runs across Stages 13–15, `test_partition_loaded = false`):**
   - **Stage 13 (Architecture Comparison, `max Macro-F1` selection):** `resnet18_raw_rot5` (`2,791/2,880`, `96.91% ± 1.11 pp` pooled 3-seed validation accuracy) outperformed `efficientnet_b0` (`2,741/2,880`, `95.17% ± 1.10 pp`) and torchvision `swin_t` (`2,109/2,880`, `73.23% ± 10.07 pp`). Seed `17` reproduced `checkpoints/resnet18_frozen_winner.pth` byte-for-byte (`936/960`, `97.50%` validation accuracy).
   - **Stage 14 (Intensity Jitter Ablation, `max Macro-F1` selection):** Training-only `±6%` brightness/contrast/gamma jitter (`candA_raw_rot5_bcg06`) reached `2,795/2,880` (`97.05% ± 0.22 pp`) validation accuracy but lowered mean Macro-F1 (`97.42% ± 0.94 pp` vs. control `97.66% ± 0.87 pp`) and introduced seed-level recall drops on minority/mild classes; it was **not promoted**. Arm B (`MixUp`) was **excluded and not run**.
   - **Stage 15 (Optimization & Post-Freeze Seed Ensemble, `min val_loss` selection — Exploratory Only):** `armA_adamw_cosine` (`AdamW lr=1e-4, wd=0.01`, `1`-epoch warmup + `7`-epoch cosine schedule) improved validation performance over `ctrl_valloss` (`2,847/2,880`, `98.85% ± 0.38 pp` vs. `2,787/2,880`, `96.77% ± 1.35 pp` across seeds `17, 42, 2026`, Macro-F1 `98.74% ± 0.91 pp` vs. `96.13% ± 3.53 pp`, ModerateDemented recall `30/30` = `100.00%`). `armB_ls005` (`label_smoothing=0.05`) collapsed on the Moderate class (`0.33–0.36` F1) and was **rejected** (`2,711/2,880`, `94.13% ± 1.01 pp`). A post-freeze `armA` 3-seed soft-voting ensemble (`1/3` probability average, no retraining or threshold tuning) scored `956/960` (`99.58%`) validation accuracy (`99.69%` Macro-F1).
3. **Why Exploratory Validation Gains Do Not Establish Generalization or Approach `99.9999%`:** All Stage 13–15 gains occurred on a **reused `960`-image validation split** (containing only `10` ModerateDemented slices and zero patient/exam identifiers). No Stage 15 checkpoint was promoted to the `stage11-selected-backend` app or tested on the previously consulted `960`-image test split (`0.1042 pp` resolution per image). Under an ideal independent-binomial model, achieving a one-sided 95% upper error bound `<= 10^-6` (`99.9999%`) requires `0` failures across **`n = 2,995,731`** (~3.0 million) independent cases—a condition this non-independent 2D Kaggle JPEG slice collection cannot satisfy.

---

## 1. Strict Separation: Implemented vs. Trained vs. Selected vs. Prepared/Blocked

A prepared protocol, script, or branch commit is **not** an experiment result, and an exploratory optimization winner on a reused validation split is **not** a validated clinical or production checkpoint.

| Category | Exact Artifact / Component | Scope & Execution Status | Selection / Deployment Status |
|---|---|---|---|
| **Untouched Code Branch (`main`)** | `c:\SHARAN PROJECTS\BRAINSCOPE-XAI` (`main` @ `4bcbcb6`) | Holds Stages 01–03, 05–07, 09–10, 12–16 records and training scripts (`stage4_augmentation.py`, `src/training/stage13_arch_benchmark.py`, `stage14_aug_benchmark.py`, `stage15_opt_benchmark.py`); original backend code untouched | Backend still wired to legacy `resnet18_baseline.pth` (`906/960`, `94.38%` historical internal test acc); does **not** include Stage 11 parity port |
| **Historical Worktree (`stage04`)** | `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` (`stage04-backend-port` @ `4bcbcb6`) | Earlier uncommitted backend port work + Stage 08 methodological Grad-CAM audit (`stage08_gradcam_method_report.md`) | Superseded cleanly by committed Stage 11 branch (`ed6c9cb`) |
| **Implemented Backend Port (`stage11`)** | `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage11` (`stage11-selected-backend` @ `ed6c9cb`, `9` files, `+1153/-755`) | Enforces pre-load SHA-256 verification of `checkpoints/resnet18_frozen_winner.pth`, PIL `Resize((224,224))` parity (`960/960` matched, `mean_abs_diff = 4.043259863877631e-05`), unlinked `he`/`clahe` set to `None`/`"Unverified"`, `"independent_confirmation": false`, `6/6` tests passing (`4.076s`) | **Selected & Backend-Verified Deployment Checkpoint** in isolated `stage11` worktree; not merged onto `main` |
| **Stage 13 Trained (`9` GPU runs)** | `resnet18`, `efficientnet_b0`, `swin_t` (`27.52M` params, `torchvision`) × seeds `[17, 42, 2026]` | Executed on RTX 3050 GPU under `max Macro-F1`, `test_partition_loaded = false`; `resnet18` seed 17 reproduced `checkpoints/resnet18_frozen_winner.pth` (`SHA-256 = 6396b6c1...`) | `resnet18` **Retained**; `efficientnet_b0` and `swin_t` **Not Promoted** |
| **Stage 14 Trained (`3` GPU runs)** | `candA_raw_rot5_bcg06` (`±6%` intensity jitter) × seeds `[17, 42, 2026]` vs. Stage 13 control | Executed on RTX 3050 GPU under `max Macro-F1`, `test_partition_loaded = false` | **Not Promoted** (hurt mean Macro-F1 & seed-level Mild/VeryMild/Mod metrics) |
| **Stage 15 Trained (`9` GPU runs + `1` ensemble eval)** | `ctrl_valloss`, `armA_adamw_cosine`, `armB_ls005` × seeds `[17, 42, 2026]` + `armA` 3-seed soft-voting ensemble (`1/3` avg probs) | Executed on RTX 3050 GPU under `min val_loss`, `test_partition_loaded = false` | `armA_adamw_cosine` (`acc928d2...`, `1d21e2a4...`, `f1400738...`) & 3-seed ensemble **Promoted on Reused Validation Only (Exploratory)**; **NOT** deployed in `stage11` app or tested on internal test |
| **Prepared / Excluded / Blocked** | `Stage 05–07` readiness & calibration gates; `Phase 2.5` CBAM; `Phase 2.6` native 3D MRI; `Stage 14` Arm B (`MixUp`); `timm` `ViT-Tiny`/`DeiT-Tiny` | **Zero models/volumes trained or calibrated**: `calibrator_fitted = false`, CBAM `0` models, 3D MRI `0` volumes (N4 inapplicable to 2D JPEGs), MixUp excluded after Stage 02 literature check, `timm` not installed | **Not Experiment Results** |

---

## 2. Reconciled Accuracy Reporting (Counts Before Percentages; Splits Strictly Separated)

Per Stage 16 rules, every accuracy value below states **exact integer/pooled counts (`k/n`) before rounded percentages**, names the split, candidate, seed or 3-seed pooled denominator (`2,880 = 3 × 960`), selection rule, and promotion status. Validation metrics (`split == 'val'`) and previously consulted historical internal-test metrics (`split == 'test'`) are kept in **separate tables** and must never be conflated. A single-seed figure such as `936/960` (`97.50%`) must **never** be reported as a bare `"97.5%"` or compared directly against a 3-seed mean.

### 2A. Stage 13–14 Validation Results (`split == 'val'`, `n = 960` per seed / `n = 2,880` pooled; `max Macro-F1` selection; Exploratory Reused Split)

| Stage / Candidate | Seed(s) | Exact Count & Acc (`k/n`, `%`) | Macro-F1 | Balanced Acc | Moderate Recall (`k/n`, `%`) | NLL / Brier | Selected Model / Disposition |
|---|---|---|---|---|---|---|---|
| Stage 13 `resnet18_raw_rot5` | `17` | `936/960` (`97.50%`) | `98.23%` | `98.30%` | `10/10` (`100.00%`) | `0.0711` / `0.0370` | **Selected Winner** (`epoch 7`; SHA `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`) |
| Stage 13 `resnet18_raw_rot5` | `42` | `937/960` (`97.60%`) | `98.10%` | `98.24%` | `10/10` (`100.00%`) | `0.0769` / `0.0402` | Control seed (`epoch 8`; SHA `806b1e01796c8ad33cd6b0cb9898bc29166991160fd94071da2c1c9fedbc746e`) |
| Stage 13 `resnet18_raw_rot5` | `2026` | `918/960` (`95.63%`) | `96.66%` | `96.51%` | `10/10` (`100.00%`) | `0.1193` / `0.0645` | Control seed (`epoch 5`; SHA `00182fbb7e72f6830d66f18e5614e2b1327fe6c3718330732c38b9925e709ad7`) |
| **Stage 13 `resnet18_raw_rot5` Pooled Mean** | `17, 42, 2026` | **`2,791/2,880` (`96.91% ± 1.11 pp`)** | `97.66% ± 0.87 pp` | `97.69% ± 1.02 pp` | `30/30` (`100.00% ± 0.00 pp`) | — | **Retained Control Architecture** |
| Stage 13 `efficientnet_b0` | `17` / `42` / `2026` | `925/960` (`96.35%`) / `904/960` (`94.17%`) / `912/960` (`95.00%`) | — | — | `10/10` each | — | Per-seed runs (`max Macro-F1`) |
| **Stage 13 `efficientnet_b0` Pooled Mean** | `17, 42, 2026` | **`2,741/2,880` (`95.17% ± 1.10 pp`)** | `96.43% ± 0.87 pp` | — | `30/30` (`100.00%`) | — | **Not Promoted** |
| Stage 13 `swin_t` (`27.52M` params) | `17` / `42` / `2026` | `784/960` (`81.67%`) / `596/960` (`62.08%`) / `729/960` (`75.94%`) | — | — | `6/10` / `8/10` / `8/10` | — | Per-seed runs (`timm` absent; `torchvision` fallback) |
| **Stage 13 `swin_t` Pooled Mean** | `17, 42, 2026` | **`2,109/2,880` (`73.23% ± 10.07 pp`)** | `74.37% ± 8.46 pp` | — | `22/30` (`73.33%`) | — | **Not Promoted** |
| Stage 14 `candA_raw_rot5_bcg06` | `17` / `42` / `2026` | `931/960` (`96.98%`) / `930/960` (`96.88%`) / `934/960` (`97.29%`) | `97.87%` / `96.34%` / `98.05%` | — | Mod F1 `95.24%` (seed 42) | — | VeryMild recall `94.94%` (seed 17); Mild recall `94.78%` (seed 42) |
| **Stage 14 `candA_raw_rot5_bcg06` Pooled Mean** | `17, 42, 2026` | **`2,795/2,880` (`97.05% ± 0.22 pp`)** | `97.42% ± 0.94 pp` | `97.61% ± 0.47 pp` | — | — | **Not Promoted** (lower Macro-F1 & BalAcc than Stage 13 control) |

### 2B. Stage 15 Validation Results (`split == 'val'`, `n = 960` per seed / `n = 2,880` pooled; `min val_loss` selection; Exploratory Reused Split)

| Stage / Candidate | Seed(s) | Exact Count & Acc (`k/n`, `%`) | Macro-F1 | Balanced Acc | Moderate Notes / Loss | Selected Model / Disposition |
|---|---|---|---|---|---|---|
| Stage 15 `ctrl_valloss` | `17` / `42` / `2026` | `936/960` (`97.50%`) / `937/960` (`97.60%`) / `914/960` (`95.21%`) | `98.23%` / `98.10%` / `92.06%` | — | ep `7`/`8`/`7`; val_loss `0.0569`/`0.0644`/`0.1058`; seed 2026 Mod prec `10/14` | Control under `min val_loss` |
| **Stage 15 `ctrl_valloss` Pooled Mean** | `17, 42, 2026` | **`2,787/2,880` (`96.77% ± 1.35 pp`)** | `96.13% ± 3.53 pp` | — | — | Baseline for Stage 15 |
| Stage 15 `armA_adamw_cosine` | `17` | `953/960` (`99.27%`) | `99.44%` | — | ep `8`; val_loss `0.0289`; SHA `acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343` | Exploratory run (not deployed) |
| Stage 15 `armA_adamw_cosine` | `42` | `948/960` (`98.75%`) | `99.06%` | — | ep `7`; val_loss `0.0495`; SHA `1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f` | Exploratory run (not deployed) |
| Stage 15 `armA_adamw_cosine` | `2026` | `946/960` (`98.54%`) | `97.71%` | — | ep `8`; val_loss `0.0438`; SHA `f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d` | Exploratory run (not deployed) |
| **Stage 15 `armA_adamw_cosine` Pooled Mean** | `17, 42, 2026` | **`2,847/2,880` (`98.85% ± 0.38 pp`)** | `98.74% ± 0.91 pp` | `99.07% ± 0.29 pp` | Mod recall `30/30` (`100.00%`); NLL `0.0422`, Brier `0.0195` | **Promoted on Reused Validation Only (Exploratory)** |
| Stage 15 `armB_ls005` | `17` / `42` / `2026` | `906/960` (`94.38%`) / `893/960` (`93.02%`) / `912/960` (`95.00%`) | — | — | Moderate F1 collapsed (`0.33–0.36`) | Per-seed runs |
| **Stage 15 `armB_ls005` Pooled Mean** | `17, 42, 2026` | **`2,711/2,880` (`94.13% ± 1.01 pp`)** | `80.80% ± 0.69 pp` | — | Moderate class collapse | **Rejected** |
| **Stage 15 `armA` 3-Seed Soft-Voting Ensemble** | `17+42+2026` | **`956/960` (`99.58%`)** | `99.69%` | `99.61%` | Prob-avg NLL `0.0358` (logit `0.0255`); Brier `0.0137` (`0.0105`); CM `[[133,0,1,0],[0,10,0,0],[0,0,479,1],[0,0,2,334]]`; Mod `10/10` (`100.00%`) | **Promoted on Reused Validation Only (Exploratory)**; not deployed or externally tested |

### 2C. Historical Previously Consulted Internal Test Results (`split == 'test'`, `n = 960`; Untouched in Stages 10–16)

| Historical Candidate (Phase 1 / Audit) | Seed(s) | Exact Count & Acc (`k/n`, `%`) | Macro-F1 / BalAcc | Moderate Recall (`k/n`, `%`) | Role in Selection & Current Relevance |
|---|---|---|---|---|---|
| `raw_rot5` Seed 17 (`checkpoints/resnet18_frozen_winner.pth`) | `17` | `936/960` (`97.50%`, Wilson `[96.31%, 98.31%]`) | Macro-F1 `98.20%` / BalAcc `98.31%` | `9/9` (`100.00%`) | Historical single-seed test figure; **must not** be written as bare `"97.5%"` or equated to 3-seed mean; currently wired in `stage11-selected-backend` |
| `raw_rot5` 3-Seed Internal Test (`17`, `42`, `2026`) | `17` / `42` / `2026` | `936/960` (`97.50%`) / `931/960` (`96.98%`) / `914/960` (`95.21%`) | — | — | Pre-consulted per-seed internal holdout results |
| **`raw_rot5` 3-Seed Internal Test Pooled Mean** | `17, 42, 2026` | **`2,781/2,880` (`96.56% ± 1.20 pp`)** | Macro-F1 `96.58% ± 1.97 pp` | `26/27` (`96.30% ± 6.42 pp`) | Historical 3-seed internal holdout benchmark; not re-scored in Stages 10–16 |
| Legacy `resnet18_baseline.pth` | Historical | `906/960` (`94.38%`) | — | — | Still loaded on untouched `main` (`4bcbcb6`) |
| Historical `clahe` / `he` ablations | Historical | `913/960` (`95.10%`) / `751/960` (`78.23%`) | — | — | Prior internal holdout ablations (`data_audit_report.md`) |

**Interpretation Rule:** Although validation accuracy rose across Stage 13–15 controls (`2,791/2,880` = `96.91% ± 1.11 pp`), Stage 15 `armA_adamw_cosine` (`2,847/2,880` = `98.85% ± 0.38 pp`), and the Stage 15 `armA` 3-seed soft-voting ensemble (`956/960` = `99.58%`), that rise occurred strictly on the **reused image-level validation set**. It **does not** prove patient-level generalization, external scanner generalization, or untouched-test superiority, and Stage 11–selected `checkpoints/resnet18_frozen_winner.pth` remains the frozen verified backend artifact until a patient-disjoint external protocol exists.

---

## 3. Six Research-Gap Dispositions (Stage 12 Framework: Software Fixes vs. New Data Required)

Stage 12 documented six structural research gaps. Software engineering and honest metric reporting in Stages 10–16 resolved **reproducibility, transform-parity, guardrail, and disclosure defects**, while **none** of the underlying data-provenance or clinical-evidence gaps were eliminated. All six gaps are explicitly not "fixed":

| Gap ID & Topic | What Was Achieved With Current Code & Reporting | What Requires New Authorized Data or Reference Labels |
|---|---|---|
| **Gap 1: Patient Identity & Slice-to-Patient Linkage** | Added manifest hashing (`splits.csv`), zero-test-touch discipline (`test_partition_loaded = false`), and explicit reporting distinguishing slice-level validation from patient-level independence. Documented clearly that the **`543` equal coarse 64-bit dHash groups across splits** (`0` exact byte/pixel duplicates) are **similarity flags only**—they warn of possible shared/near-duplicate anatomy but **do not prove duplicate patients or leakage**. | **Cannot be solved in code:** Current Kaggle 2D JPEGs carry `0` EXIF/patient/exam identifiers. Resolving patient independence requires a new authorized dataset with stable pseudonymous patient and exam IDs to enforce patient-disjoint splits *before* training. |
| **Gap 2: Independent External Cohort & Split Reuse** | Enforced matched deterministic validation (`PIL Resize`), pre-load SHA-256 verification (`stage11`), `"independent_confirmation": false` in the backend API, explicit separation of Stage 13–15 reused validation from previously consulted test counts (`k/n`), and Stage 07 freeze rules. | **Cannot be solved in code:** No external clinical cohort exists. Confirming external generalization requires a new multi-site/independent external cohort locked away from model selection under an independent custodian. |
| **Gap 3: Clinically Adjudicated Reference Labels & Acquisition Provenance** | Preserved fixed `0..3` class map and manifest provenance across `4,480` train / `960` val / `960` test JPEGs (`6,400` slices); removed unverified preprocessing claims (`he`/`clahe` scores set to `None`/`"Unverified"`); avoided inapplicable native-volume corrections (e.g., N4 bias correction on 2D JPEGs). | **Cannot be solved in code:** Source JPEGs have `0` scanner/sequence provenance or documented clinical diagnostic/CDR criteria. Clinical validity requires clinically adjudicated reference labels and acquisition metadata. |
| **Gap 4: Class Imbalance & Insufficient Moderate-Stage Patients** | Computed class weights strictly from the `4,480` train rows; enforced class-recall guardrails across seeds (rejecting `armB_ls005` when Moderate F1 collapsed to `0.33–0.36` and rejecting `candA` for Mild/VeryMild/Mod drops); mandated explicit `k/n` support before percentages (`10/10` val Mod, `9/9` single-seed test Mod, `26/27` 3-seed test Mod). | **Cannot be solved in code:** Only `10` ModerateDemented validation images and `9` internal-test images exist in the split (`1` error = `10.00 pp` val swing). Meaningful clinical power requires recruiting enough Moderate-stage patients across development and external test sets. |
| **Gap 5: Probability Calibration & Threshold Justification** | Reported NLL and Brier alongside accuracy (`armA` 3-seed mean NLL `0.0422` / Brier `0.0195`; ensemble prob-avg NLL `0.0358` / logit-avg `0.0255`); avoided post-hoc validation confidence threshold tuning; kept `calibrator_fitted = false` explicit. | **Cannot be solved in code:** Reliable post-hoc calibration (temperature scaling, decision thresholds, clinical risk curves) requires an independent **patient-disjoint calibration cohort** not used for training or model selection. |
| **Gap 6: Anatomical Localization Labels & Quantitative XAI** | Audited Grad-CAM methodology in Stage 08 (`stage08_gradcam_method_report.md`) and fixed backend inference parity in `stage11-selected-backend` so saliency visuals run cleanly for qualitative research exploration without fabricating quantitative localization scores. | **Cannot be solved in code:** Current 2D slice dataset lacks ground-truth atrophy/lesion masks or anatomical localization annotations. Quantitative localization claims require expert ROI/volumetric labels. |

---

## 4. The `99.9999%` Statistical Boundary

Claims or targets near **`99.9999%` (`1 - 10^-6`)** accuracy are mathematically and statistically unsupportable on this dataset:

1. **Discrete Resolution Ceiling (`n = 960`):** Both the internal test split and the validation split contain `n = 960` images. A single prediction changes observed accuracy by `1 / 960 = 0.1042` percentage points—more than **three orders of magnitude coarser** than a `0.0001` percentage-point (`10^-6`) margin.
2. **Consulted Split Invalidation:** The `960`-image internal test split was already inspected in Phase 1 (`final_accuracy_evaluation_report.md`, `data_audit_report.md`), and the `960`-image validation split was reused across Stages 13–15 (`21` GPU runs + `1` ensemble evaluation) plus prior Phase 1/2 experiments. Even observing `960/960` (`100.00%`) on a previously consulted or reused split would **not** demonstrate `99.9999%` real-world accuracy.
3. **Exact Independent-Binomial Requirement:** Under an ideal independent-binomial model, achieving zero observed errors (`0 / n`) requires **`n = 2,995,731`** (~3.0 million) independent cases just to place a one-sided 95% exact Clopper-Pearson upper error bound near one per million (`(1 - 10^-6)^n <= 0.05` => `ceil(ln(0.05) / ln(1 - 10^-6)) = 2,995,731`).
4. **Non-Independence of Current JPEGs:** The existing `6,400` 2D JPEG slices do not have verified patient identifiers, exam identifiers, or scan-independence guarantees (`543` equal coarse 64-bit dHash similarity groups span splits). Because observations are not known to be independent patients, **even the standard independent-binomial bound calculation is unavailable here**. Tuning further on the current dataset will not move a model closer to a credible `99.9999%` clinical claim.

---

## 5. Concrete Next-Data Plan (CLAIM 2024 Framework) & Stop Recommendation

Under **CLAIM 2024** reporting principles, internal validation/testing on data drawn from the same single-source slice distribution characterizes **internal pipeline behavior only** and **must be strictly separated from external testing** on an independent cohort. At present, `BRAINSCOPE-XAI` must be presented solely as a **2D image-level research demonstrator**.

### Concrete Prerequisites Before Any Further Training, Calibration, or Clinical Evaluation
1. **Authorized Clinical Cohort & Provenance:** Acquire a clinically governed MRI cohort with documented institutional/ethics authorization, scanner vendor/field-strength/sequence provenance, and clinically adjudicated reference diagnoses (e.g., standardized CDR / clinical diagnostic protocol), rather than unlinked public 2D JPEG exports.
2. **Stable Pseudonymous Patient & Exam Identifiers:** Assign persistent pseudonymous `patient_id` and `exam_id` keys before preprocessing so multiple slices or follow-up visits from the same person never cross split boundaries.
3. **Pre-Registered Patient-Disjoint Partitions:** Partition patients *before* any training into distinct:
   - **Development partition** (patient-disjoint train and internal validation),
   - **Calibration partition** (held-out patient-disjoint cohort solely for probability calibration / threshold setting), and
   - **Locked external test partition (`external_locked`)** from independent clinical sites/scanners.
4. **Adequate Per-Class, Per-Site, and Per-Scanner Sample Sizes:** Prospectively power minority severity strata—especially **Moderate-stage** (and any Severe) patients across each site/scanner—so single-case fluctuations do not swing class recall by `10.00 pp`.
5. **Independent Custodian Governance:** Hold `external_locked` behind an independent custodian / honest broker so models and ensembles (`armA_adamw_cosine` or future volumetric/2D architectures) are frozen first, evaluated **once** externally without iterative feedback, and reported under CLAIM 2024's explicit internal-vs-external distinction (with anatomical localization masks added if spatial XAI claims are desired).

### Operational Recommendation
- **Halt further hyperparameter, architecture, or augmentation tuning on the reused `6,400`-image Kaggle split** if the authorized patient-linked data prerequisites above are unavailable. Continuing to optimize Stage 15 checkpoints against the reused `960`-image validation split risks overfitting that fixed slice sample without adding patient-level, calibrated, or external clinical evidence.
