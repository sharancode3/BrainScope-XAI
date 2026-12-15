# STAGE 19 — Final Model Card & Accuracy Evidence Report

**Report Date:** `2026-12-07`  
**Stage Policy:** Read-only synthesis over Stage 15, Stage 17, Stage 18, and Phase 1 artifacts (`0` inference reruns, `0` model/checkpoint edits, `0` split changes, `0` threshold/app changes).  
**Exact Conclusion:** **`best current image-level candidate, evidence limited to validation and previously consulted internal test`**

---

## 1. Model Card: Stage 15 `armA_adamw_cosine` 3-Seed Ensemble

- **Model Identity:** Equal-weight (`1/3`) arithmetic mean of **softmax class probabilities** from three fine-tuned `torchvision.models.resnet18` (`nn.Linear(512, 4)`, `11,178,564` params each) models trained across random seeds `17`, `42`, and `2026` under `Arm A` (`AdamW(lr=1e-4, weight_decay=0.01)`, 1-epoch linear warmup `0.1 -> 1.0`, 7-epoch cosine decay to `1e-6`, `min_val_loss` epoch selection `8 / 7 / 8`, train-only `±5°` rotation, train-only inverse-frequency class weights `[1.7863, 24.8889, 0.5000, 0.7143]`).
- **Frozen Checkpoints (`SHA-256`):**
  - Seed `17` (`epoch 8`): [best_model.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth) — `acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343`
  - Seed `42` (`epoch 7`): [best_model.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth) — `1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f`
  - Seed `2026` (`epoch 8`): [best_model.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth) — `f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d`
- **Deterministic Input & Output Contract:** Grayscale OpenCV decode -> `GRAY2RGB` -> PIL `Resize((224, 224))` bilinear -> `ToTensor()` -> ImageNet normalization -> elementwise `1/3` softmax probability average -> `argmax` over `[Mild Demented (0), Moderate Demented (1), Non Demented (2), Very Mild Demented (3)]`.
- **Intended Scope:** **2D image-level research prototype only** (`independent_confirmation = false`, `calibrated = false`). Not cleared for clinical diagnosis, patient triage, or patient-level probability reporting.

---

## 2. Four Strictly Separated Facts

### Fact 1 — Validation Result (`Stage 15`, Repeatedly Used Image-Level Validation Set, `n = 960`)
- The Stage 15 three-ResNet-18 softmax-probability-averaged ensemble (`armA_adamw_cosine`, seeds `17, 42, 2026`) scored **`956/960 = 99.58%`** (`4` errors) on the **repeatedly used image-level validation set** ([stage15_optimization_and_ensemble_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_optimization_and_ensemble_report.md)), with Balanced Accuracy `99.61%`, Macro-F1 `99.69%`, uncalibrated NLL `0.0358`, Brier `0.0137`, and raw confusion matrix `[[133, 0, 1, 0], [0, 10, 0, 0], [0, 0, 479, 1], [0, 0, 2, 334]]`. *(Single-seed `armA` mean across `17/42/2026`: `2,847/2,880 = 98.85% ± 0.38 pp`.)*

### Fact 2 — Newly Measured Internal Test Result (`Stage 18`, **Previously Consulted Internal Test Set**, `n = 960`)
- Under [stage18_test_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage18_test_protocol.json), the one-time frozen ensemble evaluation on the **`previously consulted internal test set`** (`Dataset/splits/splits.csv`, `split == 'test'`) achieved ([stage18_test_evaluation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/stage18_test_evaluation_report.md)):
  - **Overall Accuracy:** **`951/960 = 99.06%`** (`9` errors) | **Image-Level 95% Wilson CI:** **`[98.23%, 99.51%]`**
  - **Balanced Accuracy:** **`99.06%`** | **Macro-F1:** **`97.80%`** | **Weighted-F1:** **`99.06%`**
  - **Uncalibrated Softmax NLL / Brier:** `0.0406` / `0.0162` (`calibrated = false`)
  - **Raw `4 × 4` Confusion Matrix** (`rows = actual`, `cols = predicted`, `[Mild, Moderate, Non, Very Mild]`):
    `[[132, 1, 2, 0], [0, 9, 0, 0], [2, 0, 477, 1], [1, 0, 2, 333]]`
  - **Per-Class Metrics (`k/n`):**
    - `Mild Demented` (`n = 135`): Precision `132/135 = 97.78%`, Recall `132/135 = 97.78%`, F1 `97.78%`
    - `Moderate Demented` (`n = 9`): Precision **`9/10 = 90.00%`**, Recall `9/9 = 100.00%`, F1 **`94.74%`**
    - `Non Demented` (`n = 480`): Precision `477/481 = 99.17%`, Recall `477/480 = 99.38%`, F1 `99.27%`
    - `Very Mild Demented` (`n = 336`): Precision `333/334 = 99.70%`, Recall `333/336 = 99.11%`, F1 `99.40%`
- **Validation-to-Test Discrepancy (Disclosed Without Re-Tuning):** Internal test performance is **`-0.52 pp`** lower in overall accuracy (`951/960 = 99.06%` vs `956/960 = 99.58%`) and **`-1.89 pp`** lower in Macro-F1 (`97.80%` vs `99.69%`), with `1` Mild image misclassified as Moderate reducing `Moderate` precision to `9/10 = 90.00%` (`94.74%` F1 vs `100.00%` on validation). This result **must not** be called external or untouched testing and does **not** authorize tuning on the test split.

### Fact 3 — Historical Reference (Distinct Single Model & Prior Phase 1 Evaluation)
- The earlier single-model seed-17 `raw_rot5` ResNet-18 (`Adam lr=1e-4`, constant LR; [resnet18_frozen_winner.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/checkpoints/resnet18_frozen_winner.pth)) scored **`936/960 = 97.50%`** on validation (reproduced in Stage 13) and **`936/960 = 97.50%`** (Wilson `[96.31%, 98.31%]`, Macro-F1 `98.20%`, BalAcc `98.31%`, Mod `9/9 = 100.00%`) on the same historical internal test split ([final_accuracy_evaluation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/evaluation/final_accuracy_evaluation_report.md)).
- The Phase 1 three-seed (`17, 42, 2026`) single-model test summary was **`2,781/2,880 = 96.56% ± 1.20%`** (Macro-F1 `96.58% ± 1.97%`, Mod recall `26/27 = 96.30% ± 6.42%`; [final_test_aggregates.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/evaluation/final_test_aggregates.csv)).
- **These Phase 1 figures are historical context only.** `97.50%` (one `Adam`-trained model) and `99.58%` / `99.06%` (a three-seed `AdamW + cosine` soft-voting ensemble) are neither the same model nor the same evaluation.

### Fact 4 — Verified Application & Branch Status
Directly verified via `git branch -v`, `git worktree list`, and `src/inference/pipeline.py` inspection (never assumed):
1. **`main` (`4bcbcb6`, `C:/SHARAN PROJECTS/BRAINSCOPE-XAI`):** Still uses legacy [resnet18_baseline.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/checkpoints/resnet18_baseline.pth) (along with `resnet18_he.pth` and `resnet18_clahe.pth`) inside [pipeline.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/inference/pipeline.py#L23-L51). Neither Stage 11 nor Stage 15 is merged onto `main`.
2. **`stage11-selected-backend` (`ed6c9cb`, `C:/SHARAN PROJECTS/BRAINSCOPE-XAI-stage11`):** Clean worktree serving the single frozen `97.50%` checkpoint ([resnet18_frozen_winner.pth](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/checkpoints/resnet18_frozen_winner.pth)) verified in [pipeline.py](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage11/src/inference/pipeline.py#L28-L77).
3. **Stage 15 3-Checkpoint Ensemble:** **Not integrated into any live application branch.** Deploying it would require a separate reviewed engineering stage (`3×` model inference memory/compute) and explicit UI provenance disclosures.

---

## 3. Data Boundaries, Plain-Language Meaning & CLAIM 2024 Distinction

| Verified Dataset / Evaluation Constraint | Exact State | Plain-Language Implication |
|---|---|---|
| **70/15/15 Split Manifest ([splits.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/Dataset/splits/splits.csv))** | Unchanged (`SHA-256 = d11d3a62...`); `4,480 / 960 / 960` **2D image slices** | Measures slice classification within one Kaggle export; **does not** test whole-patient 3D MRI exams. |
| **Patient / Exam Identifiers** | **Unavailable (`0` patient IDs)**; `543` cross-split coarse dHash similarity flags exist | Slices from the same person could exist across splits; **do not claim medical or patient-level accuracy or patient-level CIs**. |
| **Moderate Test Support** | **`n = 9`** images out of `960` | One single test image moves Moderate recall by **`11.1` percentage points (`1/9`)** and precision shifted (`10/10 -> 9/10`). |
| **Repeated Validation & Prior Test Consultation** | Validation reused across 80+ runs; test split consulted in Phase 1 | Tuning against this validation set overfits this dataset's distribution; a high internal test score **does not prove generalization**. |
| **External Patient Cohort & Calibration Cohort** | **Neither exists** (`independent_confirmation = false`, `calibrated = false`) | Softmax percentages are raw scores, not calibrated hospital risk probabilities. Under **CLAIM 2024**, internal testing (held-out data from the development source) must not be presented as external testing (an independent external clinical dataset). |

---

## 4. Final Verdict & Preserved Artifact Links

**Final Stage 19 Conclusion:** **`best current image-level candidate, evidence limited to validation and previously consulted internal test`**

- Stage 17 Freeze Protocol & Report: [stage18_test_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage18_test_protocol.json), [stage17_freeze_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage17_freeze_report.md)
- Stage 18 One-Time Test Outputs (`960` rows): [test_predictions.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/test_predictions.csv), [run_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/run_manifest.json), [stage18_test_evaluation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/stage18_test_evaluation_report.md)
- Stage 15 Validation Predictions (`960` rows) & Report: [armA_adamw_cosine_seed_ensemble_val_predictions.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/armA_adamw_cosine_seed_ensemble_val_predictions.csv), [stage15_optimization_and_ensemble_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_optimization_and_ensemble_report.md)
- Historical Phase 1 Internal Holdout Reports: [final_accuracy_evaluation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/evaluation/final_accuracy_evaluation_report.md), [final_test_aggregates.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/evaluation/final_test_aggregates.csv)
- Stage 19 Claim Traceability Table: [stage19_claim_traceability_table.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage19_final_model_card_2026-12-07/stage19_claim_traceability_table.md)
