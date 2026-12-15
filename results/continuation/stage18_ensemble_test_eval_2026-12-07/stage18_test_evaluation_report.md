# STAGE 18 — Frozen Ensemble One-Time Evaluation Report (Previously Consulted Internal Test Set)

**Report Date:** `2026-12-07`  
**Evaluation Classification:** **Previously consulted internal test-set performance** (`test_partition_loaded = true`, `training_performed = false`, `model_selection_performed = false`, `previously_consulted_internal_test = true`, `independent_confirmation = false`, `calibrated = false`).  
**Scope Boundary:** This single-pass run evaluates the frozen Stage 15 `armA_adamw_cosine` 3-seed softmax-probability ensemble on the `960` `split == 'test'` 2D JPEG slices of `Dataset/splits/splits.csv`. Because this internal test split was already consulted in earlier Phase 1 work and carries zero patient/exam identifiers, these metrics **do not** establish untouched testing, external clinical generalization, clinical diagnostic performance, or patient-level accuracy. The ensemble was **not** integrated into the live application (`main` and `stage11-selected-backend` remain untouched).

---

## 1. Pre-Evaluation Protocol & Integrity Checks (Verified Prior to Image Reads)

- **Stage 17 Frozen Protocol:** [stage18_test_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage18_test_protocol.json) (`SHA-256 = 5b4232bdba8bf5dd4f0d207c2f7a9628a058a4c515cae904fce22c99cdd892bb`)
- **Split Manifest:** [splits.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/Dataset/splits/splits.csv) (`SHA-256 = d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`)
- **Verified Checkpoints (`mean of softmax probabilities`, no seed selection or alternative averaging):**
  - Seed `17` (`best_epoch = 8`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth` (`SHA-256 = acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343`)
  - Seed `42` (`best_epoch = 7`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth` (`SHA-256 = 1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f`)
  - Seed `2026` (`best_epoch = 8`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth` (`SHA-256 = f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d`)
- **Test Path List Checks (`960 / 960`):** All `960` paths unique, existing on disk, readable via OpenCV grayscale decode (`0` failures/exclusions), zero overlap with `train` (`4,480`) or `validation` (`960`), class supports exactly `[Mild Demented: 135, Moderate Demented: 9, Non Demented: 480, Very Mild Demented: 336]`, `test_path_list_sha256 = b63c808725d35593aca68c80aeabba87b6ae266a216d211b8bf3698a32e65576`.
- **Frozen Deterministic Transform:** `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` -> `cv2.cvtColor(..., cv2.COLOR_GRAY2RGB)` -> `PIL.Image.fromarray` -> `transforms.Resize((224, 224))` -> `transforms.ToTensor()` -> `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` under `model.eval()`, `torch.no_grad()`, zero training/TTA/calibration/thresholding.

---

## 2. Previously Consulted Internal Test-Set Results (`n = 960` Image Slices)

### A. Overall Metrics (Image-Level Slices Only; No Patient-Level CIs)

| Metric | Exact Result (`k/n` & Value) | Notes / Boundaries |
|---|---:|---|
| **Overall Accuracy** | **`951/960` (`99.06%`)** | `9` misclassified images out of `960` |
| **Two-Sided 95% Wilson CI (Image-Level)** | **`[98.23%, 99.51%]`** | `0.982279..0.995060`; **no patient-level CI** (patient IDs unavailable) |
| **Balanced Accuracy** | **`99.06%`** (`0.990650`) | Equal class weight across all 4 classes |
| **Macro-F1** | **`97.80%`** (`0.977973`) | Weighted-F1: **`99.06%`** (`0.990650`) |
| **Uncalibrated Softmax NLL** | **`0.0406`** (`0.040574`) | Raw averaged softmax only (`calibrated = false`; **not** calibrated confidence) |
| **Uncalibrated Multiclass Brier** | **`0.0162`** (`0.016153`) | Raw averaged softmax probability score |

### B. Raw `4 × 4` Confusion Matrix (`rows = actual`, `cols = predicted`)

Label order: `[Mild Demented (0), Moderate Demented (1), Non Demented (2), Very Mild Demented (3)]`:

```text
                       Predicted
                 Mild   Mod   Non   VeryMild
Actual Mild     [ 132,   1,    2,      0 ]   (n = 135)
Actual Mod      [   0,   9,    0,      0 ]   (n = 9)
Actual Non      [   2,   0,  477,      1 ]   (n = 480)
Actual VeryMild [   1,   0,    2,    333 ]   (n = 336)
```

### C. Per-Class Precision, Recall, F1, and Exact Support (`k/n`)

| Class | Actual Support (`n`) | TP (`k`) | Precision (`k/pred`, `%`) | Recall (`k/n`, `%`) | F1 | Critical Sample-Size Note |
|---|---:|---:|---:|---:|---:|---|
| **Mild Demented (`0`)** | `135` | `132` | `132/135` (`97.78%`) | `132/135` (`97.78%`) | `97.78%` | `1` false Moderate, `2` false Non |
| **Moderate Demented (`1`)** | **`9`** | **`9`** | **`9/10` (`90.00%`)** | **`9/9` (`100.00%`)** | **`94.74%`** | **Only `9` Moderate test images exist: each changed prediction moves Moderate recall by `11.1` percentage points (`1/9`). `1` Mild slice was predicted Moderate (`9/10` prec).** |
| **Non Demented (`2`)** | `480` | `477` | `477/481` (`99.17%`) | `477/480` (`99.38%`) | `99.27%` | `2` false Mild, `1` false VeryMild |
| **Very Mild Demented (`3`)** | `336` | `333` | `333/334` (`99.70%`) | `333/336` (`99.11%`) | `99.40%` | `1` false Mild, `2` false Non |

---

## 3. Governance & Evidence Paths

- **Anti-Selection Compliance:** Test metrics were **not** used or compared to pick between seeds, averaging methods, thresholds, preprocessing, or augmentations.
- **No App Integration:** Neither `main` (`4bcbcb6`) nor `stage11-selected-backend` (`ed6c9cb`) was modified to deploy this ensemble automatically.
- **Immutable Stage 18 Artifacts:**
  - Evaluation Script: [stage18_frozen_ensemble_test_eval.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/evaluation/stage18_frozen_ensemble_test_eval.py)
  - Run Manifest: [run_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/run_manifest.json)
  - Per-Image Test Predictions (`960` rows): [test_predictions.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/test_predictions.csv) (`SHA-256 = 0225be89654896da3328b1c636ac52b93ce157216aaada7db527a3eb59904717`)
  - Evaluation Report: [stage18_test_evaluation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage18_ensemble_test_eval_2026-12-07/stage18_test_evaluation_report.md)
