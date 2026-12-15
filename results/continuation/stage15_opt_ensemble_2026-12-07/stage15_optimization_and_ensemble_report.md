# Stage 15 — Optimization Arms & 3-Seed Soft-Voting Ensemble Selection Report

**Report Date:** 2026-12-07  
**Experiment Scope:** **Bounded image-level exploratory study** on fixed `train` (`4,480`) and `validation` (`960`) rows of `Dataset/splits/splits.csv` (SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`). **Zero test-split images were read, loaded, scored, or evaluated (`test_partition_loaded = false`).**  
**Stage 14 Gate Note:** Per Stage 14's report, neither Stage 13 architectural challengers (`efficientnet_b0`, `swin_t`) nor Stage 14 intensity jitter (`bcg06`) beat the retained `resnet18_raw_rot5` reference. Upon explicit user submission of Stage 15, Stage 15 tested only the two predeclared optimization arms (`Arm A: AdamW + cosine warmup`, `Arm B: label_smoothing=0.05`) and post-freeze 3-seed ensemble strictly on that stable `resnet18_raw_rot5` baseline under the Stage 15 `min val_loss` epoch-selection rule.

---

## 1. Frozen Protocol Summary (`frozen_protocol.json`)

- **Fixed Backbone & Recipe:** ImageNet-initialized `resnet18` (`ResNet18_Weights.IMAGENET1K_V1`), raw grayscale → RGB (`PIL`) → `Resize((224,224))`, training-only `RandomRotation(5)` (validation strictly deterministic/unaugmented), `batch_size=16`, `max_epochs=8`, `patience=5`, train-only inverse-frequency class weights `[1.7863, 24.8889, 0.5000, 0.7143]`, seeds `[17, 42, 2026]`.
- **Predeclared Epoch-Selection Rule:** Every checkpoint saved and scored at the **minimum validation loss (`val_loss`)** epoch (`not` post-hoc `max Macro-F1`).
- **Hardware & Environment:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4.0 GB`), `Python 3.10.11`, `torch 2.6.0+cu124`, `cudnn.deterministic = True`, `cudnn.benchmark = False`.
- **Single-Factor Arms Executed:**
  1. `ctrl_valloss`: `Adam(lr=1e-4, weight_decay=0.0)`, `label_smoothing=0.0`, no scheduler (matched `min val_loss` baseline).
  2. `armA_adamw_cosine`: `AdamW(lr=1e-4, weight_decay=0.01)` + 1-epoch linear warmup (`280` steps, `0.1×→1.0×`) + 7-epoch cosine decay (`1960` steps, `eta_min=1e-6`), `label_smoothing=0.0`.
  3. `armB_ls005`: `Adam(lr=1e-4, weight_decay=0.0)`, constant LR, `CrossEntropyLoss(weight=w, label_smoothing=0.05)`.

---

## 2. Single-Model Arm Comparison (`n = 960` Validation Images / Seed, `min val_loss` Rule)

### A. Cross-Seed Aggregate Means & Selection Verdict

| Arm | Val Loss *(Mean ± SD)* | Val Accuracy *(Mean ± SD)* | Val BalAcc *(Mean ± SD)* | Val Macro-F1 *(Mean ± SD)* | Uncal. NLL *(Mean)* | Uncal. Brier *(Mean)* | Mod Recall `n=10` | Single-Model Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`ctrl_valloss`** *(Adam, constant)* | `0.0757 ± 0.0263` | `96.77% ± 1.35 pp` | `97.63% ± 1.11 pp` | `96.13% ± 3.53 pp` | `0.0891` | `0.0483` | `10/10` all 3 | Control Comparator |
| **`armA_adamw_cosine`** *(AdamW + Warmup + Cosine)* | **`0.0407 ± 0.0106`** | **`98.85% ± 0.38 pp`** | **`99.07% ± 0.29 pp`** | **`98.74% ± 0.91 pp`** | **`0.0422`** | **`0.0195`** | **`10/10` all 3** | **PROMOTED (Exploratory Single-Model Winner)** |
| **`armB_ls005`** *(Weighted Loss + LS 0.05)* | `0.9673 ± 0.0122` | `94.13% ± 1.01 pp` | `96.34% ± 0.73 pp` | `80.80% ± 0.69 pp` | `0.5208` | `0.2821` | `10/10` all 3 | **REJECTED** *(Moderate F1 collapse to `0.33–0.36`)* |

- **Why `armA_adamw_cosine` Passed Single-Model Selection:** Improved `val_macro_f1` on all 3 seeds over `ctrl_valloss` (**`+1.22 pp`** Seed 17, **`+0.96 pp`** Seed 42, **`+5.66 pp`** Seed 2026) — and also outperformed Stage 13's `max_F1`-selected control across all 3 seeds (`+1.21 pp`, `+0.96 pp`, `+1.06 pp`) — while halving validation loss (`0.0757 → 0.0407`), keeping `10/10` Moderate recall on all seeds, and breaching `0` class guardrails (`0` failure reasons). *(Note transparently: on Seed 2026, `armA` had 1 `Mild → Moderate` false positive, giving Moderate precision `10/11 = 90.91%`, F1 `95.24%`, still `+11.90 pp` higher than `ctrl_valloss` Seed 2026 Moderate F1 `83.33%`.)*
- **Why `armB_ls005` Failed:** Multiplying inverse-frequency `24.89×` Moderate weight onto `0.05` smooth label targets heavily over-penalized non-Moderate negatives, triggering `12–40` false-positive `Moderate` predictions per seed (`Moderate precision = 20.0%–22.2%`, Macro-F1 `-17.63 pp` / `-17.87 pp` / `-10.49 pp`).

### B. Per-Run Metrics, Denominators, & Raw Confusion Matrices (`[Mild, Mod, Non, VeryMild]`)

| Run ID | Ep *(min loss)* | Val Loss | Val Acc `(k/960)` | Val BalAcc | Val Macro-F1 | Mild Rec `n=134` | Mod Rec `n=10` *(Prec)* | Non Rec `n=480` | VeryMild Rec `n=336` | Confusion Matrix & Checkpoint SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl_valloss_seed17` | 7 | `0.0569` | `97.50%` (`936/960`) | `98.30%` | `98.23%` | `98.51%` (`132`) | `100%` (`10/10`) | `97.08%` (`466`) | `97.62%` (`328`) | `[[132,0,0,2],[0,10,0,0],[1,0,466,13],[1,0,7,328]]` (`6396b6c190af...`) |
| `ctrl_valloss_seed42` | 8 | `0.0644` | `97.60%` (`937/960`) | `98.24%` | `98.10%` | `98.51%` (`132`) | `100%` (`10/10`) | `98.33%` (`472`) | `96.13%` (`323`) | `[[132,0,0,2],[0,10,0,0],[2,0,472,6],[3,0,10,323]]` (`806b1e01796c...`) |
| `ctrl_valloss_seed2026` | 7 | `0.1058` | `95.21%` (`914/960`) | `96.35%` | `92.06%` | `97.76%` (`131`) | `100%` (`10/14`) | `98.96%` (`475`) | `88.69%` (`298`) | `[[131,0,3,0],[0,10,0,0],[2,0,475,3],[10,4,24,298]]` (`1395ab955c37...`) |
| `armA_adamw_cosine_seed17` | 8 | `0.0289` | `99.27%` (`953/960`) | `99.32%` | `99.44%` | `98.51%` (`132`) | `100%` (`10/10`) | `99.38%` (`477`) | `99.40%` (`334`) | `[[132,0,2,0],[0,10,0,0],[0,0,477,3],[0,0,2,334]]` (`acc928d2c604...`) |
| `armA_adamw_cosine_seed42` | 7 | `0.0495` | `98.75%` (`948/960`) | `99.13%` | `99.06%` | `99.25%` (`133`) | `100%` (`10/10`) | `98.75%` (`474`) | `98.51%` (`331`) | `[[133,0,1,0],[0,10,0,0],[1,0,474,5],[1,0,4,331]]` (`1d21e2a46ed9...`) |
| `armA_adamw_cosine_seed2026` | 8 | `0.0438` | `98.54%` (`946/960`) | `98.76%` | `97.71%` | `97.76%` (`131`) | `100%` (`10/11`) | `98.75%` (`474`) | `98.51%` (`331`) | `[[131,1,1,1],[0,10,0,0],[1,0,474,5],[0,0,5,331]]` (`f1400738c605...`) |
| `armB_ls005_seed17` | 6 | `0.9740` | `94.38%` (`906/960`) | `95.78%` | `80.60%` | `96.27%` (`129`) | `100%` (`10/50`) | `96.67%` (`464`) | `90.18%` (`303`) | `[[129,3,1,1],[0,10,0,0],[1,12,464,3],[1,25,7,303]]` (`8d6e218dac17...`) |
| `armB_ls005_seed42` | 8 | `0.9746` | `93.02%` (`893/960`) | `96.06%` | `80.23%` | `97.76%` (`131`) | `100%` (`10/50`) | `87.08%` (`418`) | `99.40%` (`334`) | `[[131,0,0,3],[0,10,0,0],[1,38,418,23],[0,2,0,334]]` (`da4384c0f848...`) |
| `armB_ls005_seed2026` | 7 | `0.9533` | `95.00%` (`912/960`) | `97.16%` | `81.57%` | `99.25%` (`133`) | `100%` (`10/45`) | `92.08%` (`442`) | `97.32%` (`327`) | `[[133,1,0,0],[0,10,0,0],[11,25,442,2],[0,9,0,327]]` (`78513e75c935...`) |

---

## 3. Post-Freeze 3-Seed Soft-Voting Ensemble (`armA_adamw_cosine`, Seeds `17, 42, 2026`)

Evaluated **once** after single-model selection froze on `armA_adamw_cosine`, averaging saved validation probabilities (`1/3 * (p17 + p42 + p2026)`) on the same `n = 960` validation rows with zero retraining or weight adjustment (logit-average reference also identical in predictions):

- **Best Single Seed (`armA_adamw_cosine_seed17`):** `953/960 = 99.27%` Acc, `99.32%` BalAcc, `99.44%` Macro-F1 (`NLL = 0.0299`, `Brier = 0.0128`).
- **3-Seed Soft-Voting Ensemble (`armA_adamw_cosine` prob avg):**
  - **Val Accuracy:** **`99.58%`** (`956 / 960` — `4` errors) | **Val BalAcc:** **`99.61%`** | **Val Macro-F1:** **`99.69%`** (`+0.25 pp` vs best single seed)
  - **Uncalibrated NLL / Brier:** `0.0358` / `0.0137` (`logit_avg` reference: `0.0255` / `0.0105`)
  - **Per-Class Precision / Recall / F1 (`n = 134, 10, 480, 336`):**
    - `Mild_Demented`: `P = 100.0% (133/133)`, `R = 99.25% (133/134)`, `F1 = 99.63%`
    - `Moderate_Demented`: `P = 100.0% (10/10)`, `R = 100.0% (10/10)`, `F1 = 100.0%`
    - `Non_Demented`: `P = 99.38% (479/482)`, `R = 99.79% (479/480)`, `F1 = 99.58%`
    - `Very_Mild_Demented`: `P = 99.70% (334/335)`, `R = 99.40% (334/336)`, `F1 = 99.55%`
  - **Raw Confusion Matrix:** `[[133, 0, 1, 0], [0, 10, 0, 0], [0, 0, 479, 1], [0, 0, 2, 334]]`
- **Ensemble Promotion Decision:** **`PROMOTED (EXPLORATORY CANDIDATE FOR STAGE 16 REVIEW ONLY)`** — strictly improved Macro-F1 (`+0.25 pp`), accuracy (`+0.31 pp`), and balanced accuracy (`+0.29 pp`) over the best single seed with zero class regression (`10/10` Moderate).

---

## 4. Mandatory Exploratory & Governance Disclaimers

1. **Reused Validation Split Caution:** The `960`-image Kaggle validation set has now guided 80+ training runs across Phase 1, Phase 2, Stage 13, Stage 14, and Stage 15. `98.85%` (single-seed mean) and `99.58%` (3-seed ensemble) are **strictly exploratory image-level validation results** and may reflect validation-split adaptation alongside optimization stability.
2. **No Independent Confirmation, Calibration, or Test Access:** Agreement across 3 seeds of the same `resnet18` model on the same `4,480` training images does **not** constitute independent confirmation (`independent_confirmation = false`). Scores remain **`uncalibrated softmax`** (`calibrated = false`, no threshold tuned). Zero test-split images were accessed, and `checkpoints/resnet18_frozen_winner.pth` was preserved untouched.
3. **Stop Here:** Do not open Stage 16 automatically; wait for user review and Stage 16 instruction.

---

## 5. Saved Stage 15 Artifacts

- Selection Report: [stage15_optimization_and_ensemble_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_optimization_and_ensemble_report.md)
- Frozen Protocol & Summary: [frozen_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/frozen_protocol.json), [stage15_comparison_summary.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_comparison_summary.json), [stage15_per_run_metrics.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_per_run_metrics.csv)
- Ensemble Validation Predictions (`n = 960`): [armA_adamw_cosine_seed_ensemble_val_predictions.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/armA_adamw_cosine_seed_ensemble_val_predictions.csv)
- Training Script: [stage15_opt_benchmark.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/training/stage15_opt_benchmark.py)
- 9 Immutable Run Directories: `results/continuation/stage15_opt_ensemble_2026-12-07/runs/{ctrl_valloss,armA_adamw_cosine,armB_ls005}_seed{17,42,2026}/`
