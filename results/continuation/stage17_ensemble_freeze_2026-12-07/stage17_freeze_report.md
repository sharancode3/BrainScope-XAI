# STAGE 17 — Ensemble Freeze & Integrity Verification Report

**Report Date:** `2026-12-07`  
**Stage Scope:** Freeze and integrity-verify the Stage 15 validation-winning `armA_adamw_cosine` 3-seed soft-voting ensemble (`seeds 17, 42, 2026`) prior to any Stage 18 single-pass test evaluation.  
**Data Boundary Enforcement:** `test_partition_loaded = false`, `test_images_read = 0`, `previously_consulted_internal_test = true`. Zero training/fine-tuning occurred; `Dataset/splits/splits.csv`, existing checkpoints, historical reports, and presentation files remain untouched. Stage 18 has **not** been opened.

---

## 1. Frozen Candidate & Aggregation Contract

- **Candidate:** Three `resnet18` checkpoints trained in Stage 15 (`src/training/stage15_opt_benchmark.py`) with `ResNet18_Weights.IMAGENET1K_V1`, replacement linear head `nn.Linear(in_features=512, out_features=4)` (`11,178,564` parameters), `AdamW(lr=1e-4, weight_decay=0.01)`, `SequentialLR(LinearLR(0.1->1.0, 280 steps), CosineAnnealingLR(1960 steps, eta_min=1e-6))`, weighted cross-entropy (`[1.7862838915470494, 24.88888888888889, 0.5, 0.7142857142857143]`), train-only `RandomRotation(5)`, and `min_val_loss` epoch selection across seeds `[17, 42, 2026]`.
- **Ensemble Rule Confirmed (`mean of softmax probabilities`):** Equal arithmetic mean `(1/3) * (softmax(logits_17) + softmax(logits_42) + softmax(logits_2026))`, taking `argmax` across class indices `0..3` in exact order:
  - Index `0`: `Mild_Demented` (`Mild Demented`)
  - Index `1`: `Moderate_Demented` (`Moderate Demented`)
  - Index `2`: `Non_Demented` (`Non Demented`)
  - Index `3`: `Very_Mild_Demented` (`Very Mild Demented`)
- **Device-Independent Deterministic Evaluation Transform:** `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` -> `cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)` -> `PIL.Image.fromarray(rgb)` -> `transforms.Resize((224, 224))` -> `transforms.ToTensor()` -> `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` under `model.eval()` and `torch.no_grad()` (matching `stage15_opt_benchmark.py` lines 60–89). Note: `main` (`4bcbcb6`) `src/inference/pipeline.py` still serves legacy `baseline`/`he`/`clahe` configs, so this evaluation contract explicitly binds directly to the Stage 15 ResNet-18 state dicts and transform.

---

## 2. Finite Integrity Loop Results (`4 / 4 PASS`)

Recorded in [stage17_integrity_checks.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage17_integrity_checks.json):

| Loop Item | Checkpoint / Ensemble Artifact | Manifest vs. Actual SHA-256 | Model & Head Contract | Val Check (`n = 960`) | Verdict |
|---|---|---|---|---|---|
| **1. Seed 17** | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth` | Match (`acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343`) | `resnet18`, `best_epoch=8`, `fc.weight [4, 512]`, `fc.bias [4]`, strict load OK, label map match | `953/960` (`99.27%`); `0` pred mismatches vs CSV (`max_abs_diff = 1.11e-16`) | **PASS** |
| **2. Seed 42** | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth` | Match (`1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f`) | `resnet18`, `best_epoch=7`, `fc.weight [4, 512]`, `fc.bias [4]`, strict load OK, label map match | `948/960` (`98.75%`); `0` pred mismatches vs CSV (`max_abs_diff = 1.11e-16`) | **PASS** |
| **3. Seed 2026** | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth` | Match (`f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d`) | `resnet18`, `best_epoch=8`, `fc.weight [4, 512]`, `fc.bias [4]`, strict load OK, label map match | `946/960` (`98.54%`); `0` pred mismatches vs CSV (`max_abs_diff = 1.11e-16`) | **PASS** |
| **4. Saved Val Ensemble** | `results/continuation/stage15_opt_ensemble_2026-12-07/armA_adamw_cosine_seed_ensemble_val_predictions.csv` | `7ca229b986d9e7e4149884ccd417b7decb5ce2145a662409708db8c4fe2a30c1` | `1/3` arithmetic mean of saved seed softmax probs -> `argmax` | **`956/960` (`99.58%`), `4` errors**; CM `[[133,0,1,0],[0,10,0,0],[0,0,479,1],[0,0,2,334]]`; `0` mismatches vs recomputed CSV (`1.11e-16`) & live 3-ckpt pass (`7.95e-08`) | **PASS** |

---

## 3. Manifest-Only Test Split Verification (`0` Test Pixels Accessed)

- **Manifest:** `Dataset/splits/splits.csv` (`SHA-256 = d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`).
- **Row Counts Verified From CSV Metadata Only (`test_images_read = 0`):**
  - `train`: `4,480`
  - `validation`: `960` (`Mild_Demented`: `134`, `Moderate_Demented`: `10`, `Non_Demented`: `480`, `Very_Mild_Demented`: `336`)
  - `test`: `960` (`Mild_Demented`: `135`, `Moderate_Demented`: `9`, `Non_Demented`: `480`, `Very_Mild_Demented`: `336`)

---

## 4. Exact Evidence Paths

- Frozen Stage 18 Protocol: [stage18_test_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage18_test_protocol.json) (targets Stage 18 output directory `results/continuation/stage18_ensemble_test_eval_2026-12-07`; sets `previously_consulted_internal_test=true` and contains zero test predictions/metrics)
- Stage 17 Integrity Checks JSON: [stage17_integrity_checks.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage17_ensemble_freeze_2026-12-07/stage17_integrity_checks.json)
- Stage 15 Source Artifacts Read:
  - [stage15_optimization_and_ensemble_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_optimization_and_ensemble_report.md)
  - [frozen_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/frozen_protocol.json)
  - [stage15_comparison_summary.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_comparison_summary.json)
  - [stage15_per_run_metrics.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/stage15_per_run_metrics.csv)
  - [armA_adamw_cosine_seed17/run_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/run_manifest.json)
  - [armA_adamw_cosine_seed42/run_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/run_manifest.json)
  - [armA_adamw_cosine_seed2026/run_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/run_manifest.json)
  - [armA_adamw_cosine_seed_ensemble_val_predictions.csv](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage15_opt_ensemble_2026-12-07/armA_adamw_cosine_seed_ensemble_val_predictions.csv)
  - [stage15_opt_benchmark.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/training/stage15_opt_benchmark.py)

**Next Gate:** Stop at Stage 17 and wait for the user's explicit prompt before opening Stage 18.
