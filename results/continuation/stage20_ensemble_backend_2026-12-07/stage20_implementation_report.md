# STAGE 20 — Isolated Ensemble Backend Candidate Implementation Report

**Report Date:** `2026-12-07`  
**Isolated Branch:** `stage20-ensemble-backend` (created cleanly from untouched `main` commit `4bcbcb6`)  
**Worktree Path:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage20`  
**Governance Status:** Candidate branch only — **not merged** into `main` or `stage11-selected-backend`, **not pushed**, **not launched**, and `main` (`4bcbcb6`), untracked presentations, reports, scripts, and run artifacts remain untouched.

---

## 1. Branch Base, Comparison & Changed Files

Compared against `main` (`4bcbcb6`, which serves legacy `checkpoints/resnet18_baseline.pth` with OpenCV resize) and `stage11-selected-backend` (`ed6c9cb`, which serves single-checkpoint `checkpoints/resnet18_frozen_winner.pth`), `stage20-ensemble-backend` preserves `frontend/` (`index.html`, `app.js`, `styles.css`) and `main`'s tensor telemetry log contract (`live_tensor_stream.log`) untouched while updating `8` backend/test files plus this report (`9` files total):

1. `src/models/resnet.py` — Added `pretrained=False` option + `ResNet18` wrapper for local state-dict loading without ImageNet redownload.
2. `src/explainability/gradcam.py` — Adopted hook-safe Layer-4 `GradCAM` with `finally: hook.remove()` (zero dangling hooks) and optional explicit `target_class`.
3. `src/inference/input_pipeline.py` — Matched deterministic Stage 15/17/18 transform and verified label order `("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")`.
4. `src/inference/pipeline.py` — Implemented fail-closed Stage 15 `armA_adamw_cosine` 3-seed verified ensemble engine + isolated non-voting `he`/`clahe` references + telemetry log emission.
5. `src/api/app.py` — Updated `/api/health`, `/api/metrics`, `/api/analyze`, `/api/analyze-sample`, and `/api/report/{run_id}` with ensemble provenance fields, upload/validation guardrails, and HTTP `503` fail-closed guards.
6. `src/inference/report_generator.py` — Updated PDF export wording and chart labels to describe uncalibrated 3-seed mean softmax probabilities cleanly with XML filename escaping.
7. `src/evaluation/verify_stage20_ensemble.py` — Full `960`-image validation-split parity verification script.
8. `src/evaluation/test_stage20_ensemble_contract.py` — Contract tests covering validation parity, fail-closed SHA-256/missing/load errors, non-voting references, hook cleanup, telemetry, PDF safety, and FastAPI endpoints.
9. `results/continuation/stage20_ensemble_backend_2026-12-07/stage20_implementation_report.md` — This implementation report.

*(Worktree-local runtime assets staged read-only inside `BRAINSCOPE-XAI-stage20` without altering `main` or committing binary weights: Stage 15 `armA_adamw_cosine_seed{17,42,2026}` checkpoints/manifests/val CSVs, Stage 15 ensemble validation CSV, Stage 17 `stage18_test_protocol.json`, and Stage 18 `run_manifest.json`.)*

---

## 2. Verified Checkpoint Hashes, Deterministic Transform & Ensemble Formula

- **Exact Three Stage 15 Checkpoints (Verified Before `torch.load`; No 4th Vote):**
  - Seed `17` (`best_epoch = 8`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth` -> `SHA-256 = acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343`
  - Seed `42` (`best_epoch = 7`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth` -> `SHA-256 = 1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f`
  - Seed `2026` (`best_epoch = 8`): `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth` -> `SHA-256 = f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d`
- **Fail-Closed Verification Rule:** `_verify_ensemble_checkpoints()` checks protocol alignment (if `stage18_test_protocol.json` is present), path containment inside `ROOT`, file existence, and all three SHA-256 hashes **before** calling `torch.load`. Any SHA-256 mismatch, missing checkpoint, invalid head shape (`fc.weight [4, 512]`, `fc.bias [4]`), or partial load failure raises immediately, clears any partial model dictionary, sets `ensemble_loaded = False`, and fails `/api/analyze` and `/api/analyze-sample` with HTTP `503` rather than falling back to one model.
- **Deterministic Input Transform:** `cv2.imdecode(..., cv2.IMREAD_GRAYSCALE)` -> `cv2.cvtColor(..., cv2.COLOR_GRAY2RGB)` -> `PIL.Image.fromarray` -> `transforms.Resize((224, 224))` -> `transforms.ToTensor()` -> `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.
- **Ensemble Formula & Label Order (`mean_softmax_probabilities`):**
  `p_ens(x) = (1/3) * (softmax(f_17(x)) + softmax(f_42(x)) + softmax(f_2026(x)))`; top class `argmax(p_ens)` in exact order `["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]`.

---

## 3. API, Telemetry & Frontend UI Compatibility + Provenance Fields

- **Frontend/UI & Telemetry Preserved (`frontend/` unchanged):** Responses retain `models.{baseline, he, clahe}`, `agreement.{status, level, consensus_class, summary, predictions_by_model, unanimous}`, `preprocessing.{original, he, clahe}`, `execution_trace`, `tensor_telemetry`, and `live_tensor_stream.log` (`START_TENSOR_MONITOR.bat`). `he` and `clahe` remain non-voting (`voting_enabled = false`, `/api/metrics` benchmark `accuracy: null`).
- **Explicit Provenance Fields Exposed (`/api/metrics`, `/api/analyze`, `/api/analyze-sample`, `analysis.json`):**
  - `"ensemble": true`, `"ensemble_method": "mean_softmax_probabilities"`, `"ensemble_seeds": [17, 42, 2026]`
  - `"checkpoint_hashes"` / `"checkpoint_sha256s"` mapping `"17"`, `"42"`, `"2026"` to their exact full SHA-256 hex digests
  - `"validation_result": "99.58% (956/960), Phase 1 validation, repeatedly used, exploratory"`
  - `"internal_test_label": "previously consulted internal test set"` and `"internal_test_result": "99.06% (951/960), previously consulted internal test set ..."`
  - `"calibrated": false`, `"score_type": "uncalibrated_softmax"`, `"score_label": "uncalibrated"` (no `"diagnostic confidence"` renaming)
  - `"external_clinical_validation": false`, `"independent_confirmation": false`

---

## 4. Verification Performed

- **Validation Ensemble Parity (`verify_stage20_ensemble.py`, `n = 960` validation rows, zero test images):**
  - Confirmed `956/960` (`99.58%`) exact ensemble predictions with **`0` prediction mismatches** against `armA_adamw_cosine_seed_ensemble_val_predictions.csv` (`max_prob_abs_diff = 0.001022`, `mean_prob_abs_diff = 2.553e-05` between `B=1` app inference and `B=16` archived batch run).
- **Contract & Fail-Closed Tests (`test_stage20_ensemble_contract.py`, `6/6` tests):**
  - Verified 4-class validation sample parity, explicit provenance & uncalibrated fields, SHA-256 failure blocking `torch.load` (`mock_load.assert_not_called()`), missing/corrupt 3rd seed raising cleanly without single-model fallback, runtime HTTP `503` when an ensemble seed is removed, zero dangling Grad-CAM forward hooks, `live_tensor_stream.log` telemetry emission, non-voting HE/CLAHE isolation, and sanitized PDF generation.
