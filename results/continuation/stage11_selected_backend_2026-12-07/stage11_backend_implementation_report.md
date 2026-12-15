# Stage 11 — Backend Implementation Report: Selected Frozen Checkpoint Wiring

**Date:** 2026-12-07  
**Isolated Branch & Worktree:** `stage11-selected-backend` at `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage11` (branched from `main` @ `4bcbcb68c11049c3ff9f391bebe000e5a7736709`)  
**Scope Preserved:** User's `main` checkout (`c:\SHARAN PROJECTS\BRAINSCOPE-XAI`), `frontend/*`, `Dataset/splits/splits.csv`, `checkpoints/*.pth`, historical reports, and all presentation/prompt files were **not** modified. Zero training, zero threshold tuning, and zero test-split evaluation occurred.  
**Nature of Change:** Strictly **backend consistency & provenance wiring** (ensuring the app serves the existing validation-selected ResNet-18 checkpoint with matching preprocessing and honest score disclosures). This wiring change is **not** a model-training experiment or an accuracy improvement.

---

## 1. Cross-Checkout Comparison Summary (`main` vs. `stage04-backend-port` vs. `origin/phase2`)

Before making edits on `stage11-selected-backend`, the readable `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` worktree (`5` modified `src/` files + `input_pipeline.py`, `verify_selected_checkpoint.py`, `test_stage04_backend_contract.py`), `origin/phase2:results/continuation/phase2_3_baseline_20261127/frozen_baseline_contract.json`, and `main` (`4bcbcb6`) were directly compared:
- `origin/phase2` was **not** merged wholesale because it removes `main` presentation/telemetry features and breaks `/api/metrics` + `models.baseline` UI expectations.
- Inspecting `stage04-backend-port` showed three items needing tightening for Stage 11 compliance:
  1. `stage04-backend-port` computed `selected_checkpoint_sha256` inside `_load_models()` **without** enforcing SHA-256 verification against the frozen selection record **prior** to `torch.load(...)`.
  2. `stage04-backend-port` retained hardcoded fallback benchmark dictionaries (`78.23%`, `95.10%`) and parsed unhashed `results/{he,clahe}/classification_report.txt` files whose association with `checkpoints/resnet18_{he,clahe}.pth` is unverified.
  3. Primary score disclosures were tightened to match Stage 11's exact provenance phrasing (`"97.50% on the Phase 1 validation split, seed 17; image-level; exploratory"`), separating historical test results (`"previously consulted internal test result; not independent confirmation"`) and explicitly flagging `"independent_confirmation": false`.

---

## 2. Finite Parity Loop & File-by-File Before/After Behavior

| Component / File | Frozen Contract Requirement | Before (`main` @ `4bcbcb6`) | After (`stage11-selected-backend`) | Parity Status |
|---|---|---|---|---|
| **Model wrapper** (`src/models/resnet.py`) | ResNet-18 4-class head without remote ImageNet fetch when loading `.pth` | `create_model(num_classes=4)` always passed ImageNet `DEFAULT` weights; no `ResNet18` wrapper. | Adds `pretrained=True` flag (`pretrained=False` during inference `.pth` loading) + `ResNet18` wrapper. | **MATCHED** |
| **Input pipeline** (`src/inference/input_pipeline.py`) | Grayscale decode → RGB replication → `PIL` bilinear `Resize((224,224))` → `ToTensor()` → ImageNet normalize; zero inference rotation | Absent (`pipeline.py` used `cv2.resize(..., INTER_LINEAR)`). | Added deterministic `decode_grayscale`, `raw_image_to_tensor`, `EVAL_TRANSFORM`, and exact 4-class order `("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")`. | **MATCHED** |
| **Grad-CAM hooks** (`src/explainability/gradcam.py`) | Hook-safe `layer4[-1]` class attribution (`0` dangling hooks) preserving telemetry norms | Persistent forward/tensor hooks accumulated across calls. | `@torch.enable_grad()`, `torch.autograd.grad`, `try/finally hook.remove()`, retaining detached `activations`/`gradients` for L2 telemetry. | **MATCHED** |
| **Engine & checkpoint guard** (`src/inference/pipeline.py`) | Pre-load SHA-256 verification of `checkpoints/resnet18_frozen_winner.pth`; non-voting refs; exact provenance strings | Loaded `checkpoints/resnet18_baseline.pth` (`e632bc26...`), `cv2.resize`, voting ensemble `he`/`clahe`, stale `"94.38%"` strings. | `_verify_selected_checkpoint_sha256()` checks `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` **before** `torch.load`; `he`/`clahe` non-voting (`voting_enabled=False`, `independent_confirmation=False`) with unlinked hardcoded scores removed; primary labeled `"97.50% on the Phase 1 validation split, seed 17; image-level; exploratory"` + separate `"previously consulted internal test result"`. Preserves UI keys (`models.baseline`, `tensor_telemetry`, `execution_trace`, `agreement`, `preprocessing`). | **MATCHED** |
| **API contract** (`src/api/app.py`) | Validation-only sample routes, upload limits, compatible `/api/health` & `/api/metrics`, honest provenance | Hardcoded `0.9438`/`0.7823`/`0.9510` in `/api/metrics`; unrestricted `splits.csv` test paths in `/api/sample-images`. | Keeps `models[]` & `models_loaded`; removes hardcoded unlinked `he`/`clahe` scores (`accuracy: None`, `macro_f1: None`); exposes exact selected validation split label & separate historical test note; enforces `10 MiB` / `16 MP` / `Image.verify()` / `403` on test-split sample paths & safe `/api/open-run-folder`. | **MATCHED** |
| **PDF report** (`src/inference/report_generator.py`) | Escaped dynamic text, uncalibrated softmax disclaimer, reference failure safety | Unescaped filenames, `"Confidence"`, `"78.23% vs 95.10%"`, anatomical claims. | XML-escaped fields, `"Uncalibrated Softmax (Not Calibrated Confidence or Diagnosis)"`, explicit split disclosures, graceful handling of failed refs. | **MATCHED** |
| **Verification checks** (`verify_selected_checkpoint.py`, `test_stage11_backend_contract.py`) | SHA-256 + 960-row parity + API/hook/SHA-failure contract suite | Missing. | Added SHA-256 check into `verify_selected_checkpoint.py` and 6-test Stage 11 contract suite. | **MATCHED** |

---

## 3. Verified Diff & Preserved Checkpoint Provenance (`stage11-selected-backend` vs. `main`)

`git diff --stat` against `main` (`4bcbcb6`):
- `src/api/app.py`: `415` lines changed (`815` insertions / `755` deletions across the 5 modified tracked files total)
- `src/explainability/gradcam.py`: `79` lines changed
- `src/inference/pipeline.py`: `723` lines changed
- `src/inference/report_generator.py`: `322` lines changed
- `src/models/resnet.py`: `31` lines changed
- New files added (`??` on `stage11-selected-backend`): `src/inference/input_pipeline.py`, `src/evaluation/verify_selected_checkpoint.py`, `src/evaluation/test_stage11_backend_contract.py`, `results/continuation/stage11_selected_backend_2026-12-07/stage11_backend_implementation_report.md`.
- **Selected Checkpoint Preserved Byte-for-Byte:** `checkpoints/resnet18_frozen_winner.pth` SHA-256 **`6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`**.

---

## 4. Executed Verification Checks (`stage11-selected-backend`)

1. **`python -m src.evaluation.verify_selected_checkpoint`** *(960 validation rows from `results/experiments/raw_rot5_seed17/val_predictions.csv`; exit code `0`):*
   - `checkpoint_sha256`: `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`
   - `validation_rows_compared`: `960`
   - `mismatched_predictions`: **`0`**
   - `mean_abs_probability_difference`: `4.043259863877631e-05`
   - `max_abs_probability_difference`: `0.0035257339477539062`
   - `matched`: **`true`**
2. **`python -m unittest src.evaluation.test_stage11_backend_contract -v`** *(`Ran 6 tests in 4.076s — OK`, exit code `0`):*
   - `test_01_primary_parity_and_score_disclosures`: `ok` (verifies exact SHA-256, 4-class order, validation probabilities across all 4 classes, exact validation disclosure string, separate previously consulted test note, and unlinked `"Unverified"` status on `he`/`clahe`)
   - `test_02_sha256_verified_before_torch_load`: `ok` (confirms `RuntimeError` raises and `torch.load` is **never called** on SHA-256 mismatch)
   - `test_03_hook_cleanup_and_telemetry_populated`: `ok` (`len(_forward_hooks) == 0`, `[1, 512, 7, 7]`, positive norms)
   - `test_04_missing_primary_and_isolated_reference_failure`: `ok` (`FileNotFoundError` when primary missing; failed `he` isolated; XML-escaped PDF report written)
   - `test_05_references_never_outvote_primary`: `ok` (`voting_enabled == False`, `independent_confirmation == False`, `consensus_class == primary`)
   - `test_06_fastapi_endpoints_and_guardrails`: `ok` (`/api/health`, `/api/metrics` exact wording + `None` for unlinked `he`/`clahe`, `403` on test path, `400` on invalid bytes, `200` on `/api/analyze` & `/api/report/{run_id}`)

---

## 5. Compatibility Notes & Stage 11 Stop State

- Untouched `frontend/*` consumers remain 100% compatible (`models.baseline`, `agreement.status/summary/consensus_class/unanimous/level`, `tensor_telemetry`, `execution_trace`, `/api/health`, `/api/metrics`, `/api/open-run-folder`).
- No UI files were modified, no new model training or threshold tuning ran, and `main` remains untouched at `4bcbcb6`. Stopping here and waiting for Stage 12.
