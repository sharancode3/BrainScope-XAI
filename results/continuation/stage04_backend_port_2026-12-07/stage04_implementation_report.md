# Stage 04 Implementation Report: Selective Backend Port

- **Date:** 2026-12-07
- **Isolated Branch & Worktree:** `stage04-backend-port` at [C:/SHARAN PROJECTS/BRAINSCOPE-XAI-stage04](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04) (branched from `main` @ `4bcbcb6`, leaving the user's `main` checkout untouched).
- **Untouched Scope Verified:** Zero edits to `frontend/*`, presentation files/PDFs, `Dataset/*`, `Dataset/splits/splits.csv`, `checkpoints/*.pth`, or historical reports under `results/audit/`, `results/evaluation/`, `results/experiments/`.

---

## 1. Before / After File Map

| File Path | Action | Before (`main` @ `4bcbcb6`) | After (`stage04-backend-port`) |
|---|---|---|---|
| `src/models/resnet.py` | **Updated** | `create_model(num_classes=4)` always initialized ImageNet `DEFAULT` weights; no `ResNet18` wrapper. | Ported `create_model(num_classes=4, pretrained=True)` + `ResNet18` wrapper so local `.pth` loads use `pretrained=False`. |
| `src/inference/input_pipeline.py` | **Added (Ported)** | Absent; `pipeline.py` resized via `cv2.resize(..., INTER_LINEAR)`. | Added deterministic `CLASS_FOLDERS`, `CLASS_NAMES`, `EVAL_TRANSFORM` (`PIL Resize((224,224))` bilinear + ImageNet normalize), `decode_grayscale`, `raw_image_to_tensor`. |
| `src/explainability/gradcam.py` | **Updated** | Permanent forward/tensor hooks in `__init__` and `.backward()`. | Ported `@torch.enable_grad()`, `torch.autograd.grad`, `try/finally hook.remove()`, optional string `target_layer`, while keeping detached `self.activations` and `self.gradients` for telemetry norms. |
| `src/inference/pipeline.py` | **Updated (Adapted)** | Loaded stale `checkpoints/resnet18_baseline.pth` (`e632bc26...`, `"94.38%"`), used `cv2.resize`, let `he`/`clahe` vote in `consensus_class`, lacked reference failure isolation, and omitted `uncalibrated_softmax` / split labels. | Loads frozen `checkpoints/resnet18_frozen_winner.pth` (`6396b6c1...`) verified against `raw_rot5_seed17/run_manifest.json` & `frozen_pipeline_config.json`; uses `raw_image_to_tensor`; keeps `he`/`clahe` strictly non-voting (`agreement.voting_enabled=False`); isolates primary failure (raises) vs optional reference failure (contained); labels `"97.50% (Val, Seed 17)"` and `"Pre-Consulted Test, Ref"`; adds `threading.Lock()`, `analysis.json`, and `score_type="uncalibrated_softmax"`. Preserves UI keys (`models.baseline`, `models.he`, `models.clahe`, `tensor_telemetry`, `execution_trace`, `preprocessing`). |
| `src/api/app.py` | **Updated (Adapted)** | Hardcoded stale `94.38%` `/api/metrics`, `glob.glob` `/api/sample-images` (exposing `test` split), unconstrained `/api/analyze-sample`, unbounded `/api/analyze`, unvalidated `/api/report/{run_id}` without lock. | Locks `/api/sample-images` & `/api/analyze-sample` to `validation` split (`403` on test paths); enforces `10 MiB`, `16 MP`, `PIL.Image.verify()`, threadpool offload; regex-guards `run_id` + `report_lock` atomic PDF writes; labels `/api/metrics` cleanly with Validation vs Pre-Consulted Test & subject-overlap disclosure; retains backward-compatible `models[]`, `models_loaded`, and safe `RUNS_DIR`-scoped `/api/open-run-folder`. |
| `src/inference/report_generator.py` | **Updated (Adapted)** | Unescaped `filename`, `"Confidence"` labels, unlabeled `"78.23% vs 95.10%"`, anatomical localization overclaim, crashed if ref errored. | Escapes dynamic text (`escape`), labels `"Uncalibrated Softmax"` & explicit split context, aligns Grad-CAM/disclaimer text with `claim_ledger.md`, and gracefully skips failed optional references. |
| `src/evaluation/verify_selected_checkpoint.py` | **Added (Ported)** | Missing. | Read-only verification against all `960` `raw_rot5_seed17/val_predictions.csv` rows. |
| `src/evaluation/test_stage04_backend_contract.py` | **Added** | Missing. | 6 targeted unit & FastAPI `TestClient` tests using strictly `validation` images. |
| `results/continuation/stage04_backend_port_2026-12-07/*` | **Added** | Missing. | Pre-edit file map (`pre_edit_file_map.md`) and Stage 04 implementation report. |

---

## 2. Frozen Contract & Checkpoint Provenance

- **Primary Checkpoint:** `checkpoints/resnet18_frozen_winner.pth`
- **SHA-256:** `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` (matches `results/experiments/raw_rot5_seed17/checkpoints/best_model.pth`).
- **Provenance Sources Checked:** `results/experiments/raw_rot5_seed17/run_manifest.json` (`seed: 17`, `best_val_accuracy: 0.975`, `best_val_macro_f1: 0.9822914017259762`, `best_val_balanced_accuracy: 0.9830246090973703`) and `results/experiments/frozen_pipeline_config.json` (`selected_candidate_code: "raw_rot5"`).
- **Exact Transform & Label Contract:**
  - Labels: `["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]` (indices `0, 1, 2, 3`).
  - Preprocessing: `cv2.imdecode(..., IMREAD_GRAYSCALE)` → `cv2.COLOR_GRAY2RGB` → `PIL` `Resize((224, 224))` bilinear → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` (no random transform at validation/inference).
- **API Compatibility Summary:** Untouched `frontend/app.js` consumers (`models.baseline`, `models.he`, `models.clahe`, `tensor_telemetry`, `execution_trace`, `/api/open-run-folder`, `models[]` in `/api/metrics`, `models_loaded` in `/api/health`) remain intact, while `selected_model`, `reference_models`, `reference_models_loaded`, `score_type: "uncalibrated_softmax"`, `voting_enabled: false`, and explicit Validation vs Pre-Consulted Test provenance are exposed cleanly.

---

## 3. Verification Checks Executed (All on Validation Rows Only)

1. **`python -m src.evaluation.verify_selected_checkpoint`** *(960 validation rows from `raw_rot5_seed17/val_predictions.csv`, zero test images loaded)*:
   - `validation_rows_compared`: `960`
   - `mismatched_predictions`: **`0`**
   - `mean_abs_probability_difference`: `4.043e-05` (`< 0.0001`)
   - `max_abs_probability_difference`: `0.003526` (`< 0.01`)
   - Result: `"matched": true` (exit code `0`).
2. **`python -m unittest src.evaluation.test_stage04_backend_contract -v`** *(6 tests, ran after all edits)*:
   - `test_01_primary_parity_against_saved_seed17_validation_predictions`: **ok** (all 4 classes checked against saved seed-17 validation rows)
   - `test_02_hook_cleanup_and_telemetry_populated`: **ok** (`len(layer._forward_hooks) == 0`, `[1, 512, 7, 7]` activation shape, positive L2 norms)
   - `test_03_missing_primary_checkpoint_fails_loudly`: **ok** (`FileNotFoundError` raised cleanly)
   - `test_04_missing_and_failing_optional_reference_is_isolated`: **ok** (missing/failing `he` isolated; primary unchanged; XML-escaped PDF report succeeds)
   - `test_05_references_never_outvote_primary`: **ok** (adversarial opposite `he`/`clahe` logits leave `agreement.consensus_class` equal to primary)
   - `test_06_fastapi_endpoints_and_validation_guardrails`: **ok** (`/api/health`, `/api/metrics`, validation-only `/api/sample-images`, `403` on test-split path in `/api/analyze-sample`, `413` on >10 MiB upload, `400` on invalid bytes, `200` on valid analyze + PDF report, `404` on invalid `run_id`)
   - Result: `Ran 6 tests in 4.859s — OK` (exit code `0`).
