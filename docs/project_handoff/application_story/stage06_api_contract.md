# Stage 06 API Contract & Persistence Mapping

**Inspected Branch / Worktree:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-app` (`phase3-storytelling-ui` based on `ae476db955202909c7187be458c9f71bb38cef3e`)  
**Primary Sources Verified:** `src/api/app.py`, `src/inference/pipeline.py`, `src/inference/input_pipeline.py`, `src/inference/report_generator.py`, `run_app.py`, `start_brainx.ps1`, `START_BRAINX.bat`

---

## 1. Analysis Endpoint & Input Contract

- **Route & Method:** `POST /api/analyze` (`src/api/app.py:297-340`), `multipart/form-data`.
- **Upload Field Name:** `file` (`UploadFile = File(...)`).
- **Accepted Format & Scope:** Single **2D image slice** only (`PNG`, `JPG`, `JPEG`; extensions `.png`, `.jpg`, `.jpeg`; PIL `image.format in ("PNG", "JPEG")`).
  - DICOM, NIfTI, 3D volumes, multi-series studies, orientation conversion, and metadata stripping are **not** supported by the backend or browser pipeline.
- **Server-Side Validation Bounds:**
  - Minimum bytes: `< 100` bytes -> HTTP `400` (`"Cannot read image: empty, unsupported or corrupted file."`).
  - Maximum bytes: `MAX_BYTES = 10 * 1024 * 1024` (`10 MiB`) -> HTTP `413` (`"Image exceeds the 10 MiB upload limit."`).
  - Maximum pixels: `MAX_PIXELS = 16_000_000` (`16 MP`) or `Image.DecompressionBombError` -> HTTP `413` (`"Image exceeds the 16 megapixel limit."`).
  - Image decode (`Image.verify()`, `Image.load()`, `cv2.imdecode(..., cv2.IMREAD_GRAYSCALE)`): invalid/corrupt files return HTTP `400`.
- **Server Preprocessing (Fixed; Frontend Does Not Normalize or Alter Pixels):**
  - OpenCV grayscale decode -> `cv2.COLOR_GRAY2RGB` -> `PIL.Image.fromarray` -> `transforms.Resize((224, 224))` -> `ToTensor()` -> ImageNet normalization (`src/inference/input_pipeline.py`).

## 2. Health & Fail-Closed Behavior

- **Route & Method:** `GET /api/health` (`src/api/app.py:89-114`).
- **Readiness Fields:** `engine_ready` (bool), `ensemble_loaded` (bool), `status` (`"healthy"` when `ens_ok` else `"ensemble_unavailable"`), `ensemble_seeds` (`[17, 42, 2026]`), `ensemble_method` (`"mean_softmax_probabilities"`), `checkpoint_hashes` (dict when ready), `ensemble_error` (str | null), `device` (str), `reference_models_loaded`, `reference_errors`, `calibrated` (`false`), `score_type` (`"uncalibrated_softmax"`).
- **Checkpoint / Ensemble Missing or Corrupted:**
  - On startup (`app.py:57-68`), `MRIAnalysisEngine.get_instance()` checks protocol alignment, repository-root containment, file presence, and SHA-256 digests (`acc928d2...`, `1d21e2a4...`, `f1400738...`) before `torch.load`; missing or mismatched checkpoints abort startup (`startup_event` re-raises) and prevent unverified single-model fallback.
  - Note: in this isolated worktree, the three `.pth` files under `results/continuation/stage15_opt_ensemble_2026-12-07/` are not committed to Git (`False` on disk).
  - If the server is reachable with `!engine_ready` or an incomplete ensemble (`app.py:71-86`), `POST /api/analyze` returns **HTTP `503`** JSON `{"detail": "...Single-model fallback is prohibited."}`.

## 3. Prediction Response Mapping (`POST /api/analyze`)

- **Top-Level Fields (`pipeline.py:672-701`):**
  - Identifiers & metadata: `run_id` (`run_<epoch>_<12hex>`), `timestamp`, `filename` (`Path(filename).name`), `image_dimensions` (`"{w}x{h}"`), `latency_ms`, `device`.
  - Verified class order (`class_names`): `["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]`.
  - Provenance flags: `ensemble: true`, `ensemble_method: "mean_softmax_probabilities"`, `ensemble_seeds: [17, 42, 2026]`, `checkpoint_hashes`, `calibrated: false`, `score_type: "uncalibrated_softmax"`, `score_label: "uncalibrated"`, `external_clinical_validation: false`, `independent_confirmation: false`.
  - Primary model container: `primary_model_key: "baseline"`, `selected_model`, and `models.baseline` (same primary ensemble entry; frontend adapts `"baseline"` presentation label to **"Stage 15 3-Seed ResNet-18 Ensemble"** without modifying the backend key).
  - Fields inside `models.baseline`:
    - `predicted_class`: argmax label in `class_names`.
    - `confidence`: top averaged softmax probability scalar `[0.0, 1.0]` (rounded 4 decimals; **uncalibrated**).
    - `confidence_pct`: already scaled percent `[0.0, 100.0]` (`round(conf * 100, 2)`).
    - `probabilities`: dict mapping exact `class_names` in index order to `round(prob, 6)` values in `[0.0, 1.0]`.
    - `visualizations` (`original_b64`, `preprocessed_b64`, `heatmap_b64`, `overlay_b64`): deferred to Stage 07 (`Grad-CAM Comparison`).
    - `benchmark_acc` / `benchmark_macro_f1`: aggregate validation strings (excluded from Stage 06 per-image display; live exclusively in **Final results**).
  - Secondary non-voting reference containers: `models.he`, `models.clahe` (`role: "reference_non_voting"`, optional `error` string if checkpoint unavailable). Excluded from primary prediction; shown only if user opens an optional **"Research comparison (non-voting archived references)"** disclosure.
  - Legacy fields intentionally unused / retired by Stage 06 UI:
    - `agreement` (never treated as voting/consensus),
    - `GET /api/sample-images` & `POST /api/analyze-sample` (retired from doctor-facing upload workflow; start empty with no preselected validation slice),
    - `POST /api/open-run-folder` (Windows `os.startfile` debug control removed; local server paths never exposed),
    - `GET /api/report/{run_id}` (CTA omitted cleanly in Stage 06 — inspecting `src/inference/report_generator.py` and a generated synthetic fixture PDF confirmed Page 1 `benchmark_acc`/`benchmark_macro_f1` and Page 2 line 248 hardcode `"Phase 1 validation"` for Stage 15 `99.58%` and mix aggregate benchmark columns into per-image reports; server-side report wording requires a separately scoped backend change).

## 4. Persistence, History Limits, Deletion, CORS & Launch

- **On-Disk Persistence (`pipeline.py:483-485, 703-714`):** Each completed `analyze()` run creates `results/app_runs/{run_id}/` containing `original_raw.png`, `prep_*.png`, `heatmap_*.png`, `overlay_*.png`, `analysis.json`, and appends telemetry to `results/app_runs/live_tensor_stream.log` (`/results/app_runs` statically mounted).
- **In-Memory History (`app.py:51, 260-268, 381-383`):** Bounded server `deque(maxlen=25)` in process RAM.
- **Deletion Capability:** **None** (`0` `DELETE` routes). Frontend reset/clear clears only browser preview, DOM state, and aborts any in-flight HTTP request; previously completed server artifacts remain on disk in `results/app_runs/` unless removed locally by an operator.
- **CORS & Base URL (`app.py:41-47, 414-416`):** `CORSMiddleware` allows `allow_origins=["*"]`, and FastAPI serves `frontend/` at `/` on `http://127.0.0.1:8000`. Relative `/api/...` calls preserve single-origin deployment.
- **Supported Launch:** `.\venv\Scripts\python.exe run_app.py` (or `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --log-level info`), subject to local Stage 15 checkpoint provisioning. (`START_BRAINX.bat` still checks legacy `checkpoints/resnet18_baseline.pth` and `launcher.py`.)
