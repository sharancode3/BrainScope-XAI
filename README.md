# BrainScope-XAI: 2D Brain MRI Dementia Staging & Exploratory Grad-CAM Research Platform

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6.0+cu124-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Branch: final-main](https://img.shields.io/badge/Branch-final--main_(Stage_20_%2B_Phase_3_XAI_UI)-0969DA?style=flat-square)](docs/project_handoff/PHASE0_TO_PHASE3_PROJECT_HANDOFF.md)
[![Compliance: RSNA CLAIM 2024](https://img.shields.io/badge/Reporting-RSNA_CLAIM_2024-2EA043?style=flat-square)](https://pubs.rsna.org/doi/10.1148/ryai.240300)

> **Important Research & Clean-Clone Notice (`final-main`):**  
> This branch delivers the **Stage 20 fail-closed backend** (serving the frozen **Stage 15 3-seed ResNet-18 softmax ensemble**), the **4-destination Phase 3 interactive web UI + Explainable AI Lab (`frontend/`)**, **1-page US Letter Grad-CAM PDF export**, terminal metric tools (`show_results_2.py`), and the complete **Phase 0–3 evidence handoff**.  
> 1. **Research & Educational Prototype Only:** Not clinically validated, not calibrated (`calibrator_fitted = false`), zero external cohorts (`0` external scans), and `0` patient/exam identifiers in the 2D Kaggle slice dataset.  
> 2. **Clean Clones Cannot Run the Ensemble Out of the Box:** The three required Stage 15 `.pth` checkpoint weights (`acc928d2...`, `1d21e2a4...`, `f1400738...`) are **not** committed to Git. Startup (`python run_app.py`) fails closed with `FileNotFoundError` / `HTTP 503` until those verified checkpoints are provisioned locally. Use `python run_app.py` (legacy `START_BRAINX.bat` / `launcher.py` still check older single-model `.pth` paths).

---

## Key Documentation (Start Here)

- **[Phase 0 to Phase 3 Project Handoff](docs/project_handoff/PHASE0_TO_PHASE3_PROJECT_HANDOFF.md)** — Full chronology across Phase 0, Phase 1, `origin/phase2`, Continuation Stages 01–20, all quantitative benchmarks, 20-paper literature gap matrix, and Phase 3 application plan.
- **[Claim Traceability Appendix](docs/project_handoff/CLAIM_TRACEABILITY_APPENDIX.md)** — 1-to-1 evidence mapping (`CT-01`–`CT-12`), SHA-256 digests, historical errata (`ERR-01`–`ERR-04`), and verified limitations.
- **[Application Story & Acceptance Docs](docs/project_handoff/application_story/final_acceptance_report.md)** — Verified UI storyboard ([`approved_storyboard.md`](docs/project_handoff/application_story/approved_storyboard.md)), evidence ledger ([`claim_ledger.md`](docs/project_handoff/application_story/claim_ledger.md)), API & Grad-CAM contracts ([`stage06_api_contract.md`](docs/project_handoff/application_story/stage06_api_contract.md), [`stage07_gradcam_contract.md`](docs/project_handoff/application_story/stage07_gradcam_contract.md)), and Stage 08 Ollama inventory.
- **[Codebase Structure Audit & Safe Reorganization Plan](docs/project_handoff/CODEBASE_STRUCTURE_AUDIT.md)** — Audit of root layout, path couplings, packaging gaps, and non-breaking cleanup recommendations.
- **[Stage 20 Backend Implementation Report](results/continuation/stage20_ensemble_backend_2026-12-07/stage20_implementation_report.md)** — Detailed API, parity (`960/960` validation), fail-closed behavior, and `6/6` contract-test specification.

---

## Executive Summary & Verified Model Results

All models operate on **2D `128×128` 8-bit grayscale MRI slices** from one 6,400-image dataset split 70/15/15 (`4,480 train / 960 validation / 960 test`, [`Dataset/splits/splits.csv`](Dataset/splits/splits.csv)). **Validation, previously consulted internal test, and historical single-seed runs are kept strictly separate below:**

| Candidate / Benchmark | Split & Provenance Scope | Correct / Total | Accuracy | Macro-F1 | Balanced Acc | Moderate (`n=10` val / `9` test) |
|---|---|---|---|---|---|---|
| **Stage 15 `armA_adamw_cosine` 3-Seed ResNet-18 Ensemble** (`seeds 17, 42, 2026`, `mean_softmax_probabilities`) | **Validation** *(repeatedly used, exploratory)* | **`956 / 960`** | **`99.58%`** | **`99.69%`** | **`99.61%`** | Recall `10/10` (`100.0%`), Prec `10/10` (`100.0%`) |
| **Frozen Stage 15 Ensemble (`Stage 18` one-time pass)** *(identical weights; `0` retraining/tuning)* | **Previously Consulted Internal Test** *(image-level only)* | **`951 / 960`** | **`99.06%`** *(95% Wilson CI `[98.23%, 99.51%]`)* | **`97.80%`** | **`99.06%`** | Recall `9/9` (`100.0%`), Prec `9/10` (`90.00%`), F1 `94.74%` |
| **Historical Stage 6/7 Single Winner (`raw_rot5` Seed 17)** (`checkpoints/resnet18_frozen_winner.pth`) | **Previously Consulted Internal Test** *(historical single seed)* | `936 / 960` | `97.50%` *(CI `[96.31%, 98.31%]`)* | `98.20%` | `98.31%` | Recall `9/9`, Prec `9/9` |
| **Historical Stage 7 `raw_rot5` 3-Seed Mean (`17, 42, 2026`)** | **Previously Consulted Internal Test** *(3-seed average)* | `2,781 / 2,880` | `96.56% ± 1.20 pp` | `96.58% ± 1.97 pp` | `96.66% ± 2.61 pp` | Recall `26/27` (`8/9` on Seed 2026) |
| **Phase 0 Legacy UI Baseline (`resnet18_baseline.pth`)** *(historical baseline)* | **Previously Consulted Internal Test** *(unseeded, `RandomRotation(10)`)* | `906 / 960` | `94.38%` | `95.30%` | `95.23%` | Recall `9/9` |
| **External Clinical Cohort (`external_locked`)** | **External Cohort** *(none collected)* | `0 / 0` | N/A | N/A | N/A | None (`external_clinical_validation = false`) |

### Stage 18 Frozen Ensemble Internal-Test Confusion Matrix (`951 / 960 = 99.06%`)

```text
                       Predicted Class
Actual Class         Mild   Mod   Non   VeryMild   Total   Recall
Mild_Demented         132     1     2          0     135    97.8%
Moderate_Demented       0     9     0          0       9   100.0%
Non_Demented            2     0   477          1     480    99.4%
Very_Mild_Demented      1     0     2        333     336    99.1%
```
- **Uncalibrated Probability Metrics (Stage 18):** NLL = `0.0406`, Brier = `0.0162`, Weighted-F1 = `99.06%`. Scores are raw averaged softmax vectors (`calibrator_fitted = false`); no referral/deferral threshold is calibrated.

---

## System Architecture (`final-main` Stage 20 Backend & Phase 3 XAI UI)

```mermaid
flowchart LR
    A["2D Grayscale MRI\n128x128 JPEG"] --> B["Gray->RGB & PIL Resize\n224x224x3"]
    B --> C["ImageNet Norm\n(Deterministic Eval)"]
    C --> D1["ResNet-18 Seed 17\n(acc928d2...)"]
    C --> D2["ResNet-18 Seed 42\n(1d21e2a4...)"]
    C --> D3["ResNet-18 Seed 2026\n(f1400738...)"]
    D1 --> E["Softmax Vector p_17"]
    D2 --> E["Softmax Vector p_42"]
    D3 --> E["Softmax Vector p_2026"]
    E --> F["Arithmetic Mean Softmax\n(p_17 + p_42 + p_2026) / 3"]
    F --> G["Predicted Class & Uncalibrated Softmax\n+ Hook-Safe Layer-4 Grad-CAM + 5-Zone XAI"]
    C -. "Non-voting reference only" .-> H["Legacy HE / CLAHE\n(accuracy = None)"]
```

### Verified Training Recipe (`armA_adamw_cosine`) & Runtime Rules
- **Input Transform (`src/inference/input_pipeline.py`):** OpenCV grayscale decode -> `cv2.cvtColor(..., COLOR_GRAY2RGB)` -> `PIL.Image.fromarray` -> `transforms.Resize((224, 224))` -> `ToTensor()` -> ImageNet normalization. Exact class order: `["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]`.
- **Stage 15 Optimization:** Three seeds (`17, 42, 2026`) of `torchvision.models.resnet18` (`11,178,564` params), training-only `RandomRotation(5)` (`±5°`), train-only inverse-frequency class-weighted Cross-Entropy (`w_c = [1.7863, 24.8889, 0.5000, 0.7143]`), `AdamW(lr=1e-4, weight_decay=0.01)`, 1-epoch linear warm-up (`0.1× → 1.0×`) + 7-epoch cosine decay (`eta_min = 1e-6`), selecting checkpoints by **minimum `validation` loss** (epochs `8 / 7 / 8`).
- **Fail-Closed Verification (`src/inference/pipeline.py`):** Pre-load SHA-256 verification guards every checkpoint before `torch.load`; missing/mismatched weights fail startup or return `HTTP 503` (`ensemble_unavailable`) with **no single-model fallback**.
- **Layer-4 Grad-CAM & Deep XAI (`src/explainability/gradcam.py`, `inspect_deep_xai()`):** Uses `try/finally hook.remove()` to prevent hook leaks, outputs coarse `7×7` upsampled exploratory visualizations (no ground-truth radiological ROI masks exist), and computes live batched 5-zone regional zero-masking sensitivity drops inside `torch.no_grad()`.

---

## Interactive Web Application (`frontend/`)

Served directly by FastAPI (`python run_app.py`) in static HTML/CSS/JS across **9 modular scripts** with zero build steps, Light/Dark themes, playback speed & reduced-motion controls, and `Cache-Control: no-store` response headers:

1. **How the project developed** (`#how-it-developed`) — 8-scene animated whiteboard with zero nested button traps:
   - **Scene 1:** `6,400` slice dataset (`50:1` class imbalance) & `70/15/15` split streams (`4,480 / 960 / 960`).
   - **Scene 2:** **Preprocessing Deep Dive** — side-by-side slice contrast, pixel CDF histograms, and validation results comparing `Raw Grayscale` (`96.91%` with `±5°`), `Global HE` (`95.21%`), and `CLAHE 8×8` (`95.69%` clip `1.5`, `2.0 == 2.5` at `95.56%`).
   - **Scene 3:** **Augmentation & Inverse Class Weighting** — geometric comparison across `0°` (`95.49%`), `±5°` winner (`96.91%`), `±10°` (`96.15%`, Moderate drop `29/30`), `Affine` (`94.31%`), rejected Stage 14 `±6% BCG Jitter` (`97.42% F1`, Moderate F1 `-4.76 pp`), and train-only `wCE = [1.79, 24.89×, 0.50, 0.71]`.
   - **Scene 4:** **Phase 0 → Phase 1 Seven Stages** staircase (`94.38%` → `97.50%` historic Seed 17) + Phase 2 Quadro T2000 summary (`95.87%`, `0 ViT / 0 CBAM`).
   - **Scene 5:** **2.5D Deep ResNet-18 & Residual Block Anatomy** (`128²×1 → 224²×3 → 7×7×512 Layer4` Grad-CAM tap + `Conv 3×3 → BN → ReLU + Identity Skip F(x) + x` inset).
   - **Scene 6:** **Continuation Benchmarks (Stages 13–15)** & P07 paper comparison (`ResNet-18 96.91%`, `EfficientNet-B0 95.17%`, `Swin-Tiny 73.23%`, Stage 15 single-seed mean `98.85%`).
   - **Scene 7:** **Six Methodological Gaps** status cards (`Addressed vs. Partly Addressed vs. Not Addressed / Not Assessable`).
   - **Scene 8:** **Final 3-Seed Stage 15 Ensemble Flow** combining Seed 17 (`99.27%`), Seed 42 (`98.75%`), and Seed 2026 (`98.54%`) via `(p₁ + p₂ + p₃) / 3` → `99.58%` Val / `99.06%` Internal Test.
2. **Final results** (`#final-results`) — Dual animated score rings (`956/960 = 99.58%` Val vs. `951/960 = 99.06%` Stage 18 Internal Test, 95% Wilson CI `98.23%–99.51%`), prominent `n=9` Moderate test support banner (`9/9 recall`, `9/10 precision`), `4×4` confusion matrices, uncalibrated NLL/Brier scores, and Story scene jump links.
3. **Analyze MRI & Grad-CAM** (`#analyze-mri`) — Upload any compatible 2D `PNG`/`JPG`/`JPEG` slice (`100 B–10 MiB`, `≤16 MP`) or pick one of `4` **Validation Split Only** quick demo samples (`POST /api/analyze-sample`, `403` on test split). Displays uncalibrated 4-class softmax probabilities, a **Download 1-Page PDF** button (`GET /api/report/{run_id}` generating a compact single-page US Letter summary with class probability chart, Seed 17/42/2026 table, 1:1 Grad-CAM strip, non-voting HE/CLAHE thumbnails, and CLAIM 2024 disclosures), a **Deep XAI Lab** jump trigger, a synchronized 3-panel **Layer-4 Grad-CAM Workbench** (`Original`, `224×224 Prepared`, `Ensemble Grad-CAM Overlay / Heatmap Only`), and always-visible **Global HE vs. CLAHE (`8×8`) Reference Cards** (`Non-Voting Reference Only`).
4. **Explainable AI** (`#explainable-ai`, `frontend/xai_lab.js`) — Interactive quantitative attribution workspace with three sub-tabs:
   - **Tab 1 (`Live Scan SHAP-Style Table & Seeds`):** Calls `POST /api/xai/deep-inspect/{run_id}` to zero-mask five MRI regions (`Central Midline Zone` + `4` quadrants) and report exact probability drops (`Δ%`), spatial Grad-CAM agreement across Seeds `17 / 42 / 2026`, `4`-class counterfactual maps, and 16-bin Raw/HE/CLAHE brightness curves (explaining why 2D pixel masking substitutes for tabular clinical SHAP).
   - **Tab 2 (`Trial & Error Impact Table`):** Ten-step attribution summary quantifying validation accuracy deltas from the unrotated `95.49%` baseline down to the frozen `99.58%` Val / `99.06%` Test ensemble.
   - **Tab 3 (`8 Real Sanity Verification Cases`):** Calls `GET /api/xai/stage08` and `GET /api/xai/stage08-strip/{sample_id}` to render all eight validation-only Stage 08 Adebayo weight-randomization & target-swap cases with human-readable titles and correlation cards.
5. **Optional Offline Literature Helper (`src/literature/`)** — Fail-closed secondary panel inside `How the project developed` wired to `GET /api/literature/status` and `POST /api/literature/ask` (loopback Ollama only; stays disabled unless a local index and Ollama models exist).

---

## Dataset, Split Distribution & Historical Evolution

The 6,400 axial JPEGs contain **zero patient, exam, or scan-series identifiers** (`4` columns in `splits.csv` only). Stage 1 audit found `0` exact-byte duplicates and `543` cross-split equal coarse **64-bit dHash** similarity groups; **patient overlap across splits is unknown**.

| Label Index | Dataset Class Name | Total | Train (70%) | Validation (15%) | Internal Test (15%) | Train Weight (`w_c`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `Mild_Demented` | `896` | `627` | `134` | `135` | `1.7863` |
| `1` | `Moderate_Demented` | `64` | `45` | `10` | `9` | `24.8889` |
| `2` | `Non_Demented` | `3,200` | `2,240` | `480` | `480` | `0.5000` |
| `3` | `Very_Mild_Demented` | `2,240` | `1,568` | `336` | `336` | `0.7143` |
| **Total** | **All Categories** | **`6,400`** | **`4,480`** | **`960`** | **`960`** | — |

### Summary Across Project Stages (Corrected Against Errata)
- **Phase 0 (`d7a7882..104e3f6`):** Unseeded ResNet-18 setups (`baseline 94.38%`, `he 78.23%`, `clahe 95.10%` on `test`, all using `RandomRotation(10)` via `dataset.py`).
- **Phase 1 Validation Leaderboard ([`validation_leaderboard.csv`](results/experiments/validation_leaderboard.csv)):** `raw_rot5` ranked 1st (**`96.91% ± 1.11%`** Acc / **`97.66% ± 0.87%`** Macro-F1 across 3 seeds), ahead of `clahe15_rot5` (`95.69%` / `96.90%`), `clahe15_no_aug` (`95.66%` / `96.41%`), `raw_rot10_legacy` (`96.15%` / `96.28%`), and `raw_no_aug` (`95.49%` / `96.21%`). Stage 3 verified `CLAHE 2.0 == 2.5` pixel identity, and Stage 7 showed paired McNemar `raw_rot5` vs `raw_no_aug` on Seed 17 internal test (`χ² = 10.081, p = 0.001498, OR = 2.44`). *(Previous `README` figures listing `±0.44%`, `97.10%`, and `he_rot5` were retired as errata.)*
- **Phase 2 (`origin/phase2`, Quadro T2000):** Governance audits (`claim_ledger.md`), data readiness gates (`Not ready`), synthetic validator suites, single-model UI rewrite, and `accuracy_tuning_20261127` trials (`epochs12` and `wd1e-4` rejected for `>2.0 pp` Very Mild recall regressions). **Zero ViT or CBAM models were built or trained in Phase 2** (CBAM stayed a blocked protocol).
- **Continuation Stages 13–20 (RTX 3050):** Stage 13 retained `resnet18` (`96.91%`) over `efficientnet_b0` (`95.17%`) and torchvision `swin_t` (`73.23%` under 8-epoch CNN recipe); Stage 14 rejected `±6%` brightness/contrast/gamma jitter (`bcg06`) on Macro-F1 and per-class guardrails; Stage 15 selected `armA_adamw_cosine` + 3-seed probability averaging (`956/960 = 99.58%` val); Stage 18 evaluated once on internal test (**`951/960 = 99.06%`**); Stage 20 built the fail-closed ensemble API.

<details>
<summary><strong>Historical Phase 1 Exploratory Visual Panels (Reference Only — Not Stage 15 Ensemble Metrics)</strong></summary>

- Training Curves (Phase 0): `results/comparison/training_curves_comparison.png`
- Preprocessing Panel (Stage 3): `results/experiments/preprocessing_panels/preprocessing_comparison_panel.png`
- Augmentation Panel (Stage 4): `results/experiments/augmentation_panels/augmentation_examples_panel.png`
- Stage 6 Leaderboard Panel: `results/experiments/stage6_validation_leaderboard_panel.png`
- Stage 7 Internal Test Panels: `results/comparison/model_metrics_comparison_bar.png`, `results/comparison/all_confusion_matrices.png`, `results/evaluation/final_test_evaluation_panel.png`

</details>

---

## Repository Structure (`final-main`)

> Note: No legacy files have been moved yet; see [Codebase Structure Audit](docs/project_handoff/CODEBASE_STRUCTURE_AUDIT.md) for optional cleanup recommendations.

```text
BrainScope-XAI/
├── docs/
│   └── project_handoff/
│       ├── PHASE0_TO_PHASE3_PROJECT_HANDOFF.md
│       ├── CLAIM_TRACEABILITY_APPENDIX.md
│       ├── CODEBASE_STRUCTURE_AUDIT.md
│       └── application_story/
│           ├── approved_storyboard.md            # UI simulation scene specs
│           ├── claim_ledger.md                   # Evidence ledger (CLM-01..29)
│           ├── final_acceptance_report.md        # Regression & privacy checks
│           └── {stage06_api,stage07_gradcam,stage08_literature}_*.md
├── src/
│   ├── api/app.py                                # Stage 20 FastAPI backend + XAI (/api/xai/*) + literature routes
│   ├── data/{create_splits,dataset,inspect_dataset,test_dataset}.py
│   ├── evaluation/
│   │   ├── test_stage20_ensemble_contract.py     # 6/6 Stage 20 API, SHA-256 & fail-closed tests
│   │   ├── verify_stage20_ensemble.py            # 960/960 validation ensemble parity verifier
│   │   ├── stage18_frozen_ensemble_test_eval.py  # One-pass Stage 18 internal test evaluator
│   │   ├── validate_gradcam_sanity.py            # Stage 08 Adebayo weight-randomization checks
│   │   ├── test_stage08_literature_assistant.py  # Offline literature assistant unit tests
│   │   └── {stage7_final_test_evaluation,evaluate,evaluate_he,evaluate_clahe,verify_selected_checkpoint}.py
│   ├── explainability/{gradcam,visualize_gradcam}.py
│   ├── inference/
│   │   ├── input_pipeline.py                     # Shared PIL 224x224 grayscale->RGB transform & class order
│   │   ├── pipeline.py                           # MRIAnalysisEngine + inspect_deep_xai() 5-zone masking
│   │   └── report_generator.py                   # Compact 1-page US Letter PDF summary exporter
│   ├── literature/                               # Fail-closed optional offline paper assistant (Ollama loopback)
│   │   └── {source_manifest,indexer,assistant}.py
│   ├── models/resnet.py
│   ├── preprocessing/compare_preprocessing.py
│   └── training/
│       ├── stage13_arch_benchmark.py             # ResNet-18 vs EfficientNet-B0 vs Swin-Tiny
│       ├── stage14_aug_benchmark.py              # Photometric jitter ablation
│       ├── stage15_opt_benchmark.py              # AdamW warm-up + cosine annealing & 3-seed ensemble
│       └── {stage2..6_*.py, train, train_he, train_clahe}.py
├── frontend/
│   ├── index.html / styles.css / app.js          # 4-destination responsive shell, Light/Dark & Settings
│   ├── story_data_history.js                     # Scenes 1–5 (Dataset, Preprocessing, Augs, Ph0->1, ResNet-18)
│   ├── story_data_research.js                    # Scenes 6–7 (Stage 13–15, P07, Six Methodological Gaps)
│   ├── ensemble_results_data.js                  # Scene 8 + Final Results rings & confusion matrices
│   ├── gradcam_panel.js / analyze_workflow.js    # MRI upload, 4 Val demo chips, 3-panel & 1-page PDF trigger
│   ├── xai_lab.js                                # Explainable AI Lab (5-zone masking, 10-step impact, Stage 08)
│   └── story_controller.js / literature_assistant.js
├── Dataset/                                      # 6,400 JPEGs + immutable splits/splits.csv
├── checkpoints/                                  # Legacy Phase 0/1 .pth files (Stage 15 weights excluded from Git)
├── results/                                      # Tracked experiment metrics/reports & Stage 08 panel (checkpoints gitignored)
├── show_results.py / show_results_2.py           # Terminal metric & internal-test summary tables
├── run_app.py / stop.py                          # Direct Stage 20 app launcher & shutdown scripts
└── START_TENSOR_MONITOR.bat                      # Optional terminal tensor stream viewer
```

---

## Quickstart, Weight Provisioning & Verification

### 1. Environment Setup

```powershell
git clone https://github.com/sharancode3/BrainScope-XAI.git
cd BrainScope-XAI

python -m venv venv
.\venv\Scripts\activate

# PyTorch (CUDA 12.4 build verified on RTX 3050 / torch 2.6.0+cu124)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Backend API, data, metrics & PDF/PPTX dependencies (add pymupdf optionally for local paper indexing)
pip install opencv-python pillow numpy pandas scikit-learn scipy matplotlib seaborn fastapi uvicorn python-multipart pydantic reportlab python-pptx
```

### 2. Required Model Weights (Clean-Clone Requirement)

Because large training checkpoints are intentionally excluded from Git (`Git LFS` is not configured), a clean clone contains only legacy `checkpoints/*.pth` and **does not include the three Stage 15 ensemble checkpoints**:

| Seed | Required Local Relative Path | Expected Best Epoch | Verified `SHA-256` |
| :---: | :--- | :---: | :--- |
| `17` | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth` | `8` | `acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343` |
| `42` | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth` | `7` | `1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f` |
| `2026` | `results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth` | `8` | `f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d` |

Optional alignment manifests verified when present:
- `results/continuation/stage17_ensemble_freeze_2026-12-07/stage18_test_protocol.json`
- `results/continuation/stage15_opt_ensemble_2026-12-07/armA_adamw_cosine_seed_ensemble_val_predictions.csv` (required to run validation parity & contract tests below)

### 3. Verify Stage 20 Backend & Run App (Once Weights Are Staged)

```powershell
# Run Stage 20 6-test contract suite (fail-closed SHA-256, non-voting refs, hook cleanup, FastAPI 200/403/503)
python -m unittest src.evaluation.test_stage20_ensemble_contract

# Verify 960/960 validation-split prediction parity against archived Stage 15 ensemble CSV (no test split access)
python -m src.evaluation.verify_stage20_ensemble

# Print concise frozen ensemble metrics, internal test breakdown & branch limits
python show_results_2.py

# Launch Uvicorn web API & integrated 4-destination Phase 3 UI directly on http://127.0.0.1:8000
python run_app.py

# Optional Windows terminal stream of logits/activations/Grad-CAM math:
.\START_TENSOR_MONITOR.bat
```

---

## Scientific Limitations & CLAIM 2024 Disclosures

1. **Previously Consulted Internal Test Set (`test`, `n = 960`):** Inspected during Phase 0 (`baseline/he/clahe`) and Phase 1 (`Stage 7`) prior to Stages 10–20. Stage 18's `951/960 = 99.06%` result is internal image-level evaluation, **never** external or untouched testing.
2. **Repeatedly Reused Validation Split (`validation`, `n = 960`):** Guided 80+ historical and continuation experiments; `956/960 = 99.58%` is exploratory validation performance.
3. **Unknown Subject Leakage:** `Dataset/splits/splits.csv` contains 2D slices with zero patient or exam IDs (`543` cross-split equal 64-bit dHash groups); slice-level accuracy does not prove patient-level generalization.
4. **Small `Moderate_Demented` Sample Size (`10` val / `9` test):** Each single scan swings Moderate recall by `10.0 pp` (val) or `11.1 pp` (test).
5. **Uncalibrated Probabilities & Unvalidated Localization:** Outputs are uncalibrated softmax averages (`calibrator_fitted = false`, `threshold_selected = false`), and Layer-4 Grad-CAM overlays lack radiological ground-truth ROI masks (`Dice/IoU` unmeasured).
6. **Investigational Use Only:** BrainScope-XAI is an academic research codebase and **not** a clinical diagnostic device.
