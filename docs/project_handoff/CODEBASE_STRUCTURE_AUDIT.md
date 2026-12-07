# BrainScope-XAI Codebase Structure Audit & Safe Reorganization Plan

**Audit Date:** `2026-12-07`  
**Audited Branch / Worktree:** `final-main` (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage22`, base commit `3a3254f`)  
**Policy:** Audit and proposal **only** — **zero** files were moved, renamed, or deleted during this check. No pre-existing local files on `main` (`show_results.py`, `show_results_2.py`, presentations, prompts, continuation results) were copied or altered.

---

## 1. Current Root & Source Tree Assessment

While Stage 20 isolated the ensemble inference engine cleanly inside `src/` and Stage 22 added structured handoff docs under `docs/project_handoff/`, the repository root still retains Phase 0/1 one-off utilities, generated binary decks, duplicate showcase image folders, missing `__init__.py` markers, and Phase 1 launcher checks that are out of sync with the Stage 20 ensemble backend.

### Summary of Structural Findings

| Area | Current State Observed in `final-main` (`3a3254f`) | Risk / Coupling Impact |
|---|---|---|
| **Root Helper / Report Scripts (`7` files)** | `generate_architecture_pdf.py`, `generate_architecture_pptx.py`, `generate_phase1_report.py`, `generate_presentation_deck.py`, `make_pdf.py`, `render_diagrams.py`, `sm.py` sit at repo root. | Zero runtime imports from `src/`, `run_app.py`, or `launcher.py`. Clutter only. |
| **Root Presentation Binaries (`4` PDF/PPTX + `1` PNG)** | `BrainScope_XAI_Architecture_Guide.pdf`, `BrainScope_XAI_Architecture_Presentation.pptx`, `BrainScope_XAI_Presentation.pptx`, `BrainX-XAI_Phase1.pdf`, `sample_images.png`. | **`BrainX-XAI_Phase1.pdf` IS API-coupled** (`src/api/app.py:212`, served at `/api/download-phase1-report` from `4` links in `frontend/index.html`). `sample_images.png` is written to `REPO_ROOT` by `src/data/inspect_dataset.py:75`. |
| **Root Showcase Image Folders (`2` dirs)** | `test_images/` and `TEST_IMAGES_FOR_PRESENTATION/` both hold curated sample JPEGs + text READMEs at root. | `frontend/index.html:204` references `TEST_IMAGES_FOR_PRESENTATION/`. Duplicate presentation artifacts. |
| **Legacy Launcher & System Test (`2` scripts)** | `START_BRAINX.bat` (`L41–60`) and `launcher.py` (`L16–20`) check legacy `checkpoints/resnet18_{baseline,he,clahe}.pth`; `test_system.py` (`L19, L43–46`) expects legacy 3-model outputs and fails under Stage 20's ensemble contract. | Causes misleading preflight pass/fail vs Stage 20 fail-closed behavior (`MRIAnalysisEngine`). Replace/update only inside a dedicated Phase 3 integration PR. |
| **Python Packaging & Dependency Specs** | Only `src/evaluation/__init__.py` and `src/explainability/__init__.py` exist (`src/`, `api/`, `data/`, `inference/`, `models/`, `preprocessing/`, `training/` lack `__init__.py`). No `requirements.txt` exists at root. | Implicit PEP 420 namespace imports work in modern Python, but explicit `__init__.py` + `requirements.txt` improve IDE discovery, packaging, and fresh environment setup. |
| **`.gitignore` Safeguard Gap** | `.gitignore` excludes `results/experiments/**/checkpoints/` (`line 24`), but does **not** exclude `results/continuation/**/checkpoints/`. | Relies on `results/continuation/` mostly remaining untracked; adding `results/continuation/**/checkpoints/` prevents accidental `git add` of local `.pth` weights. |
| **Unmerged Main Continuation Scripts** | `stage13_arch_benchmark.py`, `stage14_aug_benchmark.py`, `stage15_opt_benchmark.py`, and `stage18_frozen_ensemble_test_eval.py` exist untracked on `main` (`BRAINSCOPE-XAI`), outside `final-main`. | Keeps `final-main` focused on the Stage 20 app candidate; only bring in intentionally if full continuation training reproducibility inside Git is desired later. |

---

## 2. Recommended Safe Move & Cleanup Plan (Two Phased Commits)

Execute **Phase A** first (zero behavioral or path impact on `src/`, `frontend/`, `Dataset/`, `checkpoints/`, or launchers). Defer **Phase B** until Phase 3 UI/backend integration so no live endpoint or launcher contract breaks mid-review.

### Phase A — Zero-Risk Cleanup (Safe Anytime with User Approval)

| Current Path | Proposed Destination | Why It Is Safe |
|---|---|---|
| `generate_architecture_pdf.py`<br>`generate_architecture_pptx.py`<br>`generate_phase1_report.py`<br>`generate_presentation_deck.py`<br>`make_pdf.py`<br>`render_diagrams.py` | `scripts/presentations/` | Confirmed zero Python `import` references anywhere in `src/`, `run_app.py`, `launcher.py`, or tests. |
| `sm.py` | `scripts/diagnostics/check_cuda.py` | Standalone 10-line `torch.cuda` print helper with no external references. |
| `BrainScope_XAI_Architecture_Guide.pdf`<br>`BrainScope_XAI_Architecture_Presentation.pptx`<br>`BrainScope_XAI_Presentation.pptx` | `docs/presentations/` | Not served by FastAPI `/api/*` or linked inside `frontend/`. |
| *(New files)* `requirements.txt`, `src/**/__init__.py` | Root & `src/` subpackages | Additive only; enables standard `pip install -r requirements.txt` and explicit Python packages without moving any runtime code. |
| `.gitignore` | `.gitignore` | Add `results/continuation/**/checkpoints/` to permanently protect against accidental `.pth` staging. |

### Phase B — Reference-Coupled Moves (Pair with Phase 3 App PR Only)

| Current Path | Proposed Destination | Required Paired Code/UI Updates |
|---|---|---|
| `BrainX-XAI_Phase1.pdf` | `docs/presentations/BrainX-XAI_Phase1.pdf` | Update [`src/api/app.py:212`](../../src/api/app.py#L212) (`pdf_path`) to look in `docs/presentations/` (or check both paths for backward compatibility). |
| `sample_images.png` | `docs/assets/sample_images.png` | Update [`src/data/inspect_dataset.py:75,93`](../../src/data/inspect_dataset.py#L75) to write to the new path. |
| `test_images/`<br>`TEST_IMAGES_FOR_PRESENTATION/` | `assets/sample_scans/` *(single consolidated folder or clear subfolders)* | Update `frontend/index.html:204` (`TEST_IMAGES_FOR_PRESENTATION/` text hint) and sample READMEs. |
| `test_system.py` | Archive under `scripts/legacy/test_system_phase0.py` or replace | Replaced operationally by `src/evaluation/test_stage20_ensemble_contract.py` + `verify_stage20_ensemble.py`. |
| `START_BRAINX.bat`<br>`launcher.py`<br>`frontend/{index.html,app.js}` | Keep in place; update internals | Switch preflight checks to Stage 15 3-seed SHA-256 verification and update UI confidence/consensus labels per [PHASE0_TO_PHASE3_PROJECT_HANDOFF.md](./PHASE0_TO_PHASE3_PROJECT_HANDOFF.md) Section 8. |

---

## 3. Target Repository Layout (After Approved Phase A + Phase B)

```text
BrainScope-XAI/
├── README.md
├── requirements.txt
├── START_BRAINX.bat / STOP_BRAINX.bat / START_TENSOR_MONITOR.bat
├── run_app.py / launcher.py / stop.py
├── show_results.py                     # Preserved CLI results summary on user main
├── docs/
│   ├── project_handoff/                # PHASE0_TO_PHASE3_PROJECT_HANDOFF.md, CLAIM_TRACEABILITY_APPENDIX.md, CODEBASE_STRUCTURE_AUDIT.md
│   └── presentations/                  # Archived Phase 1 PDFs/PPTX & assets
├── scripts/
│   ├── presentations/                  # generate_*.py, make_pdf.py, render_diagrams.py
│   └── diagnostics/                    # check_cuda.py (former sm.py)
├── src/
│   ├── api/                            # FastAPI routes (app.py)
│   ├── data/                           # splits manifest & dataset loaders
│   ├── evaluation/                     # Stage 7 & Stage 20 parity/contract tests
│   ├── explainability/                 # Hook-safe Layer-4 Grad-CAM
│   ├── inference/                      # Stage 20 fail-closed ensemble pipeline & PDF generator
│   ├── models/                         # ResNet-18 classifier
│   ├── preprocessing/                  # HE / CLAHE comparison scripts
│   └── training/                       # Reproducible Phase 1 training scripts
├── frontend/                           # Static clinical UI HTML/CSS/JS
├── Dataset/                            # 6,400 axial JPEGs + audited splits/splits.csv
├── checkpoints/                        # Legacy Phase 0/1 .pth files (Stage 15 ensemble weights live locally in results/continuation/)
├── implementation_prompts/             # Stage 1–7 specifications
└── results/                            # Audit logs, metrics, visual panels & Stage 20 report
```
