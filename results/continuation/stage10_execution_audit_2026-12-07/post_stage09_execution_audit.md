# Stage 10 — Post-Stage 09 Execution & Code State Audit

**Audit Date:** 2026-12-07  
**Primary Repository Audited:** `c:\SHARAN PROJECTS\BRAINSCOPE-XAI`  
**Isolated Worktree Audited:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` (accessible)  
**Constraints Observed:** Zero training executed, zero test images loaded, zero source edits, zero branch merges, zero alterations to existing reports, and all untracked presentation/prompt files preserved.

---

## 1. Git, Worktree, and Working-Tree State Inventory

- **Main Checkout (`C:/SHARAN PROJECTS/BRAINSCOPE-XAI`):**
  - **Branch:** `main` tracking `origin/main`
  - **`HEAD` Commit:** `4bcbcb68c11049c3ff9f391bebe000e5a7736709` (`feat(telemetry): add PyTorch linear algebra vectors and standalone real-time tensor monitor`)
  - **Remote (`origin`):** `https://github.com/sharancode3/BrainScope-XAI.git` (fetch & push)
  - **Tracked Working-Tree Modifications on `main`:** **None (`0` `M` files)**.
  - **Untracked Items Preserved on `main` (`??`):**
    - `BrainScope_3_Diagrams.pdf`
    - `BrainScope_3_Diagrams.pptx`
    - `BrainScope_XAI_Minimal_Styled_Final.pdf`
    - `BrainScope_XAI_Presentation_Document.pdf`
    - `implementation_prompts/accuracy_upgrade_continuation/`
    - `implementation_prompts/phase2_continuation/`
    - `results/continuation/`
- **Registered Worktrees (`git worktree list --porcelain`):**
  1. `C:/SHARAN PROJECTS/BRAINSCOPE-XAI` → `refs/heads/main` (`HEAD = 4bcbcb68c11049c3ff9f391bebe000e5a7736709`)
  2. `C:/SHARAN PROJECTS/BRAINSCOPE-XAI-stage04` → `refs/heads/stage04-backend-port` (`HEAD = 4bcbcb68c11049c3ff9f391bebe000e5a7736709`)
- **Critical Git Finding (`stage04-backend-port`):** Branch `stage04-backend-port` shares the exact same commit `HEAD` (`4bcbcb6`) as `main` (`0` unique commits ahead of `main`). All Stage 04 source changes and Stage 04/08 artifacts exist **strictly as uncommitted working-tree changes (`M`) and untracked files (`??`) inside `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04`**, not committed to Git and not present in `main`.

---

## 2. Stage-by-Stage Execution & Training-Run Verification

### Training-Run Check
- Inspected all directories under `results/experiments/` (`49` directories, `LastWriteTime`: `2026-11-22 17:59`–`20:26`), `checkpoints/*.pth` (`2026-11-22 16:47` and `21:19`), and `results/continuation/` (`2026-12-07 10:02`–`10:34` in `main` + `worktree`).
- **Result:** **`no new training run found`** across the repository or Stage 04 worktree during Stages 00–09. All existing `results/experiments/` folders and `.pth` files date from Phase 1 (`2026-11-22`), and Phase 2 tuning runs (`2026-11-27`) exist only in historical `origin/phase2` (`214e0a1`).

### Stage-by-Stage Audit Summary

| Claim | Evidence Located | Verified Status | Next Dependency |
|---|---|---|---|
| **Stage 00** (Fetch & branch inventory) | No standalone `stage00_*` file under `results/continuation/`; git refs (`main` `4bcbcb6`, `origin/phase2` `214e0a1`, merge base `ee21ca5`) & TLS error (`schannel: SEC_E_UNTRUSTED_ROOT`) recorded in [stage01_phase2_audit_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/phase2_audit_2026-12-07_214e0a1/stage01_phase2_audit_report.md) (ll. 4–6, 98). | **Missing** *(as standalone Stage 00 artifact; embedded in Stage 01 report)* | None required unless remote TLS trust is restored for `git fetch origin`. |
| **Stage 01** (Phase 2 vs `main` audit) | [stage01_phase2_audit_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/phase2_audit_2026-12-07_214e0a1/stage01_phase2_audit_report.md) (`2026-12-07 10:02:39`). | **Completed with evidence** | Port decision already executed into isolated `stage04` worktree. |
| **Stage 02** (20-paper audit & 6-gap matrix) | [twenty_paper_evidence_table.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage02_literature_audit_2026-12-07/twenty_paper_evidence_table.md), [six_gap_evidence_matrix.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage02_literature_audit_2026-12-07/six_gap_evidence_matrix.md). | **Completed with evidence** | New patient-grouped external data required to advance Gaps 1, 2, and rare-class Gap 5. |
| **Stage 03** (Metric reconciliation & tuning stop memo) | [metric_reconciliation_ledger.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage03_metric_reconciliation_2026-12-07/metric_reconciliation_ledger.md), [tuning_stop_go_memo.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage03_metric_reconciliation_2026-12-07/tuning_stop_go_memo.md). | **Completed with evidence** | Gate remains `NO-GO` unless user overrides with a new dataset or explicitly authorizes a separate benchmark experiment. |
| **Stage 04** (Selective backend port in `BRAINSCOPE-XAI-stage04`) | `5` modified `src/` files + `3` new `src/` files + [stage04_implementation_report.md](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage04_backend_port_2026-12-07/stage04_implementation_report.md) (uncommitted in worktree). Verified `960/960` val parity & `6/6` contract tests (`4.179s`). | **Completed with evidence** *(uncommitted in separate worktree; NOT on `main`)* | Explicit user instruction to commit and merge/port verified backend changes into `main`. |
| **Stage 05** (7-gate patient-data readiness review) | [patient_data_readiness_gates.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage05_readiness_gate_2026-12-07/patient_data_readiness_gates.md), [stage05_decision_memo.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage05_readiness_gate_2026-12-07/stage05_decision_memo.md). | **Completed but blocked** *(Gates 1–3 failed; 4–7 blocked)* | DUA/IRB/storage approval, custodian patient/exam IDs, and clinical label mapping. |
| **Stage 06** (Bounded training gate) | [stage06_experiment_gate_result.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage06_experiment_gate_2026-12-07/stage06_experiment_gate_result.md). **No new training run found.** | **Completed but blocked** *(`NO NEW TRAINING`)* | Stage 05 Gates 1–7 clearance (or explicit user instruction for a separate non-clinical benchmark). |
| **Stage 07** (Calibration & external cohort gate) | [stage07_reliability_and_external_gate_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage07_reliability_external_gate_2026-12-07/stage07_reliability_and_external_gate_report.md), [frozen_analysis_manifest.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage07_reliability_external_gate_2026-12-07/frozen_analysis_manifest.json). | **Completed but blocked** *(`NOT_READY_BLOCKED`; `calibrator_fitted=false`)* | Reserved calibration patients and independent external custodian. |
| **Stage 08** (Grad-CAM sanity & 4-class validation in `BRAINSCOPE-XAI-stage04`) | [validate_gradcam_sanity.py](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/src/evaluation/validate_gradcam_sanity.py), [gradcam_sanity_panel.png](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_panel.png), [gradcam_sanity_table.csv](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_table.csv), [gradcam_sanity_results.json](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_results.json), [stage08_gradcam_method_report.md](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/stage08_gradcam_method_report.md) (untracked in worktree). | **Completed with evidence** *(untracked in separate worktree; localization unmeasurable)* | Expert ROI masks/bounding boxes if clinical localization accuracy is required. |
| **Stage 09** (Final evidence report & claim audit) | [final_evidence_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage09_final_evidence_report_2026-12-07/final_evidence_report.md), [claim_traceability_audit.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage09_final_evidence_report_2026-12-07/claim_traceability_audit.md), [historical_records_erratum_2026-12-07.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage09_final_evidence_report_2026-12-07/historical_records_erratum_2026-12-07.md). | **Completed with evidence** | Update report if Stage 04 worktree is later merged or new experiments are authorized. |
| **No new GPU training / no ViT model** | `results/experiments/*` (`2026-11-22`), `checkpoints/*.pth` (`2026-11-22`), `origin/phase2:src/models/resnet.py` (`ResNet18` only). **No new training run found.** | **Verified absent** | Explicit user authorization to design/run new training experiments. |

---

## 3. Exact Diff: `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` vs. Current `main`

Inspection of `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` (`git diff --stat` and `git status --short` against shared `HEAD 4bcbcb6`) confirms **all changes in that worktree are uncommitted/untracked** (`0` commits ahead of `main`):

- **Modified Tracked Files (`5` files, `817` insertions / `754` deletions total):**
  1. `src/models/resnet.py` (`31` lines changed): Adds `pretrained=True` parameter and `ResNet18` wrapper.
  2. `src/explainability/gradcam.py` (`79` lines changed): Converts persistent hooks to `@torch.enable_grad()`, `torch.autograd.grad`, and `try/finally hook.remove()`, retaining detached `activations`/`gradients` for telemetry.
  3. `src/inference/pipeline.py` (`712` lines changed): Switches primary checkpoint from `checkpoints\resnet18_baseline.pth` to `checkpoints/resnet18_frozen_winner.pth` via `raw_rot5_seed17/run_manifest.json`, adopts `raw_image_to_tensor`, sets `voting_enabled=False` on `he`/`clahe`, isolates reference failures, and exposes `canonical_id: "selected"` under UI compatibility key `"baseline"`.
  4. `src/api/app.py` (`430` lines changed): Updates `/api/health` (`checkout_id`, `pid`, `primary_model`, `selected_checkpoint`, `selected_checkpoint_sha256`, `reference_models_loaded`, `reference_errors`), `/api/metrics` (provenance-labeled selected validation vs archived reference metrics), upload size/pixel verification (`MAX_BYTES = 10 MiB`, `MAX_PIXELS = 16 MP`, `PIL.Image.verify()`), validation-only `/api/sample-images` / `/api/analyze-sample`, and `report_lock` / threadpool execution.
  5. `src/inference/report_generator.py` (`319` lines changed): XML-escapes dynamic text, labels `"Uncalibrated Softmax"` and explicit split metrics, skips failed optional references cleanly, and aligns Grad-CAM disclaimers.
- **New Untracked Files in Worktree (`src/` & `results/`):**
  - `src/inference/input_pipeline.py` (`PIL Resize((224,224))` bilinear + ImageNet normalization)
  - `src/evaluation/verify_selected_checkpoint.py`
  - `src/evaluation/test_stage04_backend_contract.py`
  - `src/evaluation/validate_gradcam_sanity.py`
  - `results/continuation/stage04_backend_port_2026-12-07/*`
  - `results/continuation/stage08_gradcam_validation_2026-12-07/*`

---

## 4. `src/inference/pipeline.py` Checkpoint Trace & Prediction CSV Audit

| Property | Current `main` Checkout (`4bcbcb6`) | Isolated `stage04-backend-port` Worktree |
|---|---|---|
| **Primary Path Loaded in `pipeline.py`** | `checkpoints\resnet18_baseline.pth` | `checkpoints/resnet18_frozen_winner.pth` *(from `selection.json` default)* |
| **Disk Timestamp & Size** | `2026-11-22 16:47:48` (`44,794,763` bytes) | `2026-11-22 21:19:14` (`44,793,464` bytes) |
| **Verified SHA-256** | `e632bc2612ccb041a76271bd04ca8d29f97b8a6a40134ca1179e679392c6043b` | `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` *(identical on both checkouts & equals `results/experiments/raw_rot5_seed17/checkpoints/best_model.pth`)* |
| **Input Transform in App** | `cv2.resize(..., INTER_LINEAR)` + `ToTensor()` + normalize | `raw_image_to_tensor`: `PIL Resize((224,224))` bilinear + `ToTensor()` + normalize |
| **App Metadata `/api/metrics` Primary Label** | `baseline`: `accuracy: 0.9438`, `macro_f1: 0.9530` | `baseline` (`canonical_id: "selected"`): `best_val_accuracy: 0.975`, `best_val_macro_f1: 0.98229...` |

- **Saved Validation CSV Verification (`results/experiments/raw_rot5_seed17/val_predictions.csv`):**
  - Recomputed directly from the 960 saved rows (`actual` vs `predicted`): **`936 / 960` correct = `0.975` (`97.50%` accuracy)**, **Macro-F1 = `0.9822914017259762` (`98.23%`)**, **Balanced Accuracy = `0.9830246090973703` (`98.30%`)**, matching `run_manifest.json` verbatim.
- **Explicit Architectural Separation Statement:**
  - App metadata (e.g., `/api/metrics` on `main` reporting `0.9438`) is independent of verifying which `.pth` checkpoint `pipeline.py` loads from disk.
  - **Backend wiring can change which saved model checkpoint (`resnet18_baseline.pth` vs `resnet18_frozen_winner.pth`) is served by the API/UI and fix inference preprocessing parity (`cv2.resize` → `PIL Resize`), but backend wiring cannot modify trained `.pth` weights or increase their measured validation/test accuracy.**

---

## 5. Stage 10 Completion Status

Stage 10 audit complete. Waiting for the user's next instruction before taking any Stage 11 action (such as merging `stage04-backend-port` into `main` or planning/executing any explicitly authorized training experiment).
