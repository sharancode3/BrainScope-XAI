# Stage 08 — Grad-CAM Path Validation & Sanity Method Report

**Date:** 2026-12-07  
**Workspace / Branch:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04` (`stage04-backend-port`)  
**Status:** **VALIDATED AS COARSE RELATIVE ATTRIBUTION ONLY (LOCALIZATION UNMEASURABLE)**  
**Scope Constraints Observed:** Original `main` branch (`4bcbcb6`), `frontend/*`, presentation files, `Dataset/splits/splits.csv` (SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`), and `.pth` checkpoints were kept untouched; `0` test-split images were loaded; no model retraining or UI changes were performed.

---

## 1. Branch & Backend Wiring Audit (`main` vs. `origin/phase2` vs. `stage04-backend-port`)

1. **`main` (`4bcbcb6`, untouched):** Retains the legacy `resnet18_baseline.pth` path, `cv2.resize` preprocessing, and persistent forward hooks.
2. **`origin/phase2` (`compare_gradcam_validation.py`, `paired_validation_cases.csv`, `interpretation.md`):** Compared `raw_rot5_seed17` against `imb_class_weighted_seed17` on an 8-row validation panel covering only **2 of 4 classes** (`6 Mild_Demented` and `2 Non_Demented`, omitting `Moderate_Demented` and `Very_Mild_Demented`), did not record checkpoint SHA-256 hashes or explicit per-map target labels (`predicted` vs. `true`/`runner-up`), and did **not** perform Adebayo parameter-randomization or target-class / cross-input sanity checks.
3. **`stage04-backend-port` (`src/explainability/gradcam.py`, `src/inference/input_pipeline.py`):** Already implements the hook-safe Grad-CAM backend without requiring frontend or model changes:
   - **Target Layer:** `layer4[-1]` (`7×7` spatial resolution before global average pooling).
   - **Gradient Computation:** `@torch.enable_grad()` with `torch.autograd.grad(logits[:, target_class].sum(), features)`.
   - **Hook Lifecycle:** `try / finally` with `hook.remove()`; verified `hooks_remaining = 0` on all evaluated models.
   - **Upscaling & Normalization:** Bilinear resize to `224×224`, per-map min-max normalization `(cam - min) / (max + 1e-8)` (note: if all post-ReLU Grad-CAM activations are zero, the map remains constant `0.0`).
   - **Deterministic Input Pipeline (`EVAL_TRANSFORM`):** `decode_grayscale` / `raw_image_to_tensor` via `PIL.Image.resize((224, 224))`, `ToTensor()`, and ImageNet normalization (`unaugmented`).

---

## 2. Frozen Checkpoints & Unaugmented Validation Cohort Provenance

| Role | Run / File | Checkpoint SHA-256 | Notes |
| :--- | :--- | :--- | :--- |
| **Selected Model** | `raw_rot5_seed17` (`checkpoints/resnet18_frozen_winner.pth`) | `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` | Matches `raw_rot5_seed17/val_predictions.csv` |
| **No-Aug Reference** | `raw_no_aug_seed17` (`c:\SHARAN PROJECTS\BRAINSCOPE-XAI\results\experiments\raw_no_aug_seed17\checkpoints\best_model.pth`) | `7300b0fc15fcf0b392ad2842d158b6a554e9c1e3fdcfcd1fdf39b20c09c8680` | `best_epoch = 5`, `best_val_accuracy = 0.9635416666666666`, `best_val_macro_f1 = 0.9674681969047615` (`torch 2.6.0+cu124`) |

Across all `n = 960` unaugmented validation images (`Dataset/splits/splits.csv`), agreement between `raw_rot5_seed17` (`sel`) and `raw_no_aug_seed17` (`ref`) is:
- `Mild_Demented` (`n = 134`): `both_ok = 119`, `sel_ok/ref_wrong = 13`, `sel_wrong/ref_ok = 1`, `both_wrong = 1`
- `Moderate_Demented` (`n = 10`): `both_ok = 10` (`0` incorrect validation cases exist for either model)
- `Non_Demented` (`n = 480`): `both_ok = 454`, `sel_ok/ref_wrong = 12`, `sel_wrong/ref_ok = 13`, `both_wrong = 1`
- `Very_Mild_Demented` (`n = 336`): `both_ok = 321`, `sel_ok/ref_wrong = 7`, `sel_wrong/ref_ok = 7`, `both_wrong = 1`

---

## 3. Fixed 8-Sample Four-Class Paired Comparison (`gradcam_sanity_table.csv`)

Every image below uses non-identifying `sample_id` (`VAL_*`) and identical unaugmented `224×224` input preprocessing with fixed `[0, 1]` JET display scaling (`alpha = 0.45`). Target classes are explicitly separated:
- **`target_primary`:** Predicted class for each respective trained model (`Selected` and `No-Aug Ref`).
- **`target_alt` (Counterfactual Target on `Selected`):** `True:<class>` when `Selected` misclassified the image, or `2nd:<runner_up>` when `Selected` predicted correctly.

| `sample_id` | Outcome Category | `true_class` | `ref_pred` | `sel_pred` (`sel_softmax`, uncal.) | `target_primary` | `target_alt` | `r_vs_no_aug` | `r_vs_alt_target` | `r_vs_top_rand` | `rho_vs_top_rand` | `r_vs_full_rand` | `rho_vs_full_rand` | `map_status` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `VAL_MOD_OK_1` | `both_correct` | Moderate Demented | Moderate Demented | Moderate Demented (`1.0`) | Moderate Demented | `2nd:Non Demented` | `0.7793` | `-0.4668` | `0.2185` | `0.3584` | `0.4506` | `0.4236` | `valid_finite_non_trivial` |
| `VAL_MILD_OK_1` | `both_correct` | Mild Demented | Mild Demented | Mild Demented (`0.9967`) | Mild Demented | `2nd:Very Mild Demented` | `0.3610` | `-0.4964` | `-0.0691` | `-0.0197` | `NaN` | `NaN` | `valid_finite_non_trivial` |
| `VAL_NON_OK_1` | `both_correct` | Non Demented | Non Demented | Non Demented (`0.9385`) | Non Demented | `2nd:Very Mild Demented` | `0.8465` | `0.3465` | `-0.0182` | `0.0958` | `-0.1091` | `0.0601` | `valid_finite_non_trivial` |
| `VAL_VM_OK_1` | `both_correct` | Very Mild Demented | Very Mild Demented | Very Mild Demented (`0.933`) | Very Mild Demented | `2nd:Non Demented` | `0.5614` | `-0.0025` | `0.5186` | `0.5080` | `-0.2326` | `-0.2387` | `valid_finite_non_trivial` |
| `VAL_MILD_DIFF` | `selected_correct / ref_wrong` | Mild Demented | Non Demented | Mild Demented (`0.898`) | Mild Demented (sel) / Non Demented (ref) | `2nd:Non Demented` | `0.2573` | `0.0340` | `-0.4030` | `-0.4581` | `NaN` | `NaN` | `valid_finite_non_trivial` |
| `VAL_VM_DIFF` | `selected_correct / ref_wrong` | Very Mild Demented | Non Demented | Very Mild Demented (`0.9998`) | Very Mild Demented (sel) / Non Demented (ref) | `2nd:Non Demented` | `-0.2153` | `-0.3030` | `0.4821` | `0.4497` | `0.0865` | `0.0362` | `valid_finite_non_trivial` |
| `VAL_VM_ERR` | `selected_wrong / ref_correct` | Very Mild Demented | Very Mild Demented | Mild Demented (`0.7249`) | Mild Demented (sel) / Very Mild Demented (ref) | `True:Very Mild Demented` | `0.4949` | `-0.5412` | `0.0554` | `0.0361` | `NaN` | `NaN` | `valid_finite_non_trivial` |
| `VAL_NON_ERR` | `both_wrong` | Non Demented | Very Mild Demented | Very Mild Demented (`0.9464`) | Very Mild Demented | `True:Non Demented` | `0.8608` | `0.4514` | `0.5162` | `0.5808` | `0.0111` | `0.2049` | `valid_finite_non_trivial` |

*Note:* Probability values (`sel_softmax`) are **uncalibrated softmax** scores per the Stage 07 gate (`NOT_READY_BLOCKED`).

---

## 4. Sanity Checks (Adebayo et al., NeurIPS 2018) — Candid Assessment

| Check | Aggregate Result | Observed Behavior & Interpretation |
| :--- | :--- | :--- |
| **Target-Class Sensitivity** (`target_primary` vs. `target_alt`) | `mean_r_vs_alt_target = -0.1223` | Switching target class changes or inverts the saliency pattern strongly on several cases (e.g., `r = -0.5412` on `VAL_VM_ERR` when comparing predicted `Mild Demented` vs. `True:Very Mild Demented`; `r = -0.4964` on `VAL_MILD_OK_1`), indicating class-discriminative gradient dependence rather than pure class-agnostic edge detection. |
| **Top-Block Parameter Randomization** (`layer4 + fc` reset, seed `777`) | `mean_r = 0.1626`, `mean_rho = 0.1939` | Five of eight cases exhibit negative or near-zero correlation (`-0.4030` to `0.2185`), while three (`VAL_VM_OK_1`: `0.5186`, `VAL_VM_DIFF`: `0.4821`, `VAL_NON_ERR`: `0.5162`) retain moderate positive overlap due to shared `7×7` coarse central FOV bias from intact early blocks (`conv1`–`layer3`). |
| **Full-Model Parameter Randomization** (all weights reset, seed `999`) | `mean_r = NaN`, `mean_rho = NaN` | On `3/8` cases (`VAL_MILD_OK_1`, `VAL_MILD_DIFF`, `VAL_VM_ERR`), random weights yield strictly negative pre-ReLU weighted feature sums across `7×7`, collapsing to an all-zero constant map (`cosine = 0.0`, `pearson_r = NaN`, e.g., `VAL_VM_ERR` `mae = 0.2763`). On the remaining `5/8` non-trivial cases, `r` ranges from `-0.2326` (`VAL_VM_OK_1`) to `0.4506` (`VAL_MOD_OK_1`), with `VAL_NON_ERR` at `r = 0.0111` (`rho = 0.2049`, `cosine = 0.483`). |
| **Cross-Input Baseline Overlap** (6 sampled pairs vs. `VAL_MOD_OK_1`) | `mean_r_cross_input_pairs = 0.6826` | Distinct validation inputs correlate at `r = 0.3465` (`VAL_MOD_OK_1` vs. `VAL_VM_ERR`, `cosine = 0.7306`) up to `r = 0.8340` (`VAL_MOD_OK_1` vs. `VAL_MILD_DIFF`, `cosine = 0.9383`). Standardized black-bordered axial brain framing combined with coarse `7×7` upsampling induces high baseline spatial overlap across unrelated scans. |

---

## 5. Methodological Boundaries: Prediction Correctness vs. Map Stability vs. Anatomical Localization

1. **Prediction Correctness (`unaugmented val_accuracy = 97.50%` for `raw_rot5_seed17`):** Correct or incorrect classification does not guarantee meaningful visual attribution. Notice that `VAL_NON_ERR` (both models wrong) shows high cross-model map agreement (`r_vs_no_aug = 0.8608`) because both models share similar spurious/class patterns for `Very Mild Demented`, whereas `VAL_VM_DIFF` (selected right, ref wrong) diverges (`r = -0.2153`).
2. **Map Stability & Sanity:** Target-class and randomization tests confirm that ResNet-18 `layer4[-1]` Grad-CAM depends on learned top-layer weights and the chosen logit (`mean r = -0.1223` across target switch), **but** coarse `7×7` resolution and shared centered axial geometry yield high cross-input baseline correlation (`mean r = 0.6826`), moderate partial overlap under `layer4+fc` randomization on some images (`~0.48–0.52`), and occasional empty-ReLU maps under full weight randomization (`3/8` `NaN`).
3. **Anatomical Localization (UNMEASURABLE):** This dataset contains **zero** expert-annotated segmentation masks, bounding boxes, or anatomical ROI coordinates (and no patient/exam IDs). Therefore, anatomical localization accuracy and clinical biomarker plausibility (e.g., medial temporal lobe, hippocampus, or ventricles) **cannot be measured or claimed** from these heatmaps. Grad-CAM outputs on this model must be presented strictly as **coarse `7×7` model-evidence visual overlays**, never as diagnostic or anatomical localization evidence.

---

## 6. Reproducible Artifacts

- Comparison Panel (8×6 grid): [gradcam_sanity_panel.png](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_panel.png)
- Tabular Summary CSV: [gradcam_sanity_table.csv](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_table.csv)
- Full Metrics JSON: [gradcam_sanity_results.json](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_results.json)
- Evaluation Script: [validate_gradcam_sanity.py](file:///C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/src/evaluation/validate_gradcam_sanity.py)

![Stage 08 Grad-CAM Validation and Sanity Panel](C:/SHARAN%20PROJECTS/BRAINSCOPE-XAI-stage04/results/continuation/stage08_gradcam_validation_2026-12-07/gradcam_sanity_panel.png)
