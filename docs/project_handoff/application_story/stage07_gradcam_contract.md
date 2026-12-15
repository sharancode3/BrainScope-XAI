# Stage 07 Output-Field & Grad-CAM Semantics Contract

**Inspected Branch / Worktree:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-app` (`phase3-storytelling-ui` based on `ae476db955202909c7187be458c9f71bb38cef3e`)  
**Primary Sources Verified:** `src/explainability/gradcam.py`, `src/inference/input_pipeline.py`, `src/inference/pipeline.py`, `results/continuation/stage08_gradcam_validation_2026-12-07/stage08_gradcam_method_report.md`

---

## 1. Per-Field Mapping (`POST /api/analyze`)

| Field / Source | Producer (`file:line`) | Representation & Geometry | Encoding / Delivery | Error / Missing Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Client Local Preview (`state.previewUrl`)** | Browser `URL.createObjectURL(selectedFile)` | Unmodified uploaded image (`orig_w x orig_h`), original format, no heatmap | Local blob URL (revoked on reset/replace) | UI shows `"Original image preview unavailable"` without reusing any prior scan |
| **`preprocessing.original` & `models.baseline.visualizations.original_b64`** | `raw_image_to_tensor()` + `encode_image_base64(raw_rgb)` (`input_pipeline.py:34-40`, `pipeline.py:479-480`) | **Resized** `224 x 224 x 3` uint8 grayscale-replicated RGB (`GRAY2RGB` + `PIL.Resize BILINEAR`), pre-normalization. *(Not unresized upload; do NOT call it "Grad-CAM before preprocessing".)* | Base64 JPEG (`q=92`) `data:image/jpeg;base64,...` | Not treated as pre-preprocessing Grad-CAM; Panel 1 uses client `state.previewUrl` |
| **`models.baseline.visualizations.preprocessed_b64`** | `_build_entry()` (`pipeline.py:310, 352`) on `raw_rgb` | Model-prepared `224 x 224 x 3` uint8 RGB display representation prior to `ToTensor() + ImageNet Normalize` (`[0.485,0.456,0.406]` / `[0.229,0.224,0.225]`). Normalized `float32` tensor itself is not returned. | Base64 JPEG (`q=92`) `data:image/jpeg;base64,...` | If absent/invalid `data:image/` URI, Panel 2 shows explicit unavailability notice + text-only transform summary |
| **`models.baseline.visualizations.heatmap_b64`** | `_run_verified_ensemble()` (`pipeline.py:424-445`) + `_build_entry()` (`pipeline.py:305-311, 353`) | `layer4[-1]` (`7x7`) Grad-CAM computed per seed (`17, 42, 2026`) for ensemble `argmax` predicted class `pred_idx`, bilinear-upsampled `224x224`, seed-mean averaged, min-max normalized `(cam - min) / (max + 1e-8)` to `[0, 1]`, `uint8(255*cam)`, `cv2.COLORMAP_JET` -> RGB (`224 x 224 x 3`) | Base64 JPEG (`q=92`) `data:image/jpeg;base64,...` (server also saves `heatmap_baseline.png`, hidden from UI) | If missing/non-`data:image/`/corrupt decode, Panel 3 fails cleanly to unavailability notice without keeping any previous map |
| **`models.baseline.visualizations.overlay_b64`** | `_build_entry()` (`pipeline.py:308, 312, 354`) | `cv2.addWeighted(prep_rgb, 0.6, colored_heatmap_rgb, 0.4, 0)` — fixed `60%` prepared RGB + `40%` JET heatmap (`224 x 224 x 3` uint8) | Base64 JPEG (`q=92`) `data:image/jpeg;base64,...` (server also saves `overlay_baseline.png`, hidden from UI) | At default `40%` opacity shows `overlay_b64`; custom slider `0%–80%` composites returned `preprocessed_b64` + `heatmap_b64` via linear opacity without altering pixels or running Grad-CAM in JS |
| **`models.he` / `models.clahe` `visualizations.*`** | `pipeline.py:539-578`, `_fallback_reference_entry` (`pipeline.py:362-397`) | Separate archived legacy checkpoints (`resnet18_he.pth` / `resnet18_clahe.pth`) on `HE` / `CLAHE(2.0, 8x8)` inputs for each reference model's own predicted class. **Warning:** on error, `_fallback_reference_entry` puts `orig_b64` into `heatmap_b64`/`overlay_b64` alongside `"error"`! | Base64 JPEG (`q=92`) data URIs | Must gate on `ref && !ref.error && ref.predicted_index >= 0`; display only behind collapsed optional disclosure labeled **archived non-voting reference** |

## 2. Stage 08 Sanity Report Findings Confirmed (`stage08_gradcam_method_report.md`)

- **Hook Lifecycle:** `GradCAM.generate()` uses `try / finally: hook.remove()` (`0` dangling hooks).
- **Target-Class Dependence:** Switching target class across `8` validation cases produced `mean_r_vs_alt_target = -0.1223` (`-0.5412` on `VAL_VM_ERR`).
- **Parameter Randomization (`Adebayo et al.`):**
  - Randomizing `layer4 + fc` (`seed 777`): `mean r = 0.1626`, `mean rho = 0.1939` (`3/8` cases retained `0.48–0.52` overlap from shared `7x7` spatial framing in intact early blocks).
  - Full-model randomization (`seed 999`): `3/8` cases collapsed to constant zero (`NaN` correlation) due to post-ReLU negative pre-sums; `mean r = NaN`.
- **Cross-Input Baseline Overlap:** Unrelated validation scan pairs correlated at `mean r = 0.6826` (`cosine = 0.73–0.94`) due to coarse `7x7` resolution and uniform axial borders.
- **Unmeasurable Anatomical Localization:** **`0` radiologist ROI masks** and **`0` Dice/IoU localization scores** exist in this project. Heatmaps are strictly exploratory relative attribution, never biomarkers or clinical localization.
