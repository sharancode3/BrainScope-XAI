# Continuation plan and current evidence

Working copy: `BrainX` (contains two local UI commits beyond `origin/main`; clean before this continuation). The sibling `BrainScope_XAI_remote` is an older copy and is left untouched.

Fixed manifest: `Dataset/splits/splits.csv`, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Counts: 4,480 train, 960 validation, 960 test. Do not regenerate, reorder, or edit it. Existing images, checkpoints, and result folders remain in place.

## Phase 1 — Protect data and correct claims

- [x] Check both Git states and record the fixed split checksum and counts.
- [x] Correct the audit claim: 543 cross-split groups share an equal coarse dHash; visual duplication and common subjects were not verified.
- [x] State subject overlap is unknown and test images were previously consulted.
- [x] Make the audit runner read only with respect to the split and write reruns to fresh folders.

## Phase 2 — Match the input pipeline

- [x] Checked the selected training recipe: labels 0–3 map to Mild, Moderate, Non, Very Mild; cv2 grayscale decode, RGB replication, PIL resize to 224×224, tensor conversion, ImageNet normalization. Corrected the former app's OpenCV resize mismatch in Phase 6.
- [x] Confirm Stage 4 train transform alone uses ±5° rotation; validation and Stage 7 test transforms are deterministic.
- [x] Verify the available frozen checkpoint against all 960 archived seed 17 validation predictions: 0 class disagreements, mean absolute probability difference 0.0000404 (CPU versus archived GPU arithmetic).

The older `src/data/dataset.py` still defaults to ±10° training rotation for legacy scripts. It is not the dataset class used for the selected Stage 4 runs. The selected app uses `src/inference/input_pipeline.py`.

## Phase 3 — Reconcile existing ablations

- [x] Existing preprocessing comparison covers raw, HE, and CLAHE 1.5/2.0/2.5 on the fixed split, ResNet-18 settings, and three seeds without augmentation.
- [x] Existing augmentation comparison covers no augmentation, ±5°, ±10°, and mild affine on raw/CLAHE. Raw + ±5° has the best recorded mean validation accuracy (96.91%), macro-F1 (97.66%), and balanced accuracy (97.69%).
- [x] Checked 12 archived conditions across seeds 17, 42, and 2026 for the same manifest checksum, ResNet-18, Adam, learning rate, batch size, and recorded augmentation. See `results/continuation/prior_ablation_verification.json`.
- [x] Reapplied CLAHE to all 5,440 train and validation images: clip 2.0 and 2.5 produced identical arrays on every image, so those settings are not distinct input arms here. Clip 1.5 differed from 2.0 on every image. See `results/continuation/clahe_distinctness_train_validation.json`.
- [x] Stop adding transformations: the tested alternatives do not consistently improve the validation result across seeds.

## Phase 4 — Resolve imbalance on the actual candidate

- [x] Compared the existing class-weighted raw + ±5° runs against unweighted loss and a balanced sampler, separately, across seeds 17, 42, and 2026.
- [x] Used train rows only for weights/sampling; saved all six new runs under `results/continuation/raw_rot5_imbalance/` without replacing archived experiments.

## Phase 5 — Freeze model and assess scores

- [x] Selected with validation accuracy, macro-F1, balanced accuracy, and per-class outcomes across seeds. Neither alternative improved macro-F1 in all three seeds; retained the class-weighted raw + ±5° seed 17 frozen checkpoint. See `results/continuation/raw_rot5_imbalance/validation_selection_report.md`.
- [x] Assessed validation softmax with 10-bin ECE, multiclass Brier score, and negative log likelihood as descriptive measures. No calibration model was fitted; the displayed softmax score is not a validated probability.

## Phase 6 — App and Grad-CAM

- [x] Connected the exact selected checkpoint and matching deterministic input pipeline. Removed older checkpoint metrics from the live result.
- [x] Used that checkpoint for live Grad-CAM. Trained a fresh no-augmentation reference and compared both checkpoints on the same eight unaugmented validation images, covering all four correctness categories.
- [x] Treated heatmaps as exploratory attribution, not proof of anatomical relevance.

## Phase 7 — Final verification and reporting

- [x] Checked API handlers, HTTP page and routes, four-class app inference, PDF output, Python/JavaScript syntax, Git whitespace, and split checksum. Browser automation expired before visual QA; the HTTP page and routes passed.
- [x] Reported validation-led selection, historical internal test as previously consulted, and the need for an independent subject-identified dataset for performance on new people. See `results/continuation/final_execution_report.md`.

Recorded internal test result for the current candidate: best 97.50% and three-run mean 96.56%. These numbers have already been consulted and must not guide another change.
