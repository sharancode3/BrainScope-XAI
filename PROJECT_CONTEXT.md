# BrainX-XAI Project Context Document

**Document purpose:** complete repository handoff and implementation reference.
**Branch:** `phase2`
**Commit:** `ceb314e38608eccee427ecb5c3cf0f58131fc15d` (`Prepare Phase 2 research continuation`)
**Generated:** 6 December 2026

> This file describes implemented and documented behavior in this checkout. It does not authorize diagnosis, patient triage, clinical deployment or prospective use. Most quantitative evidence is image-level or historical internal data. Synthetic reviewer UI and reader-study software from Phases 2.8-2.10 are not present on `phase2`.

## 1. Project Identity

BrainX-XAI is a local research demonstrator for 2D brain MRI image classification and exploratory explainability. The application accepts JPEG or PNG images, runs a validation-selected ResNet-18 checkpoint, separately runs archived HE and CLAHE reference checkpoints, generates Layer-4 Grad-CAM visualizations, and produces a research PDF report.

The project is not:

- a DICOM/PACS workstation;
- a native-volume or 3D MRI system;
- a calibrated probability system;
- a clinical diagnostic system;
- an ensemble or model-consensus system;
- an autonomous triage or referral tool;
- evidence of patient-level performance;
- a prospective or independently validated reader workflow;
- proof that Grad-CAM localizes anatomy.

The public application uses 2D decoded images only. It has no patient identification, examination linkage, series assembly, native scan geometry, morphometry, DICOM metadata review or clinical reporting workflow.

## 2. Repository Layout

```text
BrainX/
  BrainScope-XAI_Architecture_Guide.pdf
  BrainX-XAI_Phase1.pdf
  PHASE2_CHANGES.md
  PROJECT_CONTEXT.md
  README.md
  START_BRAINX.bat
  start_brainx.ps1
  STOP_BRAINX.bat
  stop.py
  run_app.py
  launcher.py
  frontend/
    index.html
    app.js
    styles.css
  src/
    api/app.py
    data/
    evaluation/
    explainability/
    inference/
    models/
    preprocessing/
    training/
  checkpoints/
  Dataset/
  results/
  test_system.py
```

Important top-level result areas include `results/audit/`, `results/baseline/`, `results/clahe/`, `results/he/`, `results/comparison/`, `results/evaluation/`, `results/experiments/`, `results/gradcam/`, `results/preprocessing/` and `results/continuation/`.

## 3. Fixed Data and Partition

The immutable split manifest is:

```text
Dataset/splits/splits.csv
SHA-256: d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab
```

The manifest contains the following image counts:

| Partition | Mild | Moderate | Non | Very Mild | Total |
|---|---:|---:|---:|---:|---:|
| Train | 627 | 45 | 2,240 | 1,568 | 4,480 |
| Validation | 134 | 10 | 480 | 336 | 960 |
| Previously consulted test | 135 | 9 | 480 | 336 | 960 |
| Total | 896 | 64 | 3,200 | 2,240 | 6,400 |

The manifest has image paths, class folder names and integer labels. It does not have:

- patient ID;
- examination ID;
- scan/series ID;
- site;
- scanner metadata;
- acquisition protocol;
- clinical reference provenance;
- diagnostic timing;
- adjudication evidence;
- clinical consent/waiver status;
- patient-disjoint proof.

Therefore, the 6,400 rows are images, not 6,400 patients. No exact split can establish patient independence. A recorded coarse dHash audit found 543 cross-split candidate groups, but visual duplication and patient overlap were not confirmed.

The test partition is previously consulted. It must not be represented as untouched independent evidence or used to tune, calibrate or debug the live model.

## 4. Dataset Label Mapping

The repository defines four integer model classes:

| Integer | Model/Dataset label | Folder |
|---:|---|---|
| 0 | Mild Demented | `Mild_Demented` |
| 1 | Moderate Demented | `Moderate_Demented` |
| 2 | Non Demented | `Non_Demented` |
| 3 | Very Mild Demented | `Very_Mild_Demented` |

These are dataset labels, not verified clinical diagnoses. The project does not supply an adjudicated mapping for MCI, dementia, cognitive status, scanner findings or time to diagnosis.

## 5. Primary Selected Model

`checkpoints/resnet18_frozen_winner.pth` is the live primary checkpoint.

Recorded SHA-256:

```text
6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f
```

The primary model is:

- Torchvision ResNet-18;
- ImageNet pretrained weights during training;
- four-class replacement fully connected head;
- trained on raw grayscale exports converted to RGB;
- training-only RandomRotation of +/-5 degrees;
- Adam optimizer;
- learning rate 0.0001;
- batch size 16;
- up to eight epochs;
- five-epoch patience;
- inverse-frequency class-weighted cross entropy;
- strict validation macro-F1 checkpoint selection.

Recorded class weights:

```text
Mild Demented:       1.7862838915470494
Moderate Demented:  24.88888888888889
Non Demented:        0.5000000000000000
Very Mild Demented:  0.7142857142857143
```

The frozen seed-17 run recorded:

- seed: 17;
- best epoch: 7;
- validation accuracy: 97.50%;
- validation macro-F1: 98.23%;
- validation balanced accuracy: 98.30%.

These validation values describe a partition used for model selection. They are not patient-level or independent-test estimates.

## 6. Exact Inference Pipeline

The public inference pipeline is implemented in `src/inference/input_pipeline.py` and `src/inference/pipeline.py`.

For JPEG/PNG bytes:

1. Decode bytes with OpenCV grayscale mode:
   `cv2.imdecode(..., cv2.IMREAD_GRAYSCALE)`.
2. Convert grayscale into RGB with channel replication.
3. Construct a PIL RGB image.
4. Resize using PIL bilinear resizing to exactly 224 x 224.
5. Convert to a PyTorch tensor.
6. Normalize with ImageNet statistics:
   - mean: `[0.485, 0.456, 0.406]`;
   - standard deviation: `[0.229, 0.224, 0.225]`.
7. Run the selected checkpoint with no training augmentations.
8. Apply softmax to four logits.
9. Choose the largest softmax score as the displayed dataset label.
10. Create selected-model Layer-4 Grad-CAM.
11. Run HE and CLAHE separately as archived references.
12. Save run assets and JSON under the run directory.

No random rotation or other augmentation is performed during inference.

## 7. Archive Reference Models

Two live reference checkpoints remain available:

| Reference | File | Preprocessing |
|---|---|---|
| Global HE | `checkpoints/resnet18_he.pth` | `cv2.equalizeHist(gray)` |
| CLAHE | `checkpoints/resnet18_clahe.pth` | CLAHE clip 2.0, tile grid 8 x 8 |

The HE and CLAHE checkpoints are separate archived inference models:

- they do not vote;
- they do not change the selected result;
- they do not change the selected PDF;
- they are not ensemble members;
- they are not substitutes for the selected primary model;
- they are not shown as a controlled filter-only experiment without caveats.

The older raw baseline checkpoint is archived rather than live. The public app continues to load only the selected raw model and separate HE/CLAHE references.

## 8. Public API

The public FastAPI application is `src/api/app.py`. It mounts the static frontend from `frontend/` and exposes these routes:

| Route | Method | Behavior |
|---|---|---|
| `/api/health` | GET | Reports service and model health, checkout identity, CUDA device and loaded models. |
| `/api/metrics` | GET | Reports fixed split, test provenance, classes and selected-model metrics. |
| `/api/download-phase1-report` | GET | Downloads the historical Phase 1 academic PDF. |
| `/api/sample-images` | GET | Returns three validation-gallery thumbnails per class. |
| `/api/analyze-sample` | POST | Allows analysis only for fixed validation gallery paths. |
| `/api/analyze` | POST | Uploads and analyzes JPEG/PNG bytes. |
| `/api/report/{run_id}` | GET | Generates or serves a single-run PDF report. |
| `/api/history` | GET | Returns up to 25 recent in-memory session history entries. |
| `/results/app_runs/*` | Static | Generated run assets. |
| `/results/comparison/*` | Static | Historical comparison assets. |
| `/results/evaluation/*` | Static | Historical evaluation assets. |
| `/results/gradcam/*` | Static | Historical Grad-CAM assets. |
| `/` | Static | Frontend. |

### Upload Validation

`POST /api/analyze` accepts only:

- `.jpg`;
- `.jpeg`;
- `.png`;
- PNG or JPEG file content;
- at most 10 MiB;
- at most 16 megapixels.

Unsupported extensions, invalid formats, corrupted bytes and oversized dimensions/images return clear HTTP 400/413 errors.

### Upload Samples

The sample endpoint reads only rows whose split is `validation` from `Dataset/splits/splits.csv`. It does not accept a previously consulted test partition path from the sample-analysis route. Other images must be uploaded through `/api/analyze`.

## 9. Public Frontend Feature Map

The frontend is in `frontend/index.html`, `frontend/app.js` and `frontend/styles.css`.

### Navigation

The desktop sidebar and mobile collapsed navigation expose four tabs:

1. Live MRI Analysis;
2. Grad-CAM Comparison;
3. Historical Internal Benchmarks;
4. Literature Review and Phase 2 Roadmap.

The sidebar has a collapse control. The top bar includes a historical PDF download link and local system telemetry.

### Live MRI Analysis

The live tab provides:

- drag-and-drop ingestion;
- file chooser for JPG/JPEG/PNG;
- 10 MiB and 16 megapixel limits;
- image preview and dimensions;
- clear-file action;
- fixed validation gallery chips for each class;
- disabled analyze action until a file or sample is selected;
- processing status;
- selected-model result banner;
- selected prediction;
- uncalibrated softmax percentages;
- separate HE and CLAHE result cards;
- selected-model PDF download;
- direct jump to the Grad-CAM tab;
- model comparison table;
- image preview modals;
- matrix/table rendering for the live result;
- reset behavior for repeated analyses.

The live interface distinguishes the selected model from archived references and explicitly labels softmax scores uncalibrated.

### Grad-CAM Studio

The Grad-CAM tab provides:

- selected-model input, heatmap and overlay;
- separate HE and CLAHE reference cards;
- three view modes:
  - overlay;
  - heatmap;
  - preprocessed input;
- selected heatmap opacity control;
- 0-100 percent overlay slider;
- selectable high-resolution image inspection;
- close-button and keyboard-accessible image dialogs;
- no automatic claim of anatomical localization.

When no live scan has been analyzed, the Grad-CAM studio shows an empty state directing the user to Live MRI Analysis.

### Historical Benchmark Tab

The benchmarks tab contains historical metrics and visual evidence, including:

- validation and test-era internal benchmarks;
- reported class metrics;
- historical confusion matrices;
- model metrics comparison images;
- selected and reference checkpoint provenance;
- explicitly internal/historical labels;
- prior test-partition caveats;
- patient independence caveats.

It must not be interpreted as an independent clinical benchmark or new-person performance.

### Roadmap Tab

The roadmap tab contains study and technical direction sections for:

- patient-level Phase 2 work;
- matched 2D comparisons;
- attention studies;
- volume studies;
- calibration;
- external evaluation;
- independent reader studies;
- Grad-CAM localization validation;
- governance, evidence and clinical limitations.

These are plans or blocked protocols, not completed clinical capabilities.

## 10. Per-Run Artifacts

Each public analysis creates a unique run ID and directory.

Default run directory:

```text
results/app_runs/run_<timestamp>_<uuid>/
```

`BRAINX_RUNS_DIR` can redirect generated run output.

Typical selected-run files:

- `analysis.json`;
- `original_raw.png`;
- `prep_selected.png`;
- `heatmap_selected.png`;
- `overlay_selected.png`;
- `prob_chart.png`;
- `<run_id>_report.pdf`.

The API keeps up to 25 analysis summaries in memory for `/api/history`. History is not a persistent database.

## 11. Research PDF Report

The report generator is `src/inference/report_generator.py`.

The per-run PDF includes:

- run ID;
- timestamp;
- device;
- filename;
- dimensions;
- backbone name;
- selected result;
- selected model preprocessing;
- predicted dataset label;
- all four uncalibrated softmax values;
- historical selected validation accuracy and macro-F1;
- probability chart;
- raw input image;
- selected heatmap;
- selected overlay;
- exploratory interpretation text;
- research-use and limitation disclaimer;
- Grad-CAM caveat.

The PDF does not include HE or CLAHE reference outputs. It reports the selected model only. PDF output is `application/pdf` and filename `BrainX_Analysis_<run_id>.pdf`.

The historical Phase 1 PDF remains available through `/api/download-phase1-report` and is explicitly historical. The historical PDF is not updated or rewritten by normal app reports.

## 12. Grad-CAM Implementation

Grad-CAM is implemented in `src/explainability/gradcam.py`.

It:

1. registers a forward hook on `layer4[-1]`;
2. runs the model forward;
3. chooses the highest-logit class unless a target is supplied;
4. computes gradients of the target logit against final-block activations;
5. averages spatial gradients by channel;
6. weights activations by the resulting importance weights;
7. sums and applies ReLU;
8. bilinearly resizes to input resolution;
9. normalizes the final map to [0,1].

The hook is removed in a `finally` block.

The project has no clinical anatomical annotation, expert heatmap localization study, region overlap metric or localization ground truth. Its maps are exploratory class attributions.

## 13. Training and Ablation History

The training pipeline includes scripts for stages 1-7 and variant training:

- `src/training/train.py`;
- `src/training/stage2_baseline.py`;
- `src/training/stage3_preprocessing.py`;
- `src/training/stage4_augmentation.py`;
- `src/training/stage5_imbalance.py`;
- `src/training/stage6_optimization.py`;
- `src/training/train_he.py`;
- `src/training/train_clahe.py`;
- `src/evaluation/stage7_final_test_evaluation.py`.

### Stage 1: data audit

The audit repaired or validated paths and reported file integrity, coarse dHash candidate groups and exact-byte duplicate status. It did not establish patient-level independence.

### Stage 2: baseline reproducibility

The baseline compared raw models with legacy rotations across fixed seeds and identified reproducibility and variance problems. It did not demonstrate patient-level generalization.

### Stage 3: preprocessing ablation

Compared raw, global HE and CLAHE values. Three CLAHE settings were recorded, but a continuation pixel comparison showed clip 2.0 and 2.5 produced identical arrays on all 5,440 train/validation images.

### Stage 4: augmentation ablation

Compared no augmentation, +/-5 degrees, +/-10 degrees and affine transformations on raw and CLAHE inputs. Raw +/-5 degrees ranked first on the recorded mean validation metrics.

### Stage 5: imbalance and stability

Compared inverse-frequency class weights, unweighted cross entropy and balanced sampling on the actual raw +/-5 candidate across three seeds. The class-weighted strategy was retained under the existing guardrails.

### Stage 6: pipeline optimization

Ranked configurations using the fixed validation split and per-seed safeguards. It did not reopen the previously consulted test partition for selection.

### Stage 7: historical internal test

Performed historical frozen-candidate evaluation on 960 images already previously consulted. Reported values are in archived historical reports and must not be presented as a pristine holdout or untouched independent test.

## 14. Preprocessing and Augmentation

Selected training preprocessing:

- cv2/OpenCV grayscale decode;
- replicate channels;
- PIL resizing to 224 x 224;
- torchvision tensor conversion;
- ImageNet normalization;
- random rotation +/-5 degrees during training only.

Inference:

- cv2 grayscale decode;
- channel replication;
- PIL bilinear resize;
- tensor conversion;
- ImageNet normalization;
- no random augmentation.

HE inference:

- cv2 grayscale equalization;
- RGB and normalized tensor conversion;
- archived HE checkpoint.

CLAHE inference:

- OpenCV CLAHE clip 2.0, tile grid 8 x 8;
- RGB and normalized tensor conversion;
- archived CLAHE checkpoint.

## 15. Model Selection and Guardrails

The repository records a fixed selection rule:

- improve validation macro-F1 on every seed;
- do not reduce validation accuracy or balanced accuracy;
- do not lose more than 2 percentage points in class recall or F1;
- do not lose Moderate Demented recall.

Two later candidate configurations improved mean validation accuracy against a fresh matched control but failed unchanged guardrails:

- 12 epochs: mean accuracy increase 0.66 percentage points, but seed 2026 macro-F1 did not improve and seed 42 Very Mild recall fell 2.68 points.
- weight decay 1e-4: mean accuracy increase 1.01 percentage points, but seed 2026 Very Mild recall fell 2.38 points.

Neither is promoted. The primary checkpoint remains the frozen seed-17 weighted raw +/-5 model.

## 16. Accuracy and Reliability Records

Historical raw +/-5 three-seed validation mean accuracy:

```text
96.91%
```

Fresh matched control mean accuracy:

```text
95.87%
```

The difference is approximately -1.04 percentage points. The saved historical/fresh predictions differ at seed 17, 42 and 2026. The cause remains unresolved; it is not attributed to the Quadro T2000.

Related caveats:

- only seeds 17, 42 and 2026;
- selection used validation data;
- patient independence unknown;
- no calibrator fitted;
- no approved threshold;
- no patient-level confidence intervals;
- no independent external cohort;
- no prospective reader trial;
- no clinical sensitivity guarantee;
- only ten validation Moderate images and nine historical test Moderate images;
- historical runtime details and missing per-run checkpoints prevent exact cross-platform replay for all seeds.

Reliability utilities provide image-level and optional group-level analysis. They support fixed bins, multiclass Brier, negative log likelihood, ECE, class metrics and synthetic selective-risk checks. They do not establish calibration or clinical deferral safety.

## 17. Launch and Stop

### Supported public website start

The README-supported command is:

```powershell
cd E:\Sarthak\MiniProject\BrainX
python run_app.py
```

`run_app.py` delegates to `launcher.py`. The default localhost port is 8000. Override it with:

```powershell
$env:BRAINX_PORT='8877'
python run_app.py
```

Current project-run evidence also used port 8877:

```text
http://127.0.0.1:8877/
```

Windows launcher:

```powershell
.\START_BRAINX.bat
```

or:

```powershell
.\start_brainx.ps1
```

Direct Uvicorn alternative:

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8877
```

Generated run output can be redirected:

```powershell
$env:BRAINX_RUNS_DIR='E:\Sarthak\MiniProject\BrainX\results\my_smoke_runs'
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8877
```

### Stop

Use:

```powershell
.\STOP_BRAINX.bat
```

`stop.py` checks the configured BrainX health endpoint and process ownership before attempting to stop the listener. It does not use a destructive blanket process kill.

## 18. Public Frontend Data Flow

1. Page loads and calls `/api/health`.
2. It calls `/api/sample-images` for validation thumbnails.
3. User uploads a file or chooses a validation sample.
4. The frontend disables invalid/empty state and sends `POST /api/analyze` or `POST /api/analyze-sample`.
5. The API validates the upload or sample path.
6. The inference engine decodes and transforms the image.
7. The selected checkpoint and two references run.
8. The result includes scores and Grad-CAM base64 assets.
9. The frontend renders selected/reference cards and maps.
10. The PDF endpoint generates or returns the selected report PDF.
11. History is stored only in the server-side session deque.

The public frontend does not expose the synthetic reviewer UI. There is no public navigation link to a reader-study interface on `phase2`.

## 19. Frontend Responsive Behavior

The frontend uses a fixed sidebar and responsive workspace layout:

- desktop collapsible sidebar;
- desktop top bar and breadcrumb;
- mobile sidebar/toggle behavior;
- wrap-safe cards and tables;
- upload preview;
- mode controls;
- range opacity control;
- zoom dialog;
- sample chips;
- status and processing banners;
- model and reference result grids.

The project has browser checks and screenshots in historical `results/continuation/` evidence. Current browser behavior should be rechecked after frontend changes.

## 20. Test Suite and Verification Assets

Major focused test modules include:

- `src/evaluation/test_reference_failure_isolation.py`;
- `src/evaluation/test_reliability.py`;
- `src/evaluation/test_phase2_manifest_validator.py`;
- `src/evaluation/test_phase2_volume_qc.py`;
- `src/evaluation/verify_prior_ablations.py`;
- `src/evaluation/verify_selected_checkpoint.py`;
- `test_system.py`.

Useful smoke scripts:

- `src/evaluation/smoke_api.py`;
- `src/evaluation/smoke_selected_app.py`;
- `src/evaluation/run_phase27_validation_appendix.py`;
- `src/evaluation/summarize_accuracy_tuning.py`.

Typical verification commands:

```powershell
python -m unittest src.evaluation.test_reliability src.evaluation.test_phase2_manifest_validator src.evaluation.test_phase2_volume_qc src.evaluation.test_reference_failure_isolation -v

python src/evaluation/smoke_selected_app.py
python src/evaluation/smoke_api.py
node --check frontend/app.js
git diff --check
```

Tests should use generated fixtures or the fixed validation gallery where explicitly allowed. They must not reopen or use the previously consulted test partition as independent evidence.

## 21. Phase 2 Research Status

### Completed or prepared

- claim and study-definition correction;
- data-readiness and governance inventory;
- patient-manifest schema and synthetic manifest validator;
- frozen baseline contract;
- attention protocol design;
- volume geometry and metadata-only QC protocol;
- reliability utilities and archived-validation descriptive appendix;
- public demonstrator XAI verification;
- accuracy-tuning audit.

### Not completed

- real patient cohort acquisition;
- approved storage and governance;
- stable patient/exam/series linkage;
- patient-disjoint partitions;
- verified clinical reference definitions;
- independent external cohort;
- independent reader study;
- patient-level calibration;
- independent expert region annotations;
- prospective evaluation;
- clinical usefulness claim;
- clinical deployment;
- secure real-study platform.

The synthetic reviewer work was removed from `phase2`. It is not part of the branch or public app.

## 22. Grad-CAM and Biomarker Boundary

The public Grad-CAM maps are:

- class-specific;
- model-specific;
- generated from the final convolutional residual block;
- gradient-derived attribution;
- not anatomical masks;
- not verified lesion, atrophy or ventricular localization;
- not a biomarker measurement;
- not suitable for diagnosis or clinical urgency.

Independent, blinded expert annotations and prespecified localization metrics would be required for any future anatomical-localization claim.

## 23. Existing Evidence Reports

The repository contains multiple continuation folders:

- `results/continuation/phase2_1_study_definition_20261127/`;
- `results/continuation/phase2_2_data_readiness_20261127/`;
- `results/continuation/phase2_3_baseline_20261127/`;
- `results/continuation/phase2_4_website_xai_20261127/`;
- `results/continuation/phase2_5_attention_20261127/`;
- `results/continuation/phase2_6_volume_20261127/`;
- `results/continuation/phase2_7_uncertainty_20261127/`;
- `results/continuation/accuracy_tuning_20261127/`;
- `results/continuation/raw_rot5_imbalance/`.

Additional historical evidence remains in:

- `results/audit/`;
- `results/baseline/`;
- `results/clahe/`;
- `results/he/`;
- `results/comparison/`;
- `results/evaluation/`;
- `results/experiments/`;
- `results/gradcam/`;
- `results/preprocessing/`.

These reports are not clinical evidence unless a future approved study creates independent patient-level evidence.

## 24. Git and Branch History

Before continuation work, the local checkout was at commit `ee21ca5`.

The local `phase2` branch contains the continuation work and the requested change history. The commit is:

```text
ceb314e38608eccee427ecb5c3cf0f58131fc15d
Prepare Phase 2 research continuation
```

Remote status:

- upstream: `https://github.com/sharancode3/BrainScope-XAI.git`;
- remote `main` and local `main` point to the original checkout commit `ee21ca5` for this branch history;
- remote `phase2` points to `ceb314e38608eccee427ecb5c3cf0f58131fc15d`;
- remote `main` has since received separate newer commits and is not incorporated into `phase2`.

Do not push to `main`. New work should use a new branch or be reviewed before integration into `phase2`.

## 25. Change Ownership and Preservation

The worktree and repository include extensive pre-existing modifications and untracked continuation artifacts. A handoff should preserve:

- original 6,400 images;
- fixed split manifest;
- selected checkpoint;
- HE and CLAHE checkpoints;
- archived PDF;
- historical reports;
- archived predictions;
- public frontend/API source;
- continuation evidence folders;
- user-authored changes not made for this document.

Generated runtime uploads and temporary app-run folders can remain ignored unless they are needed for a verified report. The repository's existing `.gitignore` excludes runtime app runs and continuation checkpoint backups.

## 26. Reproducible External-Customer Handoff Summary

A future technical reviewer should receive:

- this document;
- `PHASE2_CHANGES.md`;
- `README.md`;
- `Dataset/splits/splits.csv` and SHA-256;
- `checkpoints/resnet18_frozen_winner.pth` and hash;
- `src/inference/input_pipeline.py`;
- `src/inference/pipeline.py`;
- `src/models/resnet.py`;
- `src/explainability/gradcam.py`;
- `src/api/app.py`;
- `frontend/`;
- `src/inference/report_generator.py`;
- Phase 2.1-2.7 status/evidence folders;
- tuning and causal-audit evidence;
- testing and smoke scripts;
- this project's honest claim ledger and limitations.

A future clinical or patient study should additionally receive, but does not currently have:

- institutional authorization;
- ethics/consent determination;
- approved storage and access control;
- patient/exam/series identifiers;
- patient-disjoint partitions;
- clinical reference-label definitions;
- reference assessor provenance;
- qualified participating reviewers;
- independent custodian;
- registered protocol;
- approved sample size and harm margins;
- independent analysis code and locked artifact manifest.

## 27. Known Defects and Remaining Issues

Known project limitations include:

- subject independence is unknown;
- exact source-clinical label mapping is unresolved;
- Phase 1 test images were previously consulted;
- no patient-level calibration exists;
- no clinical threshold exists;
- no independent reader study exists;
- Grad-CAM localization is unvalidated;
- HE/CLAHE live checkpoints are archived references, not controlled new comparisons;
- the historical-versus-fresh accuracy difference is unresolved;
- the public app is a local research demonstrator;
- app history is in memory only;
- uploaded image/run state is not a durable clinical records system;
- no authentication or clinical access controls are established;
- browser review output is not retained in a real-study database;
- synthetic reviewer UI and reader-study software were removed by project request.

## 28. Short Project Statement

BrainX-XAI is a local, 2D MRI research demonstrator that runs a validation-selected ResNet-18 with separate archived HE/CLAHE references and exploratory Grad-CAM. It provides upload, validation-sample, analysis, comparison, historical benchmark, roadmap, zoom, report and launcher features. Its evidence is image-level and partly historical. It does not establish patient-level accuracy, clinical diagnosis, calibration, anatomical localization, reader benefit, referral safety or deployment readiness.
