# Stage 13 — Bounded Pretrained Architecture Comparison Report

**Report Date:** 2026-12-07  
**Experiment Scope:** **Image-level exploratory comparison on the fixed 70/15/15 manifest** (`Dataset/splits/splits.csv`, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`). **Zero test-split images were read, loaded, scored, or visualized (`test_partition_loaded = false`).** Because the 960-image validation split has guided many prior comparisons, all results below are **exploratory** and cannot establish clinical or patient-level efficacy or untouched-test generalization.

---

## 1. Environment, Weights Provenance, & Frozen Protocol (`frozen_protocol.json`)

- **Hardware & Runtime Environment:**
  - **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4.0 GB` VRAM)
  - **Software:** `Python 3.10.11`, `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `CUDA 12.4`, `cuDNN 90100`, `cudnn.deterministic = True`, `cudnn.benchmark = False`
  - **Transformer Package Inspection:** `timm` is **not** installed (`No module named 'timm'`). Following the dependency rule (*"Choose the compact transformer that is actually available in the project's dependencies; do not substitute a large ViT"*), `torchvision.models.swin_t` (`Swin-Tiny`, 27.52M params, native `224×224`, verified preflight at `1.734 GB` VRAM for `batch=16`) was selected without installing extra packages (`vit_b_16` at 86M+ params was excluded as a large ViT).
- **Cached Official ImageNet Weight Provenance (Zero Training From Scratch):**

| Architecture | Model Code | Parameters | Weight Identifier | Official PyTorch Source | Cached `.pth` SHA-256 | Head Replacement (`4` classes) |
|---|---|---:|---|---|---|---|
| **ResNet-18** *(Reference Control)* | `resnet18` | `11,178,564` | `ResNet18_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/resnet18-f37072fd.pth` | `F37072FD47E89C5E827621C5BAFFA7500819F7896BBACEC160B1A16C560E07EC` | `model.fc = nn.Linear(512, 4)` |
| **EfficientNet-B0** *(Candidate 1)* | `efficientnet_b0` | `4,012,672` | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth` | `7F5810BC96DEF8F7552D5B7E68D53C4786F81167D28291B21C0D90E1FCA14934` | `model.classifier[1] = nn.Linear(1280, 4)` |
| **Swin-Tiny** *(Candidate 2)* | `swin_t` | `27,522,430` | `Swin_T_Weights.IMAGENET1K_V1` | `https://download.pytorch.org/models/swin_t-704ceda3.pth` | `704CEDA373461B0A224FCDDDD75CD2A5E9F8064512ED47ADBDDEF7F343FD147B` | `model.head = nn.Linear(768, 4)` |

- **Matched Recipe (Protocol Frozen Before First Run):**
  - **Train / Val Splits:** Fixed `4,480 train` (`Mild=627`, `Mod=45`, `Non=2,240`, `Very Mild=1,568`) / `960 validation` (`Mild=134`, `Mod=10`, `Non=480`, `Very Mild=336`). Note: `Moderate_Demented` validation recall moves by **`10.0 pp` per image** (`support = 10`).
  - **Class Weights Recomputed from `train` Only:** `[1.7862838915470494, 24.88888888888889, 0.5, 0.7142857142857143]` (`max_diff = 0.0` vs. saved `raw_rot5_seed17/run_manifest.json`).
  - **Optimization & Transforms:** Raw 8-bit grayscale → RGB (`PIL`) → `Resize((224,224))` → training-only `RandomRotation(5)` (val deterministic/unaugmented) → ImageNet normalize; `Adam(lr=1e-4, weight_decay=0.0)`, `CrossEntropyLoss(weight=class_weights)`, `batch_size=16` (`grad_accum=1`, all 3 architectures fit on 4.0 GB VRAM), `max_epochs=8`, `patience=5`, no warmup/scheduler/label smoothing, seeds `[17, 42, 2026]`.

---

## 2. Cross-Seed Architecture Summary (`n = 960` Validation Images / Seed, Exploratory)

| Architecture | Params | Val Accuracy *(Mean ± SD)* | Val BalAcc *(Mean ± SD)* | Val Macro-F1 *(Mean ± SD)* | Uncalibrated NLL *(Mean ± SD)* | Uncalibrated Brier *(Mean ± SD)* | Moderate Recall `n=10` *(Mean ± SD)* | Very Mild Recall `n=336` *(Mean ± SD)* | Peak VRAM (GB) | Promotion Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`resnet18`** *(Matched Control)* | `11.18M` | **96.91% ± 1.11 pp** | **97.69% ± 1.02 pp** | **97.66% ± 0.87 pp** | `0.0891 ± 0.0264` | `0.0472 ± 0.0150` | **100.0% ± 0.0%** (`10/10`) | **96.33% ± 1.20 pp** | `0.598` | **RETAIN REFERENCE** |
| **`efficientnet_b0`** *(Candidate 1)* | `4.01M` | `95.17% ± 1.10 pp` | `96.07% ± 1.24 pp` | `96.43% ± 0.87 pp` | `0.1294 ± 0.0178` | `0.0734 ± 0.0129` | `100.0% ± 0.0%` (`10/10`) | `91.67% ± 3.51 pp` | `1.533` | **NOT PROMOTED** |
| **`swin_t`** *(Candidate 2)* | `27.52M` | `73.23% ± 10.07 pp` | `73.68% ± 3.75 pp` | `74.37% ± 8.46 pp` | `0.5929 ± 0.1423` | `0.3560 ± 0.0888` | `73.33% ± 11.55 pp` (`6–8/10`) | `68.95% ± 9.53 pp` | `2.184` | **NOT PROMOTED** |

*Provenance Highlight:* Under the identical environment, `resnet18_raw_rot5_seed17` reproduced historical `checkpoints/resnet18_frozen_winner.pth` **byte-for-byte** (`best_checkpoint_sha256 = 6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`, `936/960 = 97.50%` Val Acc, `98.23%` Macro-F1 at Epoch 7).

---

## 3. Per-Run Metrics, Denominators, Per-Class Rates, & Raw Confusion Matrices

### A. Overall Metrics & Checkpoints (`9` Immutable Runs)

| Run ID | Seed | Best Ep | Dur (s) | VRAM (GB) | Val Accuracy `(k/960)` | Val BalAcc | Val Macro-F1 | Val NLL *(Uncal.)* | Val Brier *(Uncal.)* | Checkpoint SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `resnet18_raw_rot5_seed17` | 17 | 7 | 221.1 | 0.512 | `97.50%` (`936/960`) | `98.30%` | `98.23%` | `0.0711` | `0.0370` | `6396b6c190af...` *(exact match to frozen winner)* |
| `resnet18_raw_rot5_seed42` | 42 | 8 | 254.6 | 0.557 | `97.60%` (`937/960`) | `98.24%` | `98.10%` | `0.0769` | `0.0402` | `806b1e01796c...` |
| `resnet18_raw_rot5_seed2026` | 2026 | 5 | 305.0 | 0.598 | `95.63%` (`918/960`) | `96.51%` | `96.66%` | `0.1193` | `0.0645` | `00182fbb7e72...` |
| `efficientnet_b0_raw_rot5_seed17` | 17 | 8 | 420.2 | 1.502 | `96.35%` (`925/960`) | `96.90%` | `97.26%` | `0.1117` | `0.0600` | `0042fd75db1b...` |
| `efficientnet_b0_raw_rot5_seed42` | 42 | 8 | 416.2 | 1.518 | `94.17%` (`904/960`) | `94.64%` | `95.53%` | `0.1473` | `0.0857` | `96c7207b349d...` |
| `efficientnet_b0_raw_rot5_seed2026` | 2026 | 8 | 429.0 | 1.533 | `95.00%` (`912/960`) | `96.65%` | `96.50%` | `0.1293` | `0.0746` | `c37d9683eebc...` |
| `swin_t_raw_rot5_seed17` | 17 | 8 | 952.9 | 2.078 | `81.67%` (`784/960`) | `76.37%` | `79.62%` | `0.4871` | `0.2855` | `8af4056e92fa...` |
| `swin_t_raw_rot5_seed42` | 42 | 7 | 886.4 | 2.184 | `62.08%` (`596/960`) | `69.39%` | `64.61%` | `0.7547` | `0.4557` | `3e23c7174b1f...` |
| `swin_t_raw_rot5_seed2026` | 2026 | 8 | 889.5 | 2.184 | `75.94%` (`729/960`) | `75.28%` | `78.88%` | `0.5370` | `0.3268` | `28dc83f1b169...` |

### B. Per-Class Precision / Recall (with Denominators) / F1 & Confusion Matrices (`[Mild, Mod, Non, VeryMild]`)

- **`resnet18` Seed 17:** Mild `P=98.51% (132/134), R=98.51% (132/134), F1=98.51%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=98.52% (466/473), R=97.08% (466/480), F1=97.80%` | VeryMild `P=95.63% (328/343), R=97.62% (328/336), F1=96.61%`  
  CM: `[[132, 0, 0, 2], [0, 10, 0, 0], [1, 0, 466, 13], [1, 0, 7, 328]]`
- **`resnet18` Seed 42:** Mild `P=96.35% (132/137), R=98.51% (132/134), F1=97.42%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=97.93% (472/482), R=98.33% (472/480), F1=98.13%` | VeryMild `P=97.58% (323/331), R=96.13% (323/336), F1=96.85%`  
  CM: `[[132, 0, 0, 2], [0, 10, 0, 0], [2, 0, 472, 6], [3, 0, 10, 323]]`
- **`resnet18` Seed 2026:** Mild `P=96.95% (127/131), R=94.78% (127/134), F1=95.85%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=96.44% (461/478), R=96.04% (461/480), F1=96.24%` | VeryMild `P=93.84% (320/341), R=95.24% (320/336), F1=94.53%`  
  CM: `[[127, 0, 2, 5], [0, 10, 0, 0], [3, 0, 461, 16], [1, 0, 15, 320]]`
- **`efficientnet_b0` Seed 17:** Mild `P=99.22% (127/128), R=94.78% (127/134), F1=96.95%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=96.69% (467/483), R=97.29% (467/480), F1=96.99%` | VeryMild `P=94.69% (321/339), R=95.54% (321/336), F1=95.11%`  
  CM: `[[127, 0, 2, 5], [0, 10, 0, 0], [0, 0, 467, 13], [1, 0, 14, 321]]`
- **`efficientnet_b0` Seed 42:** Mild `P=99.18% (121/122), R=90.30% (121/134), F1=94.53%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=92.67% (468/505), R=97.50% (468/480), F1=95.03%` | VeryMild `P=94.43% (305/323), R=90.77% (305/336), F1=92.56%`  
  CM: `[[121, 0, 6, 7], [0, 10, 0, 0], [1, 0, 468, 11], [0, 0, 31, 305]]`
- **`efficientnet_b0` Seed 2026:** Mild `P=95.04% (134/141), R=100.0% (134/134), F1=97.45%` | Mod `P=100.0% (10/10), R=100.0% (10/10), F1=100.0%` | Non `P=93.07% (470/505), R=97.92% (470/480), F1=95.43%` | VeryMild `P=98.03% (298/304), R=88.69% (298/336), F1=93.13%`  
  CM: `[[134, 0, 0, 0], [0, 10, 0, 0], [4, 0, 470, 6], [3, 0, 35, 298]]`
- **`swin_t` Seed 17:** Mild `P=79.31% (115/145), R=85.82% (115/134), F1=82.44%` | Mod `P=100.0% (6/6), R=60.0% (6/10), F1=75.00%` | Non `P=83.23% (422/507), R=87.92% (422/480), F1=85.51%` | VeryMild `P=79.80% (241/302), R=71.73% (241/336), F1=75.55%`  
  CM: `[[115, 0, 7, 12], [4, 6, 0, 0], [9, 0, 422, 49], [17, 0, 78, 241]]`
- **`swin_t` Seed 42:** Mild `P=44.40% (107/241), R=79.85% (107/134), F1=57.07%` | Mod `P=72.73% (8/11), R=80.0% (8/10), F1=76.19%` | Non `P=83.82% (285/340), R=59.38% (285/480), F1=69.51%` | VeryMild `P=53.26% (196/368), R=58.33% (196/336), F1=55.68%`  
  CM: `[[107, 1, 1, 25], [2, 8, 0, 0], [48, 0, 285, 147], [84, 2, 54, 196]]`
- **`swin_t` Seed 2026:** Mild `P=89.90% (89/99), R=66.42% (89/134), F1=76.39%` | Mod `P=100.0% (8/8), R=80.0% (8/10), F1=88.89%` | Non `P=83.67% (374/447), R=77.92% (374/480), F1=80.69%` | VeryMild `P=63.55% (258/406), R=76.79% (258/336), F1=69.54%`  
  CM: `[[89, 0, 2, 43], [2, 8, 0, 0], [1, 0, 374, 105], [7, 0, 71, 258]]`

---

## 4. Promotion Rule Evaluation & Interpretation

Under the predeclared promotion rule (`frozen_protocol.json`), **neither `efficientnet_b0` nor `swin_t` is promoted; `resnet18` is retained as the reference architecture**:
1. **`efficientnet_b0` Failures:** Macro-F1 lagged `resnet18` on all 3 seeds (`-0.97 pp`, `-2.57 pp`, `-0.15 pp`), mean validation accuracy fell `-1.74 pp`, mean balanced accuracy fell `-1.62 pp`, `Very_Mild_Demented` recall dropped `-2.08 pp`, `-5.36 pp`, and `-6.55 pp` across seeds `17/42/2026`, and `Mild_Demented` recall fell `-3.73 pp` (seed 17) and `-8.21 pp` (seed 42). Notice `best_epoch=8` across all 3 seeds, indicating `efficientnet_b0` had not converged within 8 epochs at Adam `lr=1e-4` without a tuned schedule.
2. **`swin_t` Failures:** Under the un-warmed, fixed 8-epoch Adam `lr=1e-4` CNN recipe, `swin_t` achieved `74.37% ± 8.46 pp` Macro-F1 (`-18.60 pp`, `-33.49 pp`, `-17.78 pp` across seeds vs. `resnet18`) and regressed `Moderate_Demented` recall (`6/10`, `8/10`, `8/10` = `-40 pp` / `-20 pp` / `-20 pp`). This reflects transformer data-efficiency and optimization requirements under a fixed 8-epoch CNN hyperparameter recipe; per Stage 13 rules, warmup, learning-rate scheduling, or extended training were **not** added mid-experiment and remain separate future hypotheses if ever explored later.

---

## 5. Saved Stage 13 Artifacts

- Training & Evaluation Script: [stage13_arch_benchmark.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/training/stage13_arch_benchmark.py)
- Frozen Protocol: [frozen_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage13_arch_comparison_2026-12-07/frozen_protocol.json)
- Per-Run Metrics Table: [stage13_per_run_metrics.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage13_arch_comparison_2026-12-07/stage13_per_run_metrics.csv)
- Aggregate & Promotion Summary: [stage13_comparison_summary.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage13_arch_comparison_2026-12-07/stage13_comparison_summary.json)
- 9 Immutable Run Folders (`run_manifest.json`, `history.csv`, `val_predictions.csv`, `checkpoints/best_model.pth`): `results/continuation/stage13_arch_comparison_2026-12-07/runs/{resnet18,efficientnet_b0,swin_t}_raw_rot5_seed{17,42,2026}/`
