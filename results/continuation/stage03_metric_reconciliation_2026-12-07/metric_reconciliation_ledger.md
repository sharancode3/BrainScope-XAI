# Stage 03 Read-Only Metric Reconciliation Ledger

- **Audit Date:** 2026-12-07
- **Branches & Sources Audited:** Checked-out `main` (`4bcbcb6`) saved artifacts under `results/experiments/` & `results/evaluation/`, and `origin/phase2` (`214e0a1`) saved artifacts under `results/continuation/accuracy_tuning_20261127/`, `raw_rot5_imbalance/`, and `phase2_3_baseline_20261127/`.
- **Integrity Constraint Followed:** Strict read-only verification of saved CSV prediction rows, run manifests, JSON summaries, and checkpoint SHA-256 digests. **Zero training ran, zero test images were loaded/evaluated, zero checkpoints changed, and zero existing reports were modified.**

---

## 1. Executive Answer: What Changed Between "97.5%" and "96.5%"?

Nothing degraded the frozen winner checkpoint (`checkpoints/resnet18_frozen_winner.pth`, SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`), which remains untouched and reproduces **936 / 960 = 97.50%** on both its validation split and the historical internal test split (0 label mismatches on `origin/phase2` replay). The perceived `"97.5% → 96.5%"` change conflates **single-seed vs. three-seed averages across distinct partitions and runs**:

1. **Seed 17 Validation (`97.50%`) vs. Seed 17 Internal Test (`97.50%`):** Both hit `936 / 960 = 97.5000%`, **but they measure two separate 960-image partitions** (`validation` used for selection vs. `test` as a previously consulted internal holdout).
2. **Historical 3-Seed Validation Mean (`96.91% ± 1.11 pp`) vs. 3-Seed Internal-Test Mean (`96.56% ± 1.20 pp`):** Seed 17 (`97.50%`) is the highest-scoring individual seed of three (`17, 42, 2026`). Averaging across all three seeds on the historical internal test set yields **`96.56% ± 1.20 pp`** (often rounded loosely to `~96.5%`), not a drop from `97.50%`.
3. **Phase 2 Quadro T2000 12-Epoch Candidate Validation Mean (`96.53% ± 0.61 pp`):** On the Quadro T2000 tuning batch, `raw_rot5_epochs12` averaged **`96.53%`** validation accuracy (vs. fresh Quadro T2000 control **`95.87% ± 0.89 pp`**, `-1.04 pp` below historical RTX 3050 validation `96.91%`), and was **rejected** by the per-class recall guardrail.
4. **Live App Note on Checked-Out `main`:** `src/inference/pipeline.py` on `main` currently points to legacy `checkpoints/resnet18_baseline.pth` (`e632bc26...`, historical benchmark `94.38%`), whereas `checkpoints/resnet18_frozen_winner.pth` (`6396b6c1...`) already sits on disk unused by `main`'s app (tracked for Stage 04 wiring).

---

## 2. Reconciled Metric Ledger (Recomputed Directly From Saved Prediction Rows)

All values below were independently recomputed from saved `val_predictions.csv` and `test_predictions_all_models.csv` rows and cross-checked against manifests and summary tables. **Abbreviations:** `Val` = `Dataset/splits/splits.csv` `validation` split (`n=960`: 134 Mild, 10 Mod, 480 Non, 336 Very Mild); `Pre-Consulted Test` = `Dataset/splits/splits.csv` `test` split (`n=960`: 135 Mild, 9 Mod, 480 Non, 336 Very Mild).

| Metric / Claim Reconciled | Candidate / Recipe | Split | Seed(s) & Scope | Device / Runtime Metadata | Denominator | Reported | Recomputed From Saved CSV Rows | Used For Selection? | Reconciliation Verdict | Primary Source Artifact(s) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Historical validation 3-seed mean** | `raw_rot5` (Class-Weighted Raw + ±5°, 8 ep) | `Val` | Seeds `17, 42, 2026` (Mean ± SD across 3 seeds) | `NVIDIA GeForce RTX 3050 Laptop GPU`; exact torch/CUDA versions **missing** | `960` images/seed (`2,880` seed-evals) | **96.91% Acc**, **97.66% Macro-F1**, **97.69% BalAcc** | **96.9097% ± 1.1138pp Acc**, **97.6617% ± 0.8729pp F1**, **97.6865% ± 1.0158pp BalAcc** | **Yes** | **Verified** | `results/experiments/augmentation_aggregates.csv`, `results/experiments/raw_rot5_seed{17,42,2026}/val_predictions.csv` |
| **Seed 17 validation (selected winner)** | `raw_rot5` (`best_epoch=7`) | `Val` | Seed `17` (Single run) | `NVIDIA GeForce RTX 3050 Laptop GPU`; runtime libs **missing** | `936 / 960` Val images (`Mod=10/10`) | **97.50% Acc**, **98.23% Macro-F1**, **98.30% BalAcc** | **97.5000% Acc**, **98.2291% Macro-F1**, **98.3025% BalAcc** (`VM rec=97.62%`) | **Yes** *(selected)* | **Verified** *(distinct partition from test)* | `results/experiments/raw_rot5_seed17/run_manifest.json`, `val_predictions.csv` |
| **Seed 42 validation** | `raw_rot5` (`best_epoch=8`) | `Val` | Seed `42` (Single run) | `NVIDIA GeForce RTX 3050 Laptop GPU`; runtime libs **missing** | `937 / 960` Val images (`Mod=10/10`) | `97.60% Acc`, `98.10% Macro-F1`, `98.24% BalAcc` | **97.6042% Acc**, **98.0994% Macro-F1**, **98.2429% BalAcc** (`VM rec=96.13%`) | Yes (3-seed pool) | **Verified** | `results/experiments/raw_rot5_seed42/run_manifest.json`, `val_predictions.csv` |
| **Seed 2026 validation** | `raw_rot5` (`best_epoch=5`) | `Val` | Seed `2026` (Single run) | `NVIDIA GeForce RTX 3050 Laptop GPU`; runtime libs **missing** | `918 / 960` Val images (`Mod=10/10`) | `95.63% Acc`, `96.66% Macro-F1`, `96.51% BalAcc` | **95.6250% Acc**, **96.6565% Macro-F1**, **96.5140% BalAcc** (`VM rec=95.24%`) | Yes (3-seed pool) | **Verified** | `results/experiments/raw_rot5_seed2026/run_manifest.json`, `val_predictions.csv` |
| **Seed 17 internal holdout test** | `raw_rot5_seed17` (`best_model.pth` / `resnet18_frozen_winner.pth`) | `Pre-Consulted Test` | Seed `17` (Single run) | Evaluated on RTX 3050 (`Stage 7`); runtime libs **missing** | `936 / 960` Test images (`Mod=9/9`) | **97.50% Acc**, **98.20% Macro-F1**, **98.31% BalAcc** | **97.5000% Acc**, **98.1970% Macro-F1**, **98.3052% BalAcc** (`VM rec=97.62%`) | **No** *(post-freeze)* | **Verified** *(separate partition from Seed 17 Val despite equal `936/960`)* | `results/evaluation/final_test_metrics_summary.csv`, `test_predictions_all_models.csv` |
| **Historical 3-seed internal-test mean** | `raw_rot5` (Frozen Winner recipe) | `Pre-Consulted Test` | Seeds `17, 42, 2026` (Mean ± SD across 3 seeds) | RTX 3050 (`Stage 7`); individual test counts `936, 931, 914` | `960` images/seed (`Mod=9/9, 9/9, 8/9`) | **96.56% ± 1.20pp Acc**, **96.58% Macro-F1**, **96.66% BalAcc** | **96.5625% ± 1.2013pp Acc**, **96.5763% ± 1.9693pp F1**, **96.6612% ± 2.6059pp BalAcc** | **No** *(post-freeze)* | **Verified** *(Seeds 42/2026 test: `96.9792%`, `95.2083%`)* | `results/evaluation/final_test_aggregates.csv`, `test_predictions_all_models.csv` |
| **Phase 2 fresh control 3-seed mean** | `raw_rot5_control` (Matched recipe, 8 ep) | `Val` | Seeds `17, 42, 2026` (Mean ± SD across 3 seeds) | `Quadro T2000`, Py `3.11.9`, Torch `2.6.0+cu124`, cv2 `4.8.0` | `960` images/seed (`Mod=10/10` all) | **95.87% ± 0.89pp Acc**, **96.91% ± 0.44pp F1**, **96.89% ± 0.46pp BalAcc** | **95.8681% ± 0.8859pp Acc**, **96.9106% ± 0.4427pp F1**, **96.8892% ± 0.4624pp BalAcc** | **Comparator only** (`accuracy_tuning`) | **Verified** *(Seeds `17/42/2026`: `96.7708% / 95.0000% / 95.8333%`)* | `origin/phase2:.../accuracy_tuning_20261127/run_summary.csv`, `val_predictions.csv` |
| **Phase 2 12-epoch candidate mean** | `raw_rot5_epochs12` (Max epochs 8→12) | `Val` | Seeds `17, 42, 2026` (Mean ± SD across 3 seeds) | `Quadro T2000`, Py `3.11.9`, Torch `2.6.0+cu124`, cv2 `4.8.0` | `960` images/seed (`Mod=10/10` all) | **96.53% ± 0.61pp Acc**, **97.40% ± 0.47pp F1**, **97.42% ± 0.38pp BalAcc** | **96.5278% ± 0.6104pp Acc**, **97.4032% ± 0.4671pp F1**, **97.4211% ± 0.3831pp BalAcc** | **Evaluated & REJECTED** | **Verified** *(Seed 42 Very Mild recall **`-2.68pp`**; Seed 2026 tied control `0.00pp` ΔF1)* | `origin/phase2:.../accuracy_tuning_20261127/comparison_summary.json`, `val_predictions.csv` |
| **Phase 2 weight-decay candidate mean** | `raw_rot5_wd1e-4` (Adam `wd=1e-4`, 8 ep) | `Val` | Seeds `17, 42, 2026` (Mean ± SD across 3 seeds) | `Quadro T2000`, Py `3.11.9`, Torch `2.6.0+cu124`, cv2 `4.8.0` | `960` images/seed (`Mod=10/10` all) | **96.88% ± 0.83pp Acc**, **97.50% ± 0.59pp F1**, **97.38% ± 0.58pp BalAcc** | **96.8750% ± 0.8333pp Acc**, **97.5026% ± 0.5949pp F1**, **97.3778% ± 0.5771pp BalAcc** | **Evaluated & REJECTED** | **Verified** *(Seed 2026 Very Mild recall **`-2.38pp`** `98.21% → 95.83%`)* | `origin/phase2:.../accuracy_tuning_20261127/comparison_summary.json`, `val_predictions.csv` |
| **Historical vs. Fresh Control Val Gap (`-1.04pp`)** | `raw_rot5` (`RTX 3050`) vs. `raw_rot5_control` (`Quadro T2000`) | `Val` | 3-seed mean comparison | Cross-device / cross-environment comparison | `960` images/seed | `-1.04pp` Acc gap (`96.91% → 95.87%`) | **`-1.0417pp`** Acc gap (`96.9097% → 95.8681%`); prediction mismatch real | Diagnostic audit only | **Metric Gap Verified; Root Cause `UNRESOLVED`** | `origin/phase2:.../causal_audit_report.md`, `causal_audit.json` |

### Related Context Check: `Stage 5` (`main`) vs. `raw_rot5_imbalance` (`origin/phase2`)
- **Stage 5 on `main` (`results/experiments/imbalance_aggregates.csv`, `imb_class_weighted_seed*`):** Run manifests confirm `main`'s Stage 5 ran on **`CLAHE_1.5 + rot5`** (`95.00% / 95.63% / 96.46%`, mean **`95.69%`**), **not** raw grayscale.
- **Imbalance comparison on `origin/phase2` (`results/continuation/raw_rot5_imbalance/validation_selection_report.md`):** Directly audited `raw + ±5°` across seeds `17, 42, 2026`, confirming class-weighted CE (`96.91%` acc, `97.66%` macro-F1, `100%` Mod min recall) outperformed unweighted CE (`95.28%` acc, `95.83%` macro-F1, `90%` Mod min recall) and balanced sampler (`96.70%` acc, `97.59%` macro-F1, `100%` Mod), keeping `raw_rot5` class-weighted Seed 17 as the frozen checkpoint.

---

## 3. Why Neither Phase 2 Candidate Was Promoted (Despite Beating Fresh Control Mean)

Under the predeclared cross-seed rule (`selection.json` / `experiment_plan.md`):
> *An alternative must improve macro-F1 for every seed, avoid accuracy/balanced-accuracy decreases, and avoid >2-point class recall/F1 losses or any Moderate recall loss.*

1. **`raw_rot5_epochs12` (`96.53% ± 0.61 pp`) Failed Twice:**
   - **No improvement on Seed 2026:** Stopped early at epoch 4 (matching `raw_rot5_control`'s epoch 4), yielding the **exact same checkpoint SHA-256** (`e5e137b3e45e10bb2eca95472eeb47afdc2bf4231f5bc547664b475072f9463c`) and `0.00 pp` delta in Macro-F1 — failing `"improve macro-F1 for every seed"`.
   - **Class-protection violation on Seed 42:** `Very Mild Demented` recall dropped from `97.3214%` (`327/336`) to `94.6429%` (`318/336`) = **`-2.68 pp` (`-2.6786 pp`)**, violating the `>2.0 pp` recall-loss threshold.
2. **`raw_rot5_wd1e-4` (`96.88% ± 0.83 pp`) Failed the Class-Protection Guardrail:**
   - Although it improved overall validation accuracy (`+0.94 / +1.04 / +1.04 pp`) and Macro-F1 (`+0.81 / +0.56 / +0.41 pp`) across all three seeds vs. the fresh control, on **Seed 2026** `Very Mild Demented` recall fell from `98.2143%` (`330/336`) to `95.8333%` (`322/336`) = **`-2.38 pp` (`-2.3810 pp`)**, violating the `>2.0 pp` guardrail.
   - Its Seed-17 peak (`97.71%`) cannot be cherry-picked over multi-seed class protection, nor did either candidate surpass the historical RTX 3050 mean (`96.91%`).
3. **Test Partition Isolation Verified:** All 9 `accuracy_tuning_20261127` run manifests explicitly record `"test_partition_loaded": false` and `prediction_metric_audit.json` confirms evaluation strictly on the 960 validation paths.

---

## 4. Hardware, Runtime, and Unresolved Causation Audit

| Factor | Historical Phase 1 Runs | Phase 2 Accuracy Tuning Batch | Audit Status & Boundary |
|---|---|---|---|
| **GPU Reported** | `NVIDIA GeForce RTX 3050 Laptop GPU` | `Quadro T2000` (4,294,639,616 B VRAM) | Recorded in manifests; different hardware generations |
| **Software Versions** | **Missing / Not recorded** in `raw_rot5_seed*/run_manifest.json` | `Python 3.11.9`, `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`, `cv2 4.8.0`, `CUDA 12.4`, `cuDNN 90100` | Historical stack cannot be pinned byte-for-byte |
| **Seed Checkpoints** | Seed 17 `best_model.pth` (`6396b6c1...`) present on both branches; Seeds `42` & `2026` checkpoints exist gitignored on `main` disk (were absent in `origin/phase2`) | All 9 run checkpoints committed in `origin/phase2`; Seed 17 control repeat & Stage 4 replay matched byte-for-byte (`7104431c...`) | **First optimizer step matched `0.0` delta** across seeds 17/42/2026 (`causal_audit.json`) |
| **Causation Verdict** | **Unresolved** | **Unresolved** | **Do NOT claim the GPU caused `-1.04 pp` or that a faster/different GPU improves accuracy.** Hardware/runtime/cuDNN stack differences are plausible, but unproven without matched environments. |
