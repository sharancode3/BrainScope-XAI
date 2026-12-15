# Stage 14 — Justified Training-Only Augmentation Ablation Report

**Report Date:** 2026-12-07  
**Experiment Scope:** **Bounded image-level exploratory ablation** on the fixed 70/15/15 manifest (`Dataset/splits/splits.csv`, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`). **Zero test images were read, loaded, scored, or visualized (`test_partition_loaded = false`).** Small validation support (`Moderate n = 10`, where each image = `10.0 pp`) and extensive prior reuse of the `960`-image validation split make all outcomes strictly exploratory.

---

## 1. Stage 13 Gate, Train-Only Intensity Inspection, & Frozen Arms

1. **Stage 13 Selected Reference Retained:** `resnet18` (`ResNet18_Weights.IMAGENET1K_V1`, raw grayscale, training-only `RandomRotation(5)`, Adam `lr=1e-4`, `batch_size=16`, `max_epochs=8`, train-only inverse-frequency class weights `[1.7863, 24.8889, 0.5000, 0.7143]`). Per Stage 14 rules, the completed Stage 13 `resnet18_raw_rot5_seed{17,42,2026}` control was reused without wasteful duplication (`test_partition_loaded = false`).
2. **Training-Split Only Intensity Inspection (`n = 4,480` train images; zero val/test accessed):**
   - Overall mean intensity: `70.97 ± 7.09`; foreground (`> 10`) mean: `140.79 ± 14.51` (median `141.14`, IQR `[132.80, 150.57]`); foreground std: `61.39 ± 6.00` (median `61.86`, IQR `[58.24, 65.27]`).
   - IQR-to-median acquisition variation spans `0.941×`–`1.067×`, and within-class foreground spread (`std ≈ 10.6–14.5`) overlaps between-class mean shifts (`132.24` Mild to `145.76` Non). Combined with literature training jitter (`[8] P17` p. 8 brightness/contrast; `[15] R18` p. 7 gamma), this justifies testing **low-magnitude** exposure jitter cleanly within the observed training IQR (`[0.94, 1.06]`).
3. **Frozen Candidate Table (`frozen_protocol.json`):**
   - **Candidate Arm A (`resnet18_raw_rot5_bcg06`, EXECUTED):** `RandomRotation(5)` + `LowMagnitudeBCGJitter(brightness=(0.94, 1.06), contrast=(0.94, 1.06), gamma=(0.94, 1.06), p=0.5)` applied **only during training batch loading**; validation remained deterministic and unaugmented (`Resize((224,224))`, `ToTensor()`, ImageNet normalize).
   - **Candidate Arm B (`Optional Low-Alpha MixUp`, EXCLUDED / NOT RUN):** Stage 02 (`twenty_paper_evidence_table.md`) contains **0** studies supporting MixUp on AD MRI slices, while `[2] P04` (`pp. 9–10`) flags pixel-mixing CutMix as risking anatomical generalization constraints.

---

## 2. Paired Comparison Summary (`n = 960` Validation Images / Seed)

| Arm | Seeds | Val Accuracy *(Mean ± SD)* | Val Balanced Acc *(Mean ± SD)* | Val Macro-F1 *(Mean ± SD)* | Uncal. NLL *(Mean ± SD)* | Uncal. Brier *(Mean ± SD)* | Mod Recall `n=10` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`control_raw_rot5`** *(Stage 13 Ref)* | 17, 42, 2026 | `96.91% ± 1.11 pp` | **`97.69% ± 1.02 pp`** | **`97.66% ± 0.87 pp`** | `0.0891 ± 0.0264` | `0.0472 ± 0.0150` | **10/10 all 3** | **RETAIN CONTROL** |
| **`candA_raw_rot5_bcg06`** *(±6% BCG Jitter)* | 17, 42, 2026 | `97.05% ± 0.22 pp` | `97.61% ± 0.47 pp` | `97.42% ± 0.94 pp` | `0.0840 ± 0.0110` | `0.0446 ± 0.0061` | **10/10 all 3** | **REJECT / DO NOT PROMOTE** |

### Per-Seed Breakdown, Paired McNemar Contrasts, & Confusion Matrices (`[Mild, Mod, Non, VeryMild]`)

| Arm & Seed | Ep | Val Acc `(k/960)` | Val BalAcc | Val Macro-F1 | Paired vs. Control *(McNemar χ²)* | Mild Rec `n=134` | Mod Rec `n=10` *(F1)* | Non Rec `n=480` | VeryMild Rec `n=336` | Confusion Matrix & Checkpoint SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| **Control Seed 17** | 7 | `97.50%` (`936/960`) | `98.30%` | `98.23%` | Reference | `98.51%` (`132`) | `100%` (`100%`) | `97.08%` (`466`) | `97.62%` (`328`) | `[[132,0,0,2],[0,10,0,0],[1,0,466,13],[1,0,7,328]]` (`6396b6c190af...`) |
| **Cand A Seed 17** | 5 | `96.98%` (`931/960`) | `97.57%` | `97.87%` | `18` gained / `23` lost (`χ²=0.3902`) | `97.01%` (`130`) | `100%` (`100%`) | `98.33%` (`472`) | `94.94%` (`319`, **`-2.68 pp`**) | `[[130,0,3,1],[0,10,0,0],[1,0,472,7],[0,0,17,319]]` (`94b85f7d7110...`) |
| **Control Seed 42** | 8 | `97.60%` (`937/960`) | `98.24%` | `98.10%` | Reference | `98.51%` (`132`) | `100%` (`100%`) | `98.33%` (`472`) | `96.13%` (`323`) | `[[132,0,0,2],[0,10,0,0],[2,0,472,6],[3,0,10,323]]` (`806b1e01796c...`) |
| **Cand A Seed 42** | 8 | `96.88%` (`930/960`) | `97.16%` | `96.34%` | `14` gained / `21` lost (`χ²=1.0286`) | `94.78%` (`127`, **`-3.73 pp`**) | `100%` (`95.24%`, **`-4.76 pp`**) | `98.33%` (`472`) | `95.54%` (`321`) | `[[127,0,2,5],[0,10,0,0],[0,0,472,8],[2,1,12,321]]` (`fe86009f1c90...`) |
| **Control Seed 2026** | 5 | `95.63%` (`918/960`) | `96.51%` | `96.66%` | Reference | `94.78%` (`127`) | `100%` (`100%`) | `96.04%` (`461`) | `95.24%` (`320`) | `[[127,0,2,5],[0,10,0,0],[3,0,461,16],[1,0,15,320]]` (`00182fbb7e72...`) |
| **Cand A Seed 2026** | 7 | `97.29%` (`934/960`) | `98.11%` | `98.05%` | `35` gained / `19` lost (`χ²=4.1667`) | `97.76%` (`131`) | `100%` (`100%`) | `96.46%` (`463`) | `98.21%` (`330`, `+2.98 pp`) | `[[131,0,0,3],[0,10,0,0],[2,0,463,15],[0,0,6,330]]` (`36d400c9865a...`) |

---

## 3. Promotion Verdict & Stage 15 Gate

**Verdict: RETAIN `resnet18_raw_rot5` CONTROL — DO NOT PROCEED TO STAGE 15.**

1. Although low-magnitude BCG jitter boosted Seed `2026` (`95.63% → 97.29%` accuracy, `96.66% → 98.05%` Macro-F1) and reduced cross-seed accuracy SD (`1.11 pp → 0.22 pp`), **it varied sharply by seed** (`Macro-F1` deltas vs. control: **`-0.36 pp`** on Seed 17, **`-1.76 pp`** on Seed 42, **`+1.39 pp`** on Seed 2026).
2. Both Seed 17 and Seed 42 failed multiple predeclared guardrails: `Very_Mild_Demented` recall dropped **`-2.68 pp`** (Seed 17), `Mild_Demented` recall dropped **`-3.73 pp`** (Seed 42), `Moderate_Demented` F1 dropped **`-4.76 pp`** (Seed 42: one `Very Mild` scan misclassified as `Moderate`, dropping Moderate precision from `10/10` to `10/11`), and 3-seed mean Macro-F1 (`-0.24 pp`) and Balanced Accuracy (`-0.07 pp`) both slipped below the control.
3. Under Stage 14 rules (*"Keep the control if candidates tie, vary by seed, or damage any class... Do not proceed to Stage 15 unless the report identifies a reproducible candidate worth the small final comparison"*), **no new candidate is worth advancing to Stage 15**, and `checkpoints/resnet18_frozen_winner.pth` (`6396b6c1...`) remains the frozen selected model.

---

## 4. Saved Stage 14 Artifacts

- Report: [stage14_augmentation_ablation_report.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage14_aug_ablation_2026-12-07/stage14_augmentation_ablation_report.md)
- Frozen Protocol: [frozen_protocol.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage14_aug_ablation_2026-12-07/frozen_protocol.json)
- Per-Run Metrics & Summary: [stage14_per_run_metrics.csv](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage14_aug_ablation_2026-12-07/stage14_per_run_metrics.csv), [stage14_comparison_summary.json](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage14_aug_ablation_2026-12-07/stage14_comparison_summary.json)
- Script: [stage14_aug_benchmark.py](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/src/training/stage14_aug_benchmark.py)
- 3 Immutable Run Directories: `results/continuation/stage14_aug_ablation_2026-12-07/runs/resnet18_raw_rot5_bcg06_seed{17,42,2026}/`
