# Stage 06 Result: NO NEW TRAINING (Blocked by Stage 05 Gates & Exhausted 6,400-Image Split)

- **Decision Date:** 2026-12-07
- **Execution Outcome:** **`NO NEW TRAINING / BLOCKED — HALTED BEFORE MODEL RUNS`**
- **Repository Preservation:** Zero models trained, zero test or external images opened, `Dataset/splits/splits.csv` (`d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`) and all `6,400` existing JPEGs untouched, and frozen Seed-17 checkpoint `checkpoints/resnet18_frozen_winner.pth` (`6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`) retained unchanged.

---

## 1. Why Stage 06 Stops Without Training

1. **Stage 05 Readiness Gates Failed (Mandatory Stop Condition):**
   - [patient_data_readiness_gates.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage05_readiness_gate_2026-12-07/patient_data_readiness_gates.md) and [stage05_decision_memo.md](file:///c:/SHARAN%20PROJECTS/BRAINSCOPE-XAI/results/continuation/stage05_readiness_gate_2026-12-07/stage05_decision_memo.md) established that Gates 1–3 (`authority/IRB/DUA/storage`, `stable patient/exam/series linkage`, `approved clinical reference mapping`) **failed** and Gates 4–7 (`unique-patient support`, `patient-disjoint calibration/external partitions`, `native 3D volumes`, `quantitative clinical harm margins`) remain **blocked**.
   - Per Stage 06 instructions: *If Stage 05 did not pass, do not train or open external/test data; report that the gate failed and stop.*
2. **Only Data Available Is the Existing 6,400-Image Kaggle Split:**
   - The checkout contains only the 6,400 `128×128` 2D JPEGs in `Dataset/` under the fixed image-level manifest (`4,480 train / 960 validation / 960 previously consulted test`, lacking patient IDs and showing 543 cross-split equal 64-bit dHash groups).
   - Phase 1 (`Stages 2–6`: preprocessing across Orig/HE/CLAHE 1.5/2.0/2.5, augmentations across none/rot5/rot10/affine, imbalance across weighted/unweighted/balanced sampler) plus Phase 2 (`raw_rot5_imbalance` and the 9-run `accuracy_tuning_20261127` batch testing 8 vs. 12 epochs and Adam `wd=1e-4`) already completed all planned image-level comparisons on this validation split, and both tuning candidates failed the predeclared `Very Mild` recall guardrail (`-2.68pp` and `-2.38pp`).
   - Repeating runs on the same 6,400 images because different GPUs (`RTX 3050` vs. `Quadro T2000`) are present is explicitly disallowed, and further sweeps risk overfitting the repeatedly consulted 960-image validation split without improving patient-level evidence.

---

## 2. Prior Completed Evidence Summary (Priors Only — Not Confirmatory Patient Evidence)

| Historical Comparison (Image-Level Kaggle 6,400) | Outcome Recorded in Audits (`Stages 01–03`) | Relevance Going Forward |
|---|---|---|
| Raw + `±5°` vs. `±10°` / Affine (`Stage 4`) | `raw_rot5` led 3-seed val (`96.91%` acc, `97.66%` F1 vs. `96.15%` rot10, `94.31%` affine) | Retained as frozen comparator recipe (`seed 17`: `checkpoints/resnet18_frozen_winner.pth`) |
| Orig vs. HE vs. CLAHE `1.5/2.0/2.5` (`Stage 3`) | Without aug: `CLAHE_1.5` `95.66%` vs. `Orig` `95.49%` vs. `HE` `95.21%`; `CLAHE 2.0 == 2.5` identical inputs; with `rot5`, `raw` (`96.91%`) > `clahe15` (`95.69%`) | Confirms `[6] P07` full-text Table 5 finding that CLAHE does not automatically boost top accuracy |
| `raw_rot5` Imbalance Strategies (`Phase 2`) | Class-weighted CE (`97.66%` F1, `100%` Mod) > Balanced sampler (`97.59%` F1) > Unweighted (`95.83%` F1, `90%` Mod) | Retain training-only inverse-frequency class weights |
| Quadro T2000 Tuning (`epochs12`, `wd1e-4`) | Failed guardrails (`-2.68pp` Seed 42 & `-2.38pp` Seed 2026 `Very Mild` recall) | Triggered stop rule; frozen Seed-17 checkpoint kept |

---

## 3. Dormant Future Experiment Protocol Template (`NOT AUTHORIZED UNTIL STAGE 05 GATES 1–7 PASS`)

The finite single-factor protocol below may **only** be instantiated if/when an authorized institutional cohort satisfies Stage 05 Gates 1–7 (with a separate patient-disjoint manifest and untouched external/calibration lockboxes; **never** by altering or mixing `Dataset/splits/splits.csv`):

- **Cohort & Partition Rule:** Authorized patient-identified manifest pinned by SHA-256 (`train / tune / calibration / external_locked`), strictly verified disjoint across all `patient_key`, `exam_key`, and `linkage_group_key` records via `phase2_manifest_validator.py`. No pre-split augmentation; no augmentation on `tune`, `calibration`, or `external_locked`.
- **Comparator Arm 0 (Matched Baseline):** ImageNet-initialized `ResNet-18`, 4 outputs in clinical mapped vocabulary, raw grayscale -> RGB -> `PIL Resize((224,224))` -> ImageNet normalization, training-only `RandomRotation(5)`, Adam `lr=1e-4`, batch `16`, `max_epochs=8`, patience `5`, training-patient inverse-frequency cross-entropy weights, seeds `[17, 42, 2026]`.
- **Bounded Candidate Loop (Single-Factor Changes Only):**
  - Only pre-registered, Stage-02-motivated single-factor challengers (e.g., *Arm 1: ResNet-18 + `layer4` CBAM* per Phase 2.5 under identical backbone/inputs/budget/seeds, or *Arm 2: matched native 3D ResNet-18 vs. same-exam 2D ResNet-18* per Phase 2.6 after Stage 05 Gate 6 volume QC passes).
  - Never combine balanced sampling + class weighting unless separately predeclared.
- **Metrics & Promotion Guardrails:**
  - **Primary Metric:** Patient-level `macro-F1` on the `tune` group (one prespecified index exam per patient).
  - **Secondary Metrics:** Patient-level accuracy, balanced accuracy, per-class precision/recall/F1 with exact patient denominators, confusion matrix, and seed variation (`mean ± SD`), plus software/hardware/env pinning in immutable run folders.
  - **Promotion & Stop Rule:** Promote only if primary `macro-F1` improves consistently across all three seeds **and** no class breaches clinical lead + biostatistician harm margins (including zero severe/Moderate recall regression). Stop immediately after exhausting the predeclared table or hitting any stop/guardrail trigger. Keep `external_locked` unopened until all choices are frozen.
