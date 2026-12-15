# Stage 03 Stop/Go Memo: Training Gate on the Existing 6,400-Image Split

- **Date:** 2026-12-07
- **Decision Scope:** Further training, optimizer/hyperparameter sweeps, or checkpoint replacement on the Phase 1 6,400-image Kaggle dataset (`Dataset/splits/splits.csv`, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`).
- **Recommendation:** **NO-GO — Halt all further training and open-ended hyperparameter sweeps on the existing 6,400-image split.** Retain `checkpoints/resnet18_frozen_winner.pth` (`6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`) as the sole selected 2D research-demonstrator checkpoint.

---

## 1. Evidence Justifying NO-GO on Further 6,400-Image Training

1. **Predeclared Stop Rule Already Triggered:**
   - The `accuracy_tuning_20261127` batch executed all 9 planned runs (matched control, `epochs12`, `wd1e-4` across seeds 17/42/2026) under explicit stopping criteria (`experiment_plan.md`, `final_status.md`). Both tuning hypotheses failed the cross-seed class-protection guardrail (`-2.68 pp` on Seed 42 and `-2.38 pp` on Seed 2026 in `Very Mild Demented` recall), triggering the plan's fallback rule: *retain existing frozen winner; perform no further open-ended tuning*.
2. **Repeated Consultation & Overfitting Risk on the 960-Image Validation Split:**
   - The fixed 960-image `validation` partition has already guided at least **60+ completed training runs** across Phase 1 (`Stages 2–6`: reproducibility, 5 preprocessing candidates × 3 seeds, 8 augmentation pairs × 3 seeds, 3 imbalance strategies × 3 seeds) plus `raw_rot5_imbalance` plus the 9-run Phase 2 tuning batch. Every new sweep evaluated on those same 960 slices increases selection optimism (Goodhart overfitting to specific boundary images) without adding statistical power.
3. **No Untouched Holdout Exists to Validate a New Challenger:**
   - As established in `claim_ledger.md #03` and `final_accuracy_evaluation_report.md`, the 960-image `test` split is a **previously consulted internal holdout**. Even if a new hyperparameter tweak raised validation accuracy, there is no unconsulted test partition left on this dataset to confirm it.
4. **Performance Ceiling Is Dictated by Cohort Structure, Not Missing Epochs or Decay:**
   - Each validation image shifts overall accuracy by `~0.104 pp`, while each `Moderate Demented` flip (`10` val / `9` test images) shifts Moderate sensitivity by **`±10.0 pp` / `±11.1 pp`**.
   - Errors concentrate between `Non Demented` and `Very Mild Demented` on 128×128 2D slices without patient identifiers or 543 cross-split coarse dHash groups (`data_audit_report.md`). Pushing training harder on `4,480` 2D JPEGs cannot establish clinical sensitivity or patient-level generalization (Gaps 1, 2, and 5).
5. **Runtime Environment Does Not Justify Re-Sweeping:**
   - Although the historical RTX 3050 control averaged `96.91%` vs. `95.87%` on the Quadro T2000 control (`-1.04 pp`, root cause unresolved due to incomplete historical software logs), swapping GPUs or chasing random seed variation does not address any of the six literature gaps and risks degrading calibrated or minority behavior for noise-level gains.

---

## 2. Exact Conditions Required Before Training Can Be Reopened ("Go" Gate Criteria)

Training should remain frozen unless **all** of the following prerequisites are satisfied:
1. **Patient-Identified Cohort Acquisition & Governance:** Obtain an authorized dataset with linked `patient_id` and `exam_id` metadata passing `phase2_manifest_validator.py` and `phase2_2` IRB/DUA readiness gates (resolving Gaps 1 & 2).
2. **Subject-Disjoint Partitions + Untouched Holdout:** Construct patient-disjoint Train / Validation / Lockbox Test (and ideally external-site test) partitions verified via `phase2_manifest_validator.py` / `volume_qc.py` prior to any training run.
3. **Pre-Registered Specific Hypothesis:** Specify a single testable architectural/clinical hypothesis (e.g., Phase 2.5 CBAM vs. ResNet-18 comparison on subject-grouped 2D/3D cohorts, or native 3D shortcut-bias controls per `[20] R17`) with locked multi-seed guardrails and environment/package pinning.

---

## 3. Recommended Action Plan Next (Stage 04+)

Rather than retraining on 6,400 JPEGs, proceed directly to engineering integration and honest claim alignment on checked-out `main`:
1. Selectively port `src/inference/input_pipeline.py` (PIL `Resize((224,224))` train/eval parity) and hook-safe `src/explainability/gradcam.py` (preserving `main`'s tensor telemetry norms).
2. Switch `main`'s active primary model in `src/inference/pipeline.py` from legacy `checkpoints/resnet18_baseline.pth` (`94.38%`) to verified frozen `checkpoints/resnet18_frozen_winner.pth` (`6396b6c1...`), keeping `he`/`clahe` strictly non-voting if retained for telemetry/comparison.
3. Apply `claim_ledger.md` wording discipline across `report_generator.py`, UI captions, and benchmark displays (`"Previously Consulted Internal Holdout"`, `"Uncalibrated softmax"`, `"Exploratory class attribution"`).
