# Later matched comparison specification (Phase 2.5; proposal only)

No training or evaluation is authorized here. Prerequisite patient governance, label mapping, minimum rare-class support, patient-disjoint development groups and an independent external custodian all remain closed.

## Distinguish the comparators

| Arm | Definition | Permitted claim |
|---|---|---|
| A. Frozen Phase 1 ResNet-18 | Exact weights in [contract](frozen_baseline_contract.json), no updates, inference-only on authorized Phase 2 development patients. | Performance of these unchanged weights on that development cohort after index/input protocol lock. Does not estimate future-site performance. |
| B. Refitted Phase 2 ResNet-18 | Same ResNet-18 architecture initialized under the prespecified rule, trained only on Phase 2 train patients; new checkpoint, manifest and seeds. | Phase 2-fitted baseline under its registered training conditions. Never call it frozen Phase 1 weights. |
| C. 2D-attention candidate | Attention added to a prespecified 2D backbone; model/configuration frozen in a later protocol before candidate training. | Paired incremental result versus registered ResNet comparator only if patient, labels and input information are matched. |

If the Phase 1 labels or input intensity convention cannot be defensibly mapped to the authorized Phase 2 cohort, Arm A is **not comparable and must not run**. Do not tune Arm A to rescue that mismatch. Any 3D input arm requires a separate protocol and is outside this 2D-attention comparison.

## Fairness and analysis boundaries

- Use identical eligible development patients, index exam, approved reference mapping, deterministic per-exam image aggregation, assessment implementation and exclusions for every arm. Pair patient-level predictions. Share only preprocessing that is valid for all arms; register and report any arm-specific conversion and its permitted information budget.
- Freeze disjoint patient groups: train, tune/model selection, optional calibration. No patient, visit, reconstruction or derivative crosses groups. Train B/C on train only; select and tune on tune only. Fit any later calibration on its separate reserved patients, never on train/tune or external results.
- Train B/C with the same declared seed set (proposed Phase 2.1 seeds 17/42/2026), initialization, optimizer-search budget, data augmentation opportunities, early-stop rules and GPU/compute limits where feasible. Document parameters, software, hardware, runtime and deviations. Arm A is frozen and has no training seeds; report its one fixed checkpoint, not three artificial replicates.
- Prespecify patient-level macro-F1 as primary and paired attention-minus-ResNet difference, with patient-group/site-aware intervals. Also give accuracy, balanced accuracy, confusion matrix and class-wise precision/recall/F1 with patient denominators; report site/scanner/protocol stratification. The frozen/refitted ResNet variants answer different questions and should not be collapsed into one baseline.
- Before comparison, clinical and statistical leads set minimum per-class patient support, precision targets and any harm guardrails. If a class/site is absent or below threshold, mark it not estimable and do not claim superiority or safety. No synthetic oversampling substitutes for evidence. If site and class are confounded, state that the contrast is unidentified.
- Keep an independent external cohort with a custodian. Before access, lock checkpoints, input/aggregation code, label mapping, primary analysis, interval method and exclusions. No external data or predictions for debugging, threshold/calibration fitting, model selection or repeated comparisons. External evaluation occurs only under separate authorization and a future phase gate.
