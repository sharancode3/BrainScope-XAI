# Phase 2.5 execution status

## Empirical comparison blocked

No authorized patient-level development cohort, approved four-class reference mapping, patient/exam linkage, disjoint train/tune partitions or verified class/site support is available in this checkout. See the [gate-by-gate evidence](gate_reassessment.md). **No real patient-level model comparison occurred.** No Phase 1 split data, image or labels were used as a substitute; no real cohort was passed to the manifest validator.

Skipped entirely: Arm A inference, B/C model construction for training, training/tuning, patient predictions, comparative metrics, class-sensitivity assessment, and external cohort access. The existing frozen checkpoint was hash-checked only. No synthetic forward pass or performance estimate was produced. The parameter count in [architecture_and_compute.md](architecture_and_compute.md) came from architecture construction only; it is not a model result. The public CBAM paper motivates the protocol but does not support a BrainX performance claim.

No run manifests, checkpoint artifacts, tuning prediction tables, aggregate comparison outputs or trained model code were created. The six files in this folder are protocol/readiness documents only.
