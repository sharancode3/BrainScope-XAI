# Phase 2.5 final status | 27 November 2026

**Protocol prepared; empirical comparison blocked.** Current local and repository evidence still shows no authorization, controlled patient data, stable patient/exam/series or cross-source linkage, approved clinical label mapping, patient-disjoint partitions, unique-patient support or independent custodian. The 2.2/2.3 gates have not changed. The 6,400 Phase 1 images remain image-level only; their previously consulted test split was not used for this phase. The live HE/CLAHE checkpoints remain application references, not experimental arms.

## Completed

- [Gate reassessment](gate_reassessment.md) with evidence for all eight prerequisites.
- [Proposed narrow protocol](experiment_protocol.md): conditional frozen Phase 1 transfer arm, refitted ResNet-18, and a single CBAM attention module; primary contrast C vs B.
- [Architecture/compute rationale](architecture_and_compute.md) with verified parameter counts and the unmeasured training-memory/time caveat.
- [Fairness and evaluation firewall](comparison_fairness.md), patient grouping, tuning equivalence, metrics, site handling and nonnumeric recall guardrails awaiting responsible approval.
- [Explicit execution decision](execution_status.md): no training or real-cohort evaluation.

## Verification

Git status was captured before and after; pre-existing user edits remain present. Phase 1 split remains 4,480 / 960 / 960 with SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Frozen Phase 1 checkpoint SHA-256 remains `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`. No validator was run on unauthorized or locked data. No code, checkpoint or result artifact was changed; no training was started.

## Next responsible action

An institutional PI/data steward must establish the specific cohort’s legal access, ethics/consent determination and approved storage. An authorized custodian must supply stable pseudonymous patient/exam/series and linkage keys with patient-disjoint development groups. A clinical lead must approve reference categories and timing/mapping; the statistician and clinical lead must set rare-class support requirements and recall-harm margins; the engineering owner must freeze the valid 2D conversion/index-exam protocol and verify common hardware budget. Only after these prerequisites are documented should the protocol be version-locked. No external cohort should be opened for development.

No model was trained, tuned or compared; no external testing, calibration, 3D work, triage or website integration occurred. Stop at Phase 2.5 readiness.
