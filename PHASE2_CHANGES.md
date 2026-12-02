# BrainX-XAI: Changes Since the Original Checkout

This document summarizes the continuation work in the `BrainX` checkout after the original project was pulled. The original checkout for this work was commit `ee21ca5`. The `phase2` branch preserves that local project and its continuation work; the remote `main` branch is not changed. The remote repository's `main` has since received additional commits that are not incorporated into this branch.

## Existing Project Continuation

- Audited the fixed 6,400-image split and corrected earlier claims about duplicate hashes and subject independence. The manifest contains 4,480 training, 960 validation and 960 test images. Its SHA-256 is `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Patient identity and patient-level partition independence remain unknown.
- Reconciled the existing preprocessing, augmentation and imbalance experiments using the fixed validation split. A raw grayscale ResNet-18 with training-only rotation within five degrees and class-weighted loss was retained.
- Connected the website's primary result and per-run PDF to `checkpoints/resnet18_frozen_winner.pth` (SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`). The input path uses grayscale decode, three-channel replication, PIL resize to 224 x 224, tensor conversion and ImageNet normalization.
- Retained HE and CLAHE as separately scored archived reference models with their own Grad-CAM displays. They do not vote in an ensemble and do not replace the primary result. Grad-CAM is exploratory attribution, not proof of anatomical localization.
- Updated and verified local launcher, API, website, input validation, Grad-CAM, and PDF flows. Scores are labelled uncalibrated softmax. Results are image-level research outputs, not clinical diagnoses, referral or automatic triage.
- Corrected or qualified unsupported historical claims in project documentation and maintained an errata record. The previously consulted Phase 1 test partition is not an untouched independent test set.

See [the continuation record](results/continuation_phases.md) and [Phase 2.1 claim ledger](results/continuation/phase2_1_study_definition_20261127/claim_ledger.md) for details.

## Phase 2.1-2.7 Research Preparation

1. **Study definition:** Documented intended research use, the image-versus-patient distinction, corrections to historical claims, and the requirements for a future patient-level study.
2. **Data readiness:** Documented governance, cohort permissions, identity/linkage, reference-label definitions, partitioning and volume-readiness requirements. No patient cohort or access authorization was established.
3. **Frozen baseline:** Recorded the selected model and preprocessing contract and added a patient-manifest validator with synthetic checks. No patient-level empirical baseline was run.
4. **Website and XAI verification:** Reviewed the existing public demonstrator, selected-model provenance, archived HE/CLAHE references, Grad-CAM views, PDF output and error isolation. These checks do not constitute clinical validation.
5. **Attention protocol:** Specified a possible matched attention comparison, but did not train or evaluate it because patient-level governance and data gates were not met.
6. **Volume readiness:** Added metadata-only synthetic geometry and volume-QC checks and proposed a 3D input protocol. No real native volume was ingested or evaluated.
7. **Uncertainty and reliability:** Added synthetic reliability utilities and a descriptive analysis of archived Phase 1 validation probabilities. No calibrator or clinical deferral threshold was fitted or deployed.

The associated status reports and supporting evidence are in `results/continuation/phase2_1_study_definition_20261127/` through `results/continuation/phase2_7_uncertainty_20261127/`.

## Accuracy Tuning and Audit

A predeclared nine-run image-level tuning experiment compared three seeds for a fresh control and two candidate configurations. The 12-epoch ceiling improved mean validation accuracy by 0.66 percentage points versus the fresh control, and Adam weight decay improved it by 1.01 points. Neither candidate passed every predeclared class-protection rule, so neither was promoted to the website.

Historical raw-plus-rotation control runs averaged 96.91% validation accuracy; the fresh control averaged 95.87%. The saved-prediction difference is real, but its cause remains unresolved. Current-device replay checks reproduced the fresh seed-17 result; missing historical checkpoints and runtime details prevent attributing the difference to hardware or another specific cause.

See [the tuning status](results/continuation/accuracy_tuning_20261127/final_status.md) and [causal audit](results/continuation/accuracy_tuning_20261127/causal_audit_report.md). These are validation-image findings, not patient-level or independent clinical results.

At the owner's request to include the non-reviewer project work, this branch also includes the eight existing continuation experiment checkpoints that were previously ignored by the repository's checkpoint rule. They are retained as experiment artifacts only; none replaces or is promoted over the selected primary checkpoint. Runtime uploads and temporary application runs remain excluded by the existing ignore rules.

## Synthetic Reviewer Removal

An isolated synthetic reviewer harness and interface were prepared during Phases 2.8 and 2.9, with an unfinished Phase 2.10 stabilization attempt. At the repository owner's request, the synthetic reviewer implementation, its tests, interface, and reviewer-only generated evidence are removed from this branch. The existing public BrainX website remains separate and is retained.

## Research Boundary

No independent patient cohort, patient-linked evaluation, patient-level calibration, reader study, clinical validation or clinical deployment was completed. Future patient-level work requires cohort-specific authorization, ethics/consent determination, approved storage, stable patient/exam linkage and patient-disjoint partitions, approved reference labels, qualified reviewers and an independent evaluation custodian. The previously consulted Phase 1 test set and JPEG folder labels cannot substitute for these prerequisites.