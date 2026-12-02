# Matched 2D / 3D comparison protocol proposal

**Not frozen or executed.** Requires all [gates](gate_reassessment.md), volume QC, Phase 2.3/2.5 patient-level data readiness and approved class support.

## Population and paired input

Enroll only authorized eligible patients whose index exam has both a QC-passing complete T1w native volume and an approved 2D representation sourced from that same exam/series. Define the index scan without labels/model output. Use the same clinical reference source/window, mapping version, exclusion rules and patients for both arms. Every patient’s visits, scans and descendants stay in one partition. Count/report patients, exams, DICOM instances/slices, exclusions and missingness separately. If 3D QC exclusions remove patients that would otherwise enter 2D, primary paired comparison uses the common eligible subset; report excluded and full 2D-support cohorts separately without conflating them.

## Arms and question

- **Matched 2D arm:** one ResNet-18 initialized from scratch with the same four-class head as the 3D arm. Use the approved 2D export/extraction of all source-series slices; average slice loss within exam for training and mean all slice softmax vectors for one patient prediction at the index exam. Train on Phase 2 train patients only.
- **3D arm:** modest 3D ResNet-18 classifier (3D convolutions/residual blocks; no transformer/attention/segmentation), initialized from scratch with the corresponding approved seed rule. Input is the complete preprocessed volume, one label per index exam, one prediction per patient.
- **Primary contrast:** paired patient-level 3D-vs-2D difference on the common tune patients. This compares 3D context plus its associated architecture/compute to the matched 2D pipeline; it is not proof that dimensionality alone caused a difference. Parameter count, FLOPs, memory, receptive field, slice aggregation and data efficiency differ. Report them. The Phase 1 frozen 2D checkpoint is **not** the matched baseline and may be shown only as a separate transfer reference if its label/input contract is valid; it is not a 3D comparison arm.

Training both primary arms from scratch avoids an unverified 2D-to-3D weight-inflation method and matches initialization status, but sacrifices ImageNet transfer and still does not equalize compute. If a distinct, approved 3D pretrained source is proposed later, that becomes a documented confound/secondary question, not a silent replacement.

## Partitions, optimization and outcomes

Use the same patient-disjoint train/tune groups and a separate calibration group only if a later phase authorizes calibration. No external cohort enters training, QC thresholds, preprocessing choice, model selection or debugging. Seeds 17/42/2026, paired input cases, same optimizer search, class-weight calculation from train patients only, learning-rate candidate set, epoch ceiling, early-stop opportunities and compute-time cap. Fix the tensor-grid and conversion versions before tuning. Random transforms, if later justified, are training-only; initial 3D baseline proposal uses no stochastic spatial augmentation.

Primary: patient-level tuning macro-F1 and paired 3D−2D macro-F1 difference. Secondary: balanced accuracy, accuracy, per-class precision/recall/F1 with patient denominators, confusion matrices; site/scanner/sequence strata where support permits. Report volume QC pass/hold/reject counts, source coverage, number of slices, acquisition/protocol distribution, runtime, throughput, peak memory and the 3D cohort’s overlap with the eligible 2D population. Paired bootstrap resamples patients within site where feasible; report seed variability separately. No independent external or clinical claim from tuning.

Before training, statistician and clinical lead approve minimum unique-patient support per class/site, precision target and per-class recall non-inferiority/harm margin. These values remain **unresolved** and must not be invented by engineering. Missing or insufficiently supported labels are “not estimable”; no perfect recall from zero/few cases. If sites and classes confound, limit the estimand or stop. Keep the simpler matched 2D model unless the 3D arm passes the approved recall guardrails and shows a consistent, adequately supported patient-level development benefit over the matched population across declared seeds. Lock all models and analysis before an independent custodian later considers external testing.

## Stop conditions

No native linked volumes, no approved labels, no patient-disjoint comparator, inadequate class support, geometry/QC uncertainty, no approved FOV/intensity protocol, memory over the predeclared ceiling or materially unmatched cohort means **no training**. No skull stripping, N4, segmentation, morphometry, external access, calibration, clinical triage or website integration in this proposed comparison.
