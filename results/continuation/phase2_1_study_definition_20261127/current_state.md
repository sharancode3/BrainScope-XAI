# Phase 2.1: What Phase 1 demonstrates

27 November 2026 | Research demonstrator | [Claim ledger and errata](claim_ledger.md) | [Proposed study](study_charter.md)

The system predicts **one of four dataset labels for a 2D image**. The evidence supports a comparison of image classifiers on one fixed internal dataset, not accuracy on new patients, a diagnosis or a clinical reporting workflow. This record supersedes conflicting interpretations, not the original measurements.

## Population and partitions

The [manifest](../../../Dataset/splits/splits.csv) contains image path, class name, integer label and split. There is no patient or examination key, site or diagnosis provenance. Counts are images, not people:

| Partition | Mild (0) | Moderate (1) | Non (2) | Very Mild (3) | Total |
|---|---:|---:|---:|---:|---:|
| Train | 627 | 45 | 2,240 | 1,568 | 4,480 |
| Validation | 134 | 10 | 480 | 336 | 960 |
| Previously consulted internal test | 135 | 9 | 480 | 336 | 960 |

CSV file SHA-256: `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Historical semantic hash over filename, class, label and split: `85a5d0b86ac2669f55f1c443d6e345782da2bc7af087f335334f6768eb841825`. These hash different inputs. The [audit](../../audit/data_audit_report.md) found zero exact-byte duplicate groups and 543 cross-split equal coarse dHash groups. Neither establishes patient independence; the latter are not confirmed duplicates.

## Frozen comparator

ImageNet-initialized ResNet-18 with a four-output head; selected checkpoint `checkpoints/resnet18_frozen_winner.pth` (SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`). Raw grayscale, replicated into three channels, PIL resize to 224 by 224, tensor conversion and ImageNet channel normalization (mean 0.485/0.456/0.406, SD 0.229/0.224/0.225). Training only: random rotation within five degrees. No random transform in inference. Adam, learning rate 0.0001, batch 16, eight epochs; inverse train-frequency cross-entropy weights 1.7863/24.8889/0.5000/0.7143 in label order. See [training manifest](../../experiments/raw_rot5_seed17/run_manifest.json), [model](../../../src/models/resnet.py) and [input pipeline](../../../src/inference/input_pipeline.py).

**Validation selection:** seeds 17, 42 and 2026; macro-F1 was the main comparison, with accuracy, balanced accuracy and per-class safeguards. On raw + rotation the [recorded rule](../raw_rot5_imbalance/selection.json) required a challenger to improve macro-F1 at every seed, not reduce accuracy or balanced accuracy, not lose more than two points in class recall/F1 and not lose Moderate recall. Neither unweighted loss nor balanced sampling qualified. Mean validation macro-F1: weighted 97.66%, unweighted 95.83%, sampler 97.59%. Weighted mean accuracy 96.91%, balanced accuracy 97.69%. The retained seed 17 scored 97.50% accuracy (936/960), 98.23% macro-F1 and 98.30% balanced accuracy. Seed 42 had higher accuracy but lower macro-F1. See [validation comparison](../raw_rot5_imbalance/validation_selection_report.md).

**Historical internal test, not selection evidence:** seed 17 also matched 936/960 labels (97.50% accuracy), but macro-F1 was 98.20% on this partition. Seeds 42 and 2026 matched 931 and 914 labels respectively. Across the same 960 images, mean accuracy was 96.56% (sample SD 1.20 percentage points); Moderate recall was 9/9, 9/9 and 8/9. Ten validation and nine test Moderate images cannot establish clinical sensitivity. Earlier project evaluations already used this partition. See [per-run metrics](../../evaluation/final_test_metrics_summary.csv) and [aggregates](../../evaluation/final_test_aggregates.csv). No new test evaluation for this record.

Within each run the [training loop](../../../src/training/stage4_augmentation.py) saved the first epoch attaining the best validation macro-F1 (strict improvement, patience five); the seed 17 manifest records epoch seven. This epoch selection is distinct from comparing recipes across seeds.

## What runs today

| Implemented | Boundary |
|---|---|
| JPEG/JPG or PNG upload (10 MiB, 16 MP limits); validation sample gallery | 2D decoded images only. No patient identification, series assembly, DICOM ingestion or PACS exchange. |
| Selected raw model plus live HE and CLAHE reference checkpoints | HE equalizes native grayscale globally; CLAHE uses clip 2.0, 8 by 8 tiles. Each has its own weights and scores. Neither votes or changes the primary result. Older raw baseline checkpoint is archived, not the selected or a live model. |
| Four softmax scores per model; per-model last-block Grad-CAM | Scores are uncalibrated. Maps are exploratory class attributions, not verified anatomy, masks or volumes. |
| Per-run PDF with selected result only; separate historical Phase 1 PDF | No diagnosis, referral decision, validated threshold, fitted calibration, dropout ensemble, prospective testing or demonstrated review-time benefit. |

Sources: [API](../../../src/api/app.py), [engine](../../../src/inference/pipeline.py), [Grad-CAM](../../../src/explainability/gradcam.py), [per-run PDF](../../../src/inference/report_generator.py), [prior validation run](../backend_validation_20261127_150048_548.txt). The [continuation report](../final_execution_report.md) describes its then-current single-model UI. The later reference comparisons did not reopen selection. Patient IDs and provenance, linked volumes, independent sites, expert annotations and reader partners are missing prerequisites, not outcomes (see [charter gates](study_charter.md)).