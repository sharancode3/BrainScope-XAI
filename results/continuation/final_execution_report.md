# Continuation execution report

Date: 2026-11-25. Working copy: `BrainX`. The fixed 70/15/15 split remains 4,480 train, 960 validation, and 960 test images. `Dataset/splits/splits.csv` retains file SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`. Dataset files and archived checkpoints were not changed.

## Completed phases

1. **Protect and correct:** Preserved the fixed split and previous result folders. Corrected the audit: 543 cross-split groups share an equal coarse dHash, but have not been verified as duplicates. Subject overlap is unknown because subject IDs are unavailable. Corrected the older reports' test-set provenance and distinguished the CSV hash from the semantic identity hash.
2. **Input parity:** Verified the selected checkpoint against all 960 archived validation predictions (zero class disagreements). The app now uses the training/validation input path: grayscale decode, three-channel replication, PIL resize to 224×224, tensor conversion, and ImageNet normalization. Random ±5° rotation is used during training only.
3. **Preprocessing and augmentation:** Reconciled archived three-seed ablations on the fixed split. CLAHE `clipLimit=2.0` and `2.5` produced identical pixel arrays on all 5,440 train and validation images, so they are not distinct treatments here. Archived alternatives did not consistently improve the validation-selected raw + ±5° recipe. No extra transforms were added.
4. **Imbalance:** Ran unweighted loss and balanced sampling separately on raw + ±5° for each of seeds 17, 42, and 2026 in new continuation folders. Compared them with archived class-weighted runs using validation accuracy, balanced accuracy, macro-F1, and per-class precision, recall, and F1.
5. **Selection and scores:** Kept class-weighted raw + ±5°, seed 17, checkpoint `checkpoints/resnet18_frozen_winner.pth`. Neither new balancing method improved macro-F1 for all three seeds. Validation mean macro-F1 was 97.66% class weighted, 95.83% unweighted, and 97.59% balanced sampler. Validation softmax ECE, Brier score, and negative log likelihood are descriptive; no calibration model or clinical threshold was fitted.
6. **App and Grad-CAM:** The backend, UI, and generated PDF now describe one selected model and uncalibrated softmax scores. The sample gallery uses validation images. A newly trained raw no-augmentation reference and the selected rotation checkpoint were compared on the same eight unaugmented validation images. The panel includes all four available correctness categories. The heatmaps are exploratory, with no claim of anatomical validity.
7. **Verification:** The selected model passed direct API checks, four-class system inference, PDF generation, invalid-image rejection, HTTP health/metrics/page/analysis/report checks, Python compilation, JavaScript syntax, and `git diff --check`. A browser visual session could not be completed because the browser automation tool expired; the local HTTP page and routes were checked instead.

## Selected validation comparison

| Balancing strategy | Mean accuracy | Mean balanced accuracy | Mean macro-F1 | Minimum Moderate recall |
| --- | ---: | ---: | ---: | ---: |
| Class-weighted loss | 96.91% | 97.69% | 97.66% | 100% |
| Unweighted loss | 95.28% | 95.59% | 95.83% | 90% |
| Balanced sampler | 96.70% | 97.59% | 97.59% | 100% |

Per-seed and per-class results, plus descriptive calibration measures, are in `raw_rot5_imbalance/validation_comparison.csv` and `raw_rot5_imbalance/validation_selection_report.md`.

## Interpretation and stop rule

No new test evaluation was performed in this continuation. The historical best internal test run was 97.50%, and the three-seed mean was 96.56%; this internal test set has already been consulted. The Moderate validation class contains only 10 images. An independent subject-identified dataset is needed to make a stronger claim about performance on new people. The planned comparisons are complete, and the stop rule applies: do not add preprocessing or augmentation without a new, validation-led reason.
