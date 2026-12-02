# Score provenance and display audit

## Runtime score path

The selected model and references are each distinct ResNet-18 checkpoints. In [src/inference/pipeline.py](../../../src/inference/pipeline.py), `MRIAnalysisEngine.analyze` transforms the uploaded bytes into the selected raw grayscale tensor and calls the selected model’s own Grad-CAM forward pass. `GradCAM.generate` returns that model’s detached logits; `logits.softmax(1)` produces its four probabilities. HE and CLAHE independently filter the same decoded grayscale bytes, transform them, and call their own reference Grad-CAM/model. Their scores/maps are returned separately under `reference_models.he` and `.clahe`; they do not vote or combine with the selected score.

Fixed index order is 0 Mild Demented, 1 Moderate Demented, 2 Non Demented, 3 Very Mild Demented. The model score vector sums to one by softmax construction, but does not estimate a validated probability of correctness. Output is marked `uncalibrated_softmax` in the API response.

## Serialization and display

The API persists the full Python softmax probability vector in each run’s `analysis.json` under named class keys. It also stores the selected raw top score as `confidence` and a percentage rounded to two decimal places as `confidence_pct`. Reference outputs store per-class probability keys and the top percentage rounded to two decimals. The browser’s per-class bars/table format probabilities to one decimal percentage; top score cards show the two-decimal percentage with “uncalibrated softmax.” The PDF generator charts the full saved probabilities but annotates them to one decimal percent. Its prediction table uses a two-decimal percentage field; its axis/disclaimer explicitly say uncalibrated. This phase tightened the PDF section title, table header and per-prediction caption to say **“Uncalibrated Softmax”** explicitly. No score values, API fields, model behavior or live calibration state changed.

Archived [selected validation predictions](../../experiments/raw_rot5_seed17/val_predictions.csv) have 960 rows with `actual`, `predicted`, and four `prob_*` columns, but **no logits, patient IDs or exam IDs**. The saved probabilities are serialized/rounded values from the original output, not logits from which to fit temperature scaling. The run manifest records selection on Phase 1 validation. [validation comparison](../raw_rot5_imbalance/validation_comparison.csv) stores aggregate ECE/Brier/NLL, not logits or patient-level rows.

## Calibration and uncertainty features

No fitted calibration transform, temperature parameter, isotonic/Platt model, threshold, MC dropout or uncertainty ensemble was found in the BrainX inference path. The current engine reports one selected primary prediction; HE/CLAHE are independent archived reference views, not an ensemble and are not averaged. Softmax entropy, if calculated, would still be a descriptive score statistic, not a validated epistemic-uncertainty estimate. There is no OOD detector or automatic referral rule. The historical PDF’s 80% triage statement is not current behavior or an approved threshold.

Website and per-run PDF continue to identify displayed scores as **uncalibrated softmax**; historical benchmark numbers remain clearly separate. No UI threshold or calibrated-probability badge was added.
