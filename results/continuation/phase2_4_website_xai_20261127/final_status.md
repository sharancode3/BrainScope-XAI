# Phase 2.4 final status | 27 November 2026

**Ready as a local research demonstrator for image-level interaction, with reference-provenance caveats.** One selected raw ResNet-18 remains the only primary classifier; HE and CLAHE stay smaller, separately scored archived references. No ensemble, diagnosis, calibration, clinical triage or patient-level evaluation was added.

## Changed files

- [frontend/index.html](../../../frontend/index.html): replaced unsupported “Deterministic” badge with “Eval mode”; made historical benchmark figure captions and zoom labels explicitly internal/historical.
- [test_reference_failure_isolation.py](../../../src/evaluation/test_reference_failure_isolation.py): added validation-only tests for missing HE checkpoint, failed HE inference and repeated selected scores/Grad-CAM hook cleanup.
- New evidence in this folder: [defect log](defect_log.md), [model provenance](model_view_provenance.md), [flow verification](flow_verification.md), [visual review](visual_review.md), this status, [desktop/mobile screenshots](desktop_gradcam.png), rendered PDF pages, structured flow JSON and isolated `runs/`.

No inference, API, report-generator or model code was changed. The only frontend change was wording. All analyses used Phase 1 validation images or synthetic error fixtures. The previously consulted test partition was not used for new inference, debugging, tuning or model choice.

## Verification

- Chrome real-browser testing completed on desktop and mobile. Four tabs, validation examples from all four labels, uploaded JPEG and PNG, results, model-bound maps, modes, opacity, zoom/close, reset, repeated runs, upload error alerts, refresh and report download were exercised.
- `python test_system.py`: eight checks passed. `python src/evaluation/smoke_api.py`: selected/reference transform and Grad-CAM parity passed. `python -m unittest src.evaluation.test_reference_failure_isolation -v`: three tests passed. Full HTTP contract and rejection records: [API evidence](api_flow_results.json).
- Three historical image assets loaded. Fresh report was downloaded, rendered and inspected on both pages; reference models are absent as intended.
- Five repeated CUDA analyses of a validation image showed no allocated-memory drift after warm-up (61,808,128 bytes each); Grad-CAM hook counts returned to zero. This narrow spot check is not a long-duration memory profile.
- Final gates passed: Python source compilation; `node --check frontend/app.js`; `git diff --check`; Phase 1 split digest/counts; frozen selected checkpoint digest; original PDF hashes; protected file inventory unchanged.

## Limits

HE/CLAHE preprocessing matches the extant archived training loader (HE global equalization; CLAHE clip 2.0, 8×8), but checkpoint-specific training seeds/run manifests are unavailable. Their outputs are not controlled new model comparisons. No GPU memory profiler or actual checkpoint deletion was performed; failure isolation was tested with monkeypatched missing/failed loads. History is API-only, not a user-visible pane. No authorized patient cohort exists; no model study was performed.
