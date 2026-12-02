# Manifest validation infrastructure

Added [phase2_manifest_validator.py](../../../src/evaluation/phase2_manifest_validator.py) and [synthetic-only unit tests](../../../src/evaluation/test_phase2_manifest_validator.py). This is a small **2D frozen-ResNet development manifest** validator, not a 3D geometry parser or ethics/access approval. It requires the Phase 2.2 pseudonymous patient and custodian linkage group, examination/image keys, approved permission/governance state, source/reference/mapping fields, index flag, acquisition/site fields, eligibility, partition/version, relative JPEG/PNG path and SHA-256. It rejects the four-column Phase 1 manifest, invalid labels, missing/ineligible/unapproved records, patient-group partition overlap, non-custodian cross-source linkage, non-earliest or ambiguous index exams, unsafe/missing paths, format mismatch and byte-hash mismatch. It reports multiple exams/series, duplicate paths and exact-byte repeats as review warnings; those are not automatically deleted or called a shared patient.

**Privacy behavior:** output includes only aggregate issue-code counts. Library callers can inspect row numbers but not values via `public_summary`; no row ID, path or label is printed. The validator reads file bytes only to verify SHA-256; it does not decode or score the images. It stops on an `external_locked` partition before resolving any case path. It must only be invoked on a locally authorized **development** manifest; never point it at a locked external manifest, cohort or storage path. It does not itself prove IDs are pseudonymous, governance is truthful, label mapping is clinically defensible, or data-use permission exists; a recorded “approved” status must be backed by an independently verified decision.

**Test result:** `python -m unittest src.evaluation.test_phase2_manifest_validator -v` passed **9 tests** using temporary synthetic byte fixtures only. Covered valid disjoint groups, Phase 1 schema rejection, patient leakage, required custodian cross-source linkage (rejected and accepted fixtures), external-locked refusal before file access, index selection, duplicate path/byte warnings, privacy-safe summaries, invalid label, missing file and exact hash mismatch. No Phase 1 images, test labels or patient data were used. Synthetic validation is not model performance or cohort evidence.

Example command for a future approved 2D development manifest only:

```powershell
python -m src.evaluation.phase2_manifest_validator <approved-development.csv> --data-root <approved-2d-image-root>
```

Never execute with the Phase 1 CSV or any external-locked cohort. No real manifest was supplied, so the command was not run on cohort data.
