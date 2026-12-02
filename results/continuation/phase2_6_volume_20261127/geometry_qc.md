# Geometry QC prototype and results

## Implementation boundary

Added [volume_qc.py](../../../src/data/volume_qc.py). This deliberately validates **metadata objects supplied by a trusted reader**; it does not parse a DICOM or NIfTI byte stream, inspect voxels, detect artifacts or decide clinical eligibility. It does not read `PatientID`; it requires custodian-approved pseudonymous patient/exam/series keys, approved governance/de-identification fields and development-only partition metadata. It fails before geometry evaluation if governance is not approved or the partition is `external_locked`. It refuses `.jpg`/`.jpeg`/`.png` as a volume. Its results contain reason codes/order/spacing only and never echo identifiers.

`validate_dicom_series` derives the plane normal from orientation vectors and orders by dot product with Image Position (Patient); it checks normalized orthogonal directions, common series/linkage, dimensions, pixel spacing, duplicate locations and expected/nonuniform slice increments. Expected physical increment is optional; without one, it detects relative nonuniformity but cannot infer a regularly missing slice interval from positions alone. `validate_nifti_header` requires 3D, mm units, RAS+, nonsingular affine, positive spacings, a coded qform/sform and agreement when both exist; it holds all unexplained 4D headers. `verify_file_sha256` checks one safe relative file path, but must be used only inside approved development storage. No reader dependency (`pydicom`, `nibabel`, `SimpleITK`) is installed, so parsing is intentionally outside this prototype.

## Synthetic test results

`python -m unittest src.evaluation.test_phase2_volume_qc -v`: **18 passed**. Fixtures were in-memory/synthetic metadata and temporary arbitrary bytes, not MRI. Coverage:

- Forward and reversed positions produce geometry-derived ordering.
- Duplicate positions, expected-spacing gap and nonuniform increments are held/flagged.
- Nonorthogonal orientation vectors, nonpositive pixel spacing, inconsistent series keys and missing pseudonymous linkage are rejected.
- A `PatientID` field cannot replace a missing `patient_key`; the checker does not echo it.
- External-locked partition is refused before geometry inspection for DICOM and NIfTI metadata.
- A folder/list of Phase 1-style JPEGs is rejected as a volume.
- Valid synthetic 3D NIfTI header passes; qform/sform conflict, singular affine, unexplained fourth dimension and absent linkage fail.
- Synthetic exact-byte checksum success, mismatch and traversal rejection are covered.
- Checksum access fails closed for unapproved governance and external-locked partitions before opening the supplied path; identical DICOM member hashes are flagged for review.

**Real-data QC results: none. Native volumes inspected: 0.** No statement about actual series order, corruption, gaps, acquisition, geometry, artifacts or coverage is supported. Synthetic test success means only that these code paths behave on fixtures.
