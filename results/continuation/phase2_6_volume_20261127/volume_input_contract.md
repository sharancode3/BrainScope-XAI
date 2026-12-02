# Native volume input contract v1.0 (proposed)

No volume meets this contract locally. This is a gate for a future custodian-approved release, not evidence that the files, metadata or rights exist. The [metadata-only QC prototype](../../../src/data/volume_qc.py) consumes already parsed safe metadata; it is **not** a DICOM/NIfTI reader and has not read real source bytes.

## Accepted object and linkage

- Exactly one complete structural **T1-weighted** native series/reconstruction per eligible index exam for the first 3D baseline. The custodian-approved manifest must bind it to a stable, pseudonymous `patient_key`, `exam_key`, `series_key`, source/release and `linkage_basis`. Every key is required and parent mappings are one patient → exams → series → volume. A 2D JPEG/PNG collection is never a volume. No stacking unrelated slices.
- Accepted source representations: (a) one single-volume NIfTI `.nii` or `.nii.gz` with conversion provenance if derived from DICOM; or (b) a complete DICOM series whose member files are grouped by verified Study/Series/Frame-of-Reference plus acquisition metadata by an authorized reader. Enhanced multiframe DICOM is **unsupported in v1** until per-frame position/orientation/spacing handling is implemented and tested; hold it.
- Custodian-issued pseudonyms and approved linkage metadata establish identity. Do **not** use DICOM `PatientID` to identify, join or infer permission. Do not emit patient tokens, Study/Series/SOP UIDs, private tags or headers in Git outputs/logs. Keep the re-key table with the authorized custodian.
- Required governance fields before any reader: approved `permission_ref`, release scope, `governance_status=approved`, `deidentification_status=verified`, controlled storage and eligible development partition. Fail closed if governance, de-identification or linkage is missing. External-locked inputs are refused before geometry inspection.
- Required acquisition context: coded site, vendor/model, positive field strength, protocol, canonical approved `sequence_code=T1w`, source format, original/derived status and checksum. Preserve source label separately from any clinically approved derived research label. DICOM dates must already be approved shifted/relative values, not real dates.

## DICOM series metadata

For every slice/instance, an authorized parser provides a pseudonymous custodian-linked context, sanitized relative path and exact-byte SHA-256, Rows/Columns, Pixel Spacing, Image Orientation (Patient) and Image Position (Patient), plus per-instance rescale/dimensional metadata as required by the source. Require consistent patient/exam/series/site/sequence, rows/columns, orientation and pixel spacing across one series.

Let row and column direction cosines from the six Image Orientation (Patient) values be $r$ and $c$. Validate each as finite/unit length and mutually orthogonal; derive slice normal $n=(r\times c)/\lVert r\times c\rVert$. For each Image Position (Patient) $p_i$, sort by $p_i\cdot n$. Never order by filename or Instance Number alone. Compare sorted increments with the prespecified protocol spacing when available; flag duplicate positions, outlier increments and gaps. If expected spacing or source instance count is unavailable, regularly omitted slices cannot be ruled out from positions alone; hold coverage for adjudication.

`PatientID` may exist in a source header but is never read for identity by this prototype. The upstream reader must validate privacy under the approved procedure and expose only pseudonymous link fields and required geometric/acquisition values to QC.

## NIfTI header metadata

Require exactly three positive spatial dimensions, units explicitly normalized to mm, and a finite nonsingular 4×4 affine in explicitly declared RAS+ coordinates. Derive voxel spacing from spatial affine column norms; compare to declared spacing if supplied. At least one coded qform or sform must be valid. If both are coded, they must agree within a versioned tolerance or be held; never silently choose the preferred form. Oblique directions are retained from the affine. A fourth dimension is rejected as `UNEXPLAINED_4D`; it requires a separately approved interpretation and a versioned derived 3D selection. A readable array alone does not establish a correct or complete scan.

## Integrity, privacy and failure behavior

SHA-256 is over exact source bytes. For a DICOM series, keep per-file digests in the restricted file-member inventory; an optional versioned series-list digest is not a replacement for each member hash. Use sanitized relative paths rooted in approved storage; reject absolute paths, traversal, missing files, digest mismatch and symlink escape. Never write restricted file lists, headers or IDs to the repository.

Malformed/missing metadata, incomplete series, inconsistent geometry, duplicates, gaps, non-T1w sequences, unreadable/unsupported transfer syntax, corrupted files, artifacts, incomplete coverage, ambiguous reconstruction, failed linkage or privacy concern are `hold` with a reason code pending authorized review. No automatic repair, deletion, interpolation of missing slices or silent transform choice. Small-cell QC counts require disclosure review. Rejected/held sources remain unchanged in controlled storage; derived files need a separate approved location, checksum, conversion software/version and transform history.
