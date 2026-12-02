# Phase 2 cohort manifest specification v1.0 (proposed)

No patient records exist in this package. This is a specification for a **separate, restricted** manifest, never extra columns in the Phase 1 CSV. Grain: one row per native series/reconstruction volume; normalized patient, exam and reference tables may be joined by the keys below. A multislice DICOM series is one volume, not one patient per file. A controlled file-membership table binds each constituent file to its volume. Do not commit populated tables, source identifiers, direct dates or clinical free text.

R = required at intake; A = required to admit an eligible record to the relevant analysis (otherwise hold); O = optional, with reason if missing. Unavailable values are null, not zero or guessed. At intake with unresolved identity keep only an isolated staging record, never mint a patient from an image. Register versioned enumerations and mapping changes before use.

| Field(s) | Level / rule | Type, permitted values or validation |
|---|---|---|
| `schema_version`, `source_code`, `release_id`, `record_key` | R, row | `1.0`; approved dictionary of source/release codes; opaque staging key unique in release. |
| `permission_ref`, `governance_status` | R, release | Controlled decision reference (null while pending); `pending`, `approved`, `denied`, `expired`. Only approved scope allows intake of restricted records; a status flag does not grant permission. |
| `patient_key`, `exam_key`, `series_key`, `volume_key` | A | Non-identifying custodian-issued tokens, namespaced by source. Patient stable across visits; one exam has one patient, one series one exam, one volume one series. Volume token distinguishes reconstructions, unique within release. A re-export is not a new person. |
| `linkage_group_key`, `linkage_basis` | A, patient | Approved grouping across sources/sites or documented single-source scope; `custodian_link`, `documented_disjoint`, `within_source_only`, `unresolved`. Local tokens from different sources cannot prove disjointness. |
| `site_key`, `scanner_vendor`, `scanner_model`, `field_strength_t` | Site A for site comparisons; others O, assess missingness before approval | Coded site, dictionary vendor/model, finite positive tesla. No institution address or scanner serial number. |
| `protocol_code`, `sequence_code`, `reconstruction_code` | A for volume comparison; reconstruction O if unambiguous | Versioned acquisition protocol and sequence vocabulary (e.g. `T1w`, `T2w`, `FLAIR`, `other`); use documented original/derived status. No inference from path names. |
| `exam_day`, `is_index` | A, exam | Integer days from a permitted patient-specific origin, not real dates. Boolean/null. Proposed index: earliest eligible exam by study day. Resolve tied exams with a locked acquisition-priority rule or hold. Same index flag for every volume in the exam. No outcome-based selection. |
| `native_format`, `relative_path`, `sha256` | A, volume/file | `NIfTI`, `NIfTI_GZ`, `DICOM_SERIES`; approved extension needed for other formats. Relative to restricted root, forbid absolute paths, `..`, identifiers and symlink escape. Per-file 64 lowercase hex SHA-256 over exact stored bytes. For DICOM, path to series and digest of versioned file list (UTF-8 lines sorted by sanitized relative path: path, tab, per-file digest, LF); retain each member path and digest in controlled storage. |
| `shape_vox`, `spacing_mm`, `orientation_axes`, `voxel_to_world_mm` | A for 3D | Three positive integer image dimensions and three positive finite voxel edge spacings in matching axis order. Three orthogonal anatomical axis codes and finite 4x4 voxel-to-world affine in declared RAS+ coordinates; record conversion convention from DICOM LPS if applicable. Retain native direction cosines/obliquity in geometry, not just axis labels. Unresolved geometry fails 3D admission. |
| `source_label`, `reference_source`, `assessor_role`, `reference_offset_days` | A for supervised analysis, exam | Keep original controlled clinical code, reference instrument/criteria and version, assessor role (not name), signed integer assessment day minus exam day. No free-text notes. Apply a prespecified timing window and conflict policy. |
| `mapping_version`, `research_label` | Conditional A | Null until independently reviewed mapping is approved. Proposed vocabulary `Mild Demented`, `Moderate Demented`, `Non Demented`, `Very Mild Demented` **only** if defensible. An unmappable source label stays unchanged; derived label stays null. |
| `eligibility`, `reason_codes`, `qc_status`, `missingness` | R | `pending`, `eligible`, `excluded`; QC `not_assessed`, `pass`, `hold`, `fail`. Pending/excluded requires reason codes (e.g. `linkage_missing`, `reference_unmapped`, [volume QC reasons](volume_readiness.md)). Map each absent field to `not_collected`, `withheld`, `unknown` or `not_applicable`. No silent imputation. |
| `partition`, `partition_version` | R, patient group | `unassigned` by default; `train`, `tune`, `calibration`, `external_locked` only after [gates](partition_plan.md). Version null before assignment. Same group cannot have multiple assigned partitions, including across releases. |

**Example non-identifying state rows (field combinations only, not cohort records):**

| Condition | Eligibility | Missingness example | Research label | Partition |
|---|---|---|---|---|
| No approved reference crosswalk | `pending` | `research_label: unknown` | null | `unassigned` |
| Custodian withholds linkage | `pending` | `patient_key: withheld` | null | `unassigned` |

Validate field types, requiredness, key-parent dependencies, per-patient index uniqueness, file membership/checksums, reference window, mapping version, consent scope, eligible-only assignment and cross-partition group intersections before a release. Report aggregate failure counts with appropriate small-cell protections. There are no authorized rows to validate now.
