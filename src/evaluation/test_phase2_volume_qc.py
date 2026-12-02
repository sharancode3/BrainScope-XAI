"""Synthetic metadata-only geometry tests. No MRI or patient data are read."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.volume_qc import validate_dicom_series, validate_native_format, validate_nifti_header, verify_file_sha256


def safe_metadata(**overrides):
    values = {
        "source_code": "SYNTH", "release_id": "FIXTURE", "permission_ref": "FIXTURE_ONLY",
        "governance_status": "approved", "deidentification_status": "verified",
        "linkage_basis": "within_source_only", "patient_key": "pseudonym-1",
        "exam_key": "exam-1", "series_key": "series-1", "site_key": "site-1",
        "scanner_vendor": "fixture", "scanner_model": "fixture", "field_strength_t": 3.0,
        "protocol_code": "protocol-1", "sequence_code": "T1w", "partition": "unassigned",
        "relative_path": "fixture/native.dcm", "source_sha256": "a" * 64,
    }
    values.update(overrides)
    return values


def dicom_slice(position, **overrides):
    record = safe_metadata(
        source_format="DICOM_SERIES", relative_path=f"fixture/slice-{position}.dcm",
        source_sha256=hashlib.sha256(f"synthetic-dicom-slice-{position}".encode()).hexdigest(),
        image_orientation_patient=[1, 0, 0, 0, 1, 0],
        image_position_patient=[0, 0, position], pixel_spacing_mm=[0.8, 0.8],
        rows=256, columns=256,
    )
    record.update(overrides)
    return record


def nifti_header(**overrides):
    affine = np.diag([1.0, 1.0, 1.2, 1.0])
    metadata = safe_metadata(
        source_format="NIFTI", relative_path="fixture/native.nii", shape=[128, 128, 96],
        spatial_unit="mm", coordinate_system="RAS+", qform_code=1, sform_code=1,
        qform=affine.copy(), sform=affine.copy(), voxel_spacing_mm=[1.0, 1.0, 1.2],
    )
    metadata.update(overrides)
    return metadata


class VolumeGeometryQCTests(unittest.TestCase):
    def test_orders_forward_and_reversed_dicom_positions_geometrically(self):
        forward = validate_dicom_series([dicom_slice(0), dicom_slice(1), dicom_slice(2)])
        reversed_result = validate_dicom_series([dicom_slice(2), dicom_slice(1), dicom_slice(0)])
        self.assertEqual(forward.status, "pass", forward.reason_codes)
        self.assertEqual(forward.ordered_slice_indices, (0, 1, 2))
        self.assertEqual(reversed_result.status, "pass", reversed_result.reason_codes)
        self.assertEqual(reversed_result.ordered_slice_indices, (2, 1, 0))

    def test_holds_duplicate_positions(self):
        repeated_position = dicom_slice(
            1, source_sha256=hashlib.sha256(b"different-bytes-same-position").hexdigest()
        )
        result = validate_dicom_series([dicom_slice(0), dicom_slice(1), repeated_position])
        self.assertIn("DUPLICATE_SLICE_POSITION", result.reason_codes)

    def test_flags_gap_against_prespecified_spacing(self):
        result = validate_dicom_series([dicom_slice(0), dicom_slice(1), dicom_slice(3)], expected_slice_spacing_mm=1)
        self.assertIn("SLICE_GAP", result.reason_codes)
        self.assertIn("NONUNIFORM_SLICE_SPACING", result.reason_codes)

    def test_flags_nonuniform_spacing_without_protocol_spacing(self):
        result = validate_dicom_series([dicom_slice(0), dicom_slice(1), dicom_slice(2.4), dicom_slice(3.4)])
        self.assertIn("NONUNIFORM_SLICE_SPACING", result.reason_codes)

    def test_rejects_nonorthogonal_direction_vectors(self):
        bad = dicom_slice(1, image_orientation_patient=[1, 0, 0, 0.1, 1, 0])
        result = validate_dicom_series([dicom_slice(0), bad])
        self.assertIn("INVALID_ORIENTATION_VECTORS", result.reason_codes)

    def test_rejects_nonpositive_pixel_spacing(self):
        bad = dicom_slice(1, pixel_spacing_mm=[0, 0.8])
        result = validate_dicom_series([dicom_slice(0), bad])
        self.assertIn("INVALID_PIXEL_SPACING", result.reason_codes)

    def test_rejects_inconsistent_series_and_linkage_fields(self):
        result = validate_dicom_series([dicom_slice(0), dicom_slice(1, series_key="other-series")])
        self.assertIn("INCONSISTENT_SERIES_LINKAGE", result.reason_codes)

    def test_patientid_does_not_replace_pseudonymous_linkage(self):
        record = dicom_slice(0, patient_key="", PatientID="not-a-linkage-key")
        result = validate_dicom_series([record, dicom_slice(1)])
        self.assertIn("REQUIRED_METADATA_MISSING", result.reason_codes)
        self.assertNotIn("PatientID", repr(result))

    def test_rejects_external_locked_records_before_geometry(self):
        records = [
            dicom_slice(0, partition="external_locked", image_position_patient=None),
            dicom_slice(1, partition="external_locked", image_position_patient=None),
        ]
        result = validate_dicom_series(records)
        self.assertEqual(result.reason_codes, ("EXTERNAL_LOCKED_NOT_ACCESSIBLE",))
        nifti = validate_nifti_header(nifti_header(partition="external_locked", qform=None, sform=None))
        self.assertEqual(nifti.reason_codes, ("EXTERNAL_LOCKED_NOT_ACCESSIBLE",))

    def test_rejects_phase1_jpegs_as_volume_inputs(self):
        reasons = validate_native_format("DICOM_SERIES", ["Mild_Demented/mild_1.jpg", "Mild_Demented/mild_2.jpg"])
        self.assertEqual(reasons, ("2D_IMAGES_ARE_NOT_VOLUMES",))

    def test_accepts_valid_nifti_header_without_reading_voxels(self):
        result = validate_nifti_header(nifti_header())
        self.assertEqual(result.status, "pass", result.reason_codes)
        self.assertEqual(result.spacing_mm, (1.0, 1.0, 1.2))

    def test_holds_duplicate_instance_hashes(self):
        first = dicom_slice(0)
        repeated = dicom_slice(1, source_sha256=first["source_sha256"])
        result = validate_dicom_series([first, repeated])
        self.assertIn("DUPLICATE_INSTANCE_BYTES", result.reason_codes)

    def test_holds_conflicting_qform_and_sform(self):
        other = np.diag([1.0, 1.0, 1.2, 1.0]); other[0, 3] = 4
        result = validate_nifti_header(nifti_header(sform=other))
        self.assertIn("QFORM_SFORM_CONFLICT", result.reason_codes)

    def test_holds_singular_affine(self):
        singular = np.diag([1.0, 1.0, 0.0, 1.0])
        result = validate_nifti_header(nifti_header(qform=singular, sform=singular, voxel_spacing_mm=[1, 1, 0]))
        self.assertIn("SINGULAR_AFFINE", result.reason_codes)

    def test_holds_unexplained_fourth_dimension(self):
        result = validate_nifti_header(nifti_header(shape=[128, 128, 96, 2]))
        self.assertIn("UNEXPLAINED_4D", result.reason_codes)

    def test_requires_pseudonymous_linkage_for_nifti(self):
        result = validate_nifti_header(nifti_header(patient_key=""))
        self.assertIn("REQUIRED_METADATA_MISSING", result.reason_codes)

    def test_verifies_synthetic_file_checksum_and_safe_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.nii"
            path.write_bytes(b"synthetic metadata fixture; not a volume")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            approved = {"governance_status": "approved", "deidentification_status": "verified", "partition": "train"}
            self.assertEqual(verify_file_sha256(temp, "fixture.nii", digest, **approved), ())
            self.assertIn("SOURCE_SHA256_MISMATCH", verify_file_sha256(temp, "fixture.nii", "0" * 64, **approved))
            self.assertIn("UNSAFE_RELATIVE_PATH", verify_file_sha256(temp, "../escape.nii", digest, **approved))

    def test_checksum_reader_refuses_unapproved_or_locked_path_before_open(self):
        missing_root = Path("this-path-must-not-be-opened")
        self.assertEqual(
            verify_file_sha256(missing_root, "missing.nii", "0" * 64, partition="external_locked"),
            ("EXTERNAL_LOCKED_NOT_ACCESSIBLE",),
        )
        self.assertEqual(
            verify_file_sha256(missing_root, "missing.nii", "0" * 64, partition="train"),
            ("GOVERNANCE_NOT_APPROVED",),
        )


if __name__ == "__main__":
    unittest.main()