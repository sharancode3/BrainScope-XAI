"""Synthetic-only tests for Phase 2 manifest validation; no project images are used."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.phase2_manifest_validator import validate_manifest


def record(**changes):
    row = {
        "schema_version": "1.0", "source_code": "SYNTH", "release_id": "FIXTURE",
        "permission_ref": "SYNTHETIC_FIXTURE", "governance_status": "approved",
        "record_key": "record-1", "patient_key": "patient-1", "linkage_group_key": "group-1",
        "linkage_basis": "within_source_only", "exam_key": "exam-1",
        "series_key": "series-1", "image_key": "image-1", "site_key": "site-a",
        "scanner_vendor": "fixture", "scanner_model": "fixture", "field_strength_t": "3.0",
        "protocol_code": "fixture", "sequence_code": "T1w", "exam_day": "0",
        "is_index": "true", "source_label": "fixture-label",
        "reference_source": "fixture-reference", "assessor_role": "fixture-reviewer",
        "reference_offset_days": "0", "mapping_version": "fixture-v1",
        "research_label": "Mild Demented", "eligibility": "eligible",
        "reason_codes": "", "missingness": "{}", "partition": "train",
        "partition_version": "fixture-partition-v1", "input_format": "PNG",
        "relative_path": "image-1.png", "sha256": "",
    }
    row.update(changes)
    return row


class Phase2ManifestValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "image-1.png").write_bytes(b"synthetic-image-one")
        (self.root / "image-2.png").write_bytes(b"synthetic-image-two")

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, rows, fields=None):
        path = self.root / "phase2-development.csv"
        columns = fields or list(rows[0])
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def valid_rows(self):
        first_path = self.root / "image-1.png"
        second_path = self.root / "image-2.png"
        first = record(sha256=hashlib.sha256(first_path.read_bytes()).hexdigest())
        second = record(
            record_key="record-2", patient_key="patient-2", linkage_group_key="group-2", exam_key="exam-2",
            series_key="series-2", image_key="image-2", site_key="site-b",
            research_label="Non Demented", partition="tune", relative_path="image-2.png",
            sha256=hashlib.sha256(second_path.read_bytes()).hexdigest(),
        )
        return [first, second]

    def test_accepts_disjoint_synthetic_development_groups(self):
        path = self.write_manifest(self.valid_rows())
        result = validate_manifest(path, self.root)
        self.assertTrue(result.valid, result.public_summary())
        self.assertEqual(result.public_summary()["warning_counts"], {})

    def test_rejects_phase1_image_only_manifest(self):
        path = self.write_manifest([], fields=["image_path", "class_name", "label", "split"])
        result = validate_manifest(path, self.root)
        self.assertFalse(result.valid)
        self.assertGreaterEqual(result.public_summary()["error_counts"]["REQUIRED_COLUMN_MISSING"], 1)

    def test_rejects_patient_in_two_development_partitions(self):
        rows = self.valid_rows()
        rows[1].update(patient_key="patient-1", linkage_group_key="group-1", exam_key="exam-2",
                   is_index="false", exam_day="10")
        path = self.write_manifest(rows)
        result = validate_manifest(path, self.root)
        self.assertIn("PATIENT_PARTITION_OVERLAP", result.public_summary()["error_counts"])

    def test_requires_custodian_link_for_cross_source_group(self):
        rows = self.valid_rows()
        rows[1].update(source_code="SECOND_SOURCE", linkage_group_key="group-1", linkage_basis="within_source_only")
        path = self.write_manifest(rows)
        errors = validate_manifest(path, self.root).public_summary()["error_counts"]
        self.assertIn("CROSS_SOURCE_LINKAGE_UNVERIFIED", errors)

        rows[0]["linkage_basis"] = "custodian_link"
        rows[1].update(linkage_basis="custodian_link", partition="train", exam_day="10", is_index="false")
        path = self.write_manifest(rows)
        result = validate_manifest(path, self.root)
        self.assertTrue(result.valid, result.public_summary())

    def test_requires_structured_missingness_and_stable_series_parent(self):
        first, _ = self.valid_rows()
        second = dict(first)
        second.update(record_key="record-2", image_key="image-2", patient_key="patient-2",
                      linkage_group_key="group-2", exam_key="exam-2", is_index="true",
                      series_key="series-1", relative_path="image-2.png",
                      sha256=hashlib.sha256((self.root / "image-2.png").read_bytes()).hexdigest(),
                      missingness="not-json")
        path = self.write_manifest([first, second])
        errors = validate_manifest(path, self.root).public_summary()["error_counts"]
        self.assertIn("SERIES_HAS_MULTIPLE_EXAMS", errors)
        self.assertIn("INVALID_MISSINGNESS_MAP", errors)

    def test_rejects_external_locked_before_resolving_case_files(self):
        row = record(partition="external_locked", relative_path="must-not-be-opened.png")
        path = self.write_manifest([row])
        result = validate_manifest(path, self.root)
        errors = result.public_summary()["error_counts"]
        self.assertEqual(errors, {"EXTERNAL_LOCKED_NOT_ACCESSIBLE": 1})

    def test_flags_duplicate_paths_and_exact_byte_repeats_without_identifiers(self):
        rows = self.valid_rows()
        rows[1]["relative_path"] = rows[0]["relative_path"]
        rows[1]["sha256"] = rows[0]["sha256"]
        path = self.write_manifest(rows)
        result = validate_manifest(path, self.root)
        warnings = result.public_summary()["warning_counts"]
        self.assertEqual(warnings.get("DUPLICATE_PATH_REVIEW"), 1)
        self.assertEqual(warnings.get("EXACT_BYTE_REPEAT_REVIEW"), 1)
        serialized = json.dumps(result.public_summary())
        self.assertNotIn("patient-1", serialized)
        self.assertNotIn("image-1.png", serialized)

    def test_reports_invalid_label_missing_file_and_hash_mismatch(self):
        rows = self.valid_rows()
        rows[0].update(research_label="Unknown", relative_path="missing.png")
        path = self.write_manifest(rows)
        errors = validate_manifest(path, self.root).public_summary()["error_counts"]
        self.assertIn("INVALID_RESEARCH_LABEL", errors)
        self.assertIn("INPUT_FILE_MISSING_OR_OUTSIDE_ROOT", errors)

        rows = self.valid_rows()
        rows[0]["sha256"] = "0" * 64
        path = self.write_manifest(rows)
        errors = validate_manifest(path, self.root).public_summary()["error_counts"]
        self.assertIn("SHA256_MISMATCH", errors)

    def test_rejects_conflicting_index_exam(self):
        first, _ = self.valid_rows()
        later = dict(first)
        later.update(record_key="record-later", image_key="image-later", exam_key="exam-later",
                     series_key="series-later", exam_day="10", is_index="true",
                     relative_path="image-2.png",
                     sha256=hashlib.sha256((self.root / "image-2.png").read_bytes()).hexdigest())
        first.update(is_index="false")
        path = self.write_manifest([first, later])
        errors = validate_manifest(path, self.root).public_summary()["error_counts"]
        self.assertIn("INDEX_EXAM_NOT_EARLIEST", errors)


if __name__ == "__main__":
    unittest.main()