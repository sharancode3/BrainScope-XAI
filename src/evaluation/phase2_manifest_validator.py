"""Validate an authorized Phase 2 2D development manifest without exposing row values."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


CLASS_LABELS = {
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
}
REQUIRED_FIELDS = {
    "schema_version", "source_code", "release_id", "permission_ref",
    "governance_status", "record_key", "patient_key", "linkage_group_key",
    "linkage_basis", "exam_key",
    "series_key", "image_key", "site_key", "scanner_vendor",
    "scanner_model", "field_strength_t", "protocol_code", "sequence_code",
    "exam_day", "is_index", "source_label", "reference_source",
    "assessor_role", "reference_offset_days", "mapping_version",
    "research_label", "eligibility", "reason_codes", "missingness",
    "partition", "partition_version", "input_format", "relative_path",
    "sha256",
}
PARTITIONS = {"train", "tune", "calibration", "unassigned"}
LINKAGE_BASES = {"custodian_link", "documented_disjoint", "within_source_only"}
HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class ValidationResult:
    errors: list[tuple[str, int | None]] = field(default_factory=list)
    warnings: list[tuple[str, int | None]] = field(default_factory=list)

    @property
    def valid(self):
        return not self.errors

    def public_summary(self):
        """Return aggregate codes only; never emit paths, IDs or row values."""
        return {
            "valid": self.valid,
            "error_counts": dict(sorted(Counter(code for code, _ in self.errors).items())),
            "warning_counts": dict(sorted(Counter(code for code, _ in self.warnings).items())),
        }


def _issue(result, code, row_number=None, warning=False):
    (result.warnings if warning else result.errors).append((code, row_number))


def validate_manifest(manifest_path, data_root):
    """Validate one authorized development manifest; never invoke on locked data.

    Row numbers are retained for controlled caller-side debugging but public_summary
    deliberately omits them. The CLI emits only aggregate issue-code counts.
    """
    result = ValidationResult()
    manifest_path = Path(manifest_path)
    try:
        root = Path(data_root).resolve(strict=True)
        if not root.is_dir():
            raise OSError
    except (OSError, RuntimeError):
        _issue(result, "DATA_ROOT_UNAVAILABLE")
        return result
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                _issue(result, "DUPLICATE_COLUMN")
                return result
            missing = REQUIRED_FIELDS.difference(fields)
            for _ in sorted(missing):
                _issue(result, "REQUIRED_COLUMN_MISSING")
            if missing:
                return result
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        _issue(result, "MANIFEST_UNREADABLE")
        return result

    if not rows:
        _issue(result, "NO_RECORDS")
        return result
    if any(None in row for row in rows):
        _issue(result, "ROW_WIDTH_MISMATCH")

    # Refuse the locked partition before resolving or hashing any case files.
    if any(row.get("partition", "").strip() == "external_locked" for row in rows):
        _issue(result, "EXTERNAL_LOCKED_NOT_ACCESSIBLE")
        return result

    record_keys = set()
    image_keys = set()
    path_rows = defaultdict(list)
    hash_rows = defaultdict(list)
    group_partitions = defaultdict(set)
    group_exams = defaultdict(set)
    group_sources = defaultdict(set)
    group_linkage_bases = defaultdict(set)
    patient_groups = {}
    exam_parent = {}
    series_parent = {}
    exam_index = {}
    exam_days = {}
    exam_labels = {}
    exam_series = defaultdict(set)
    for row_number, row in enumerate(rows, start=2):
        if None in row:
            continue
        values = {key: (row.get(key) or "").strip() for key in REQUIRED_FIELDS}
        if any(not value for key, value in values.items() if key not in {"reason_codes", "missingness"}):
            _issue(result, "REQUIRED_VALUE_MISSING", row_number)
            continue
        if values["governance_status"] != "approved":
            _issue(result, "GOVERNANCE_NOT_APPROVED", row_number)
        if values["linkage_basis"] not in LINKAGE_BASES:
            _issue(result, "LINKAGE_BASIS_UNRESOLVED", row_number)
        try:
            missingness = json.loads(values["missingness"])
            if not isinstance(missingness, dict) or any(
                not isinstance(state, str)
                or state not in {"not_collected", "withheld", "unknown", "not_applicable"}
                for state in missingness.values()
            ):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            _issue(result, "INVALID_MISSINGNESS_MAP", row_number)
        if values["eligibility"] != "eligible":
            _issue(result, "RECORD_NOT_ELIGIBLE", row_number)
        if values["research_label"] not in CLASS_LABELS:
            _issue(result, "INVALID_RESEARCH_LABEL", row_number)
        if values["input_format"] not in {"JPEG", "PNG"}:
            _issue(result, "UNSUPPORTED_2D_INPUT_FORMAT", row_number)
        if values["partition"] not in PARTITIONS:
            _issue(result, "INVALID_DEVELOPMENT_PARTITION", row_number)
        elif values["partition"] != "unassigned" and not values["partition_version"]:
            _issue(result, "PARTITION_VERSION_MISSING", row_number)
        if values["is_index"].lower() not in {"true", "false"}:
            _issue(result, "INVALID_INDEX_FLAG", row_number)
        if not HASH_PATTERN.fullmatch(values["sha256"]):
            _issue(result, "INVALID_SHA256", row_number)
        try:
            float_strength = float(values["field_strength_t"])
            if float_strength <= 0:
                raise ValueError
            int(values["exam_day"])
            int(values["reference_offset_days"])
        except ValueError:
            _issue(result, "INVALID_NUMERIC_METADATA", row_number)

        for field_name in ("record_key", "image_key"):
            bucket = record_keys if field_name == "record_key" else image_keys
            if values[field_name] in bucket:
                _issue(result, "DUPLICATE_RECORD_KEY" if field_name == "record_key" else "DUPLICATE_IMAGE_KEY", row_number)
            bucket.add(values[field_name])

        partition = values["partition"]
        patient = values["patient_key"]
        exam = values["exam_key"]
        series = values["series_key"]
        source_patient = (values["source_code"], patient)
        group = values["linkage_group_key"]
        if source_patient in patient_groups and patient_groups[source_patient] != group:
            _issue(result, "PATIENT_LINKAGE_INCONSISTENT", row_number)
        patient_groups[source_patient] = group
        group_partitions[group].add(partition)
        group_sources[group].add(values["source_code"])
        group_linkage_bases[group].add(values["linkage_basis"])
        exam_identity = (values["source_code"], exam)
        group_exams[group].add(exam_identity)
        if exam_identity in exam_parent and exam_parent[exam_identity] != source_patient:
            _issue(result, "EXAM_HAS_MULTIPLE_PATIENTS", row_number)
        exam_parent[exam_identity] = source_patient
        series_identity = (values["source_code"], series)
        if series_identity in series_parent and series_parent[series_identity] != exam_identity:
            _issue(result, "SERIES_HAS_MULTIPLE_EXAMS", row_number)
        series_parent[series_identity] = exam_identity
        try:
            day = int(values["exam_day"])
            index_flag = values["is_index"].lower() == "true"
            if exam_identity in exam_days and exam_days[exam_identity] != day:
                _issue(result, "EXAM_DAY_INCONSISTENT", row_number)
            if exam_identity in exam_index and exam_index[exam_identity] != index_flag:
                _issue(result, "INDEX_FLAG_INCONSISTENT", row_number)
            if exam_identity in exam_labels and exam_labels[exam_identity] != (values["research_label"], values["mapping_version"], values["reference_source"]):
                _issue(result, "EXAM_REFERENCE_INCONSISTENT", row_number)
            exam_days[exam_identity] = day
            exam_index[exam_identity] = index_flag
            exam_labels[exam_identity] = (values["research_label"], values["mapping_version"], values["reference_source"])
        except ValueError:
            pass
        exam_series[exam_identity].add(series)

        relative = Path(values["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            _issue(result, "UNSAFE_RELATIVE_PATH", row_number)
            continue
        candidate = root / relative
        try:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise OSError
        except (OSError, RuntimeError):
            _issue(result, "INPUT_FILE_MISSING_OR_OUTSIDE_ROOT", row_number)
            continue
        suffix = resolved.suffix.lower()
        if (values["input_format"] == "JPEG" and suffix not in {".jpg", ".jpeg"}) or (
            values["input_format"] == "PNG" and suffix != ".png"
        ):
            _issue(result, "FORMAT_EXTENSION_MISMATCH", row_number)
        normalized_path = str(resolved).casefold()
        path_rows[normalized_path].append(row_number)
        actual_hash = hashlib.sha256()
        try:
            with resolved.open("rb") as image_file:
                for block in iter(lambda: image_file.read(1024 * 1024), b""):
                    actual_hash.update(block)
        except OSError:
            _issue(result, "INPUT_FILE_UNREADABLE", row_number)
            continue
        actual_digest = actual_hash.hexdigest()
        if HASH_PATTERN.fullmatch(values["sha256"]) and actual_digest != values["sha256"]:
            _issue(result, "SHA256_MISMATCH", row_number)
        hash_rows[actual_digest].append(row_number)

    for partitions in group_partitions.values():
        if len(partitions) > 1:
            _issue(result, "PATIENT_PARTITION_OVERLAP")
    for group, sources in group_sources.items():
        if len(sources) > 1 and group_linkage_bases[group] != {"custodian_link"}:
            _issue(result, "CROSS_SOURCE_LINKAGE_UNVERIFIED")
    for _, exams in group_exams.items():
        if len(exams) > 1:
            _issue(result, "MULTIPLE_EXAMS_REVIEW", warning=True)
        indexed = [exam for exam in exams if exam_index.get(exam, False)]
        if len(indexed) != 1:
            _issue(result, "INDEX_EXAM_COUNT_INVALID")
            continue
        valid_days = [exam_days[exam] for exam in exams if exam in exam_days]
        earliest = min(valid_days) if valid_days else None
        earliest_exams = [exam for exam in exams if exam_days.get(exam) == earliest]
        if len(earliest_exams) > 1:
            _issue(result, "INDEX_EXAM_DAY_TIE")
        elif indexed[0] != earliest_exams[0]:
            _issue(result, "INDEX_EXAM_NOT_EARLIEST")
    for exams in exam_series.values():
        if len(exams) > 1:
            _issue(result, "MULTIPLE_SERIES_REVIEW", warning=True)
    for row_numbers in path_rows.values():
        if len(row_numbers) > 1:
            _issue(result, "DUPLICATE_PATH_REVIEW", row_numbers[1], warning=True)
    for row_numbers in hash_rows.values():
        if len(row_numbers) > 1:
            _issue(result, "EXACT_BYTE_REPEAT_REVIEW", row_numbers[1], warning=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate an authorized Phase 2 2D development manifest.")
    parser.add_argument("manifest", help="Development-manifest CSV; never pass a locked external cohort")
    parser.add_argument("--data-root", required=True, help="Approved root for development 2D image files")
    args = parser.parse_args(argv)
    result = validate_manifest(args.manifest, args.data_root)
    print(json.dumps(result.public_summary(), sort_keys=True))
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())