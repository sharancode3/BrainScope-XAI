"""Metadata-only structural MRI geometry checks for authorized future releases.

This module does not parse DICOM/NIfTI bytes or inspect image voxels. A trusted,
approved reader must provide de-identified metadata records. Result objects never
echo record identifiers, file paths, or clinical values.
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re

import numpy as np


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PARTITIONS = {"train", "tune", "calibration", "unassigned"}
_LINKAGE_BASES = {"custodian_link", "documented_disjoint", "within_source_only"}
_COMMON_FIELDS = (
    "source_code", "release_id", "permission_ref", "governance_status",
    "deidentification_status", "linkage_basis", "patient_key", "exam_key",
    "series_key", "site_key", "scanner_vendor", "scanner_model",
    "field_strength_t", "protocol_code", "sequence_code", "partition",
    "relative_path", "source_sha256",
)


@dataclass(frozen=True)
class VolumeQCResult:
    status: str
    reason_codes: tuple[str, ...]
    ordered_slice_indices: tuple[int, ...] = ()
    spacing_mm: tuple[float, ...] = ()


def _result(reasons, order=(), spacing=()):
    codes = tuple(sorted(set(reasons)))
    if np.isscalar(spacing) and spacing is not None:
        spacing = (float(spacing),)
    return VolumeQCResult("pass" if not codes else "hold", codes, tuple(order), tuple(spacing or ()))


def validate_native_format(format_code, relative_paths):
    """Reject 2D image collections as volumes and check declared native extensions."""
    paths = [Path(p) for p in relative_paths]
    code = str(format_code or "").upper()
    if not paths:
        return ("SOURCE_FILES_MISSING",)
    if any(path.suffix.lower() in {".jpg", ".jpeg", ".png"} for path in paths):
        return ("2D_IMAGES_ARE_NOT_VOLUMES",)
    if code == "NIFTI":
        if len(paths) != 1 or paths[0].suffix.lower() != ".nii":
            return ("NIFTI_PATH_FORMAT_MISMATCH",)
    elif code == "NIFTI_GZ":
        if len(paths) != 1 or "".join(paths[0].suffixes[-2:]).lower() != ".nii.gz":
            return ("NIFTI_PATH_FORMAT_MISMATCH",)
    elif code == "DICOM_SERIES":
        pass
    else:
        return ("UNSUPPORTED_NATIVE_FORMAT",)
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        return ("UNSAFE_RELATIVE_PATH",)
    return ()


def _common_metadata_reasons(metadata, expected_format):
    reasons = []
    for field in _COMMON_FIELDS:
        value = metadata.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            reasons.append("REQUIRED_METADATA_MISSING")
    if metadata.get("governance_status") != "approved":
        reasons.append("GOVERNANCE_NOT_APPROVED")
    if metadata.get("deidentification_status") != "verified":
        reasons.append("DEIDENTIFICATION_UNVERIFIED")
    if metadata.get("linkage_basis") not in _LINKAGE_BASES:
        reasons.append("LINKAGE_BASIS_UNRESOLVED")
    if metadata.get("partition") == "external_locked":
        reasons.append("EXTERNAL_LOCKED_NOT_ACCESSIBLE")
    elif metadata.get("partition") not in _PARTITIONS:
        reasons.append("INVALID_PARTITION")
    if metadata.get("sequence_code") != "T1w":
        reasons.append("UNSUPPORTED_SEQUENCE")
    if not _SHA256.fullmatch(str(metadata.get("source_sha256", ""))):
        reasons.append("INVALID_SOURCE_SHA256")
    try:
        field_strength = float(metadata.get("field_strength_t", 0))
        if not math.isfinite(field_strength) or field_strength <= 0:
            raise ValueError
    except (TypeError, ValueError):
        reasons.append("INVALID_FIELD_STRENGTH")
    if metadata.get("source_format") != expected_format:
        reasons.append("SOURCE_FORMAT_MISMATCH")
    paths = metadata.get("relative_paths")
    if paths is None:
        paths = [metadata.get("relative_path", "")]
    reasons.extend(validate_native_format(expected_format, paths))
    return reasons


def _number_vector(value, length):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        return None
    return vector


def validate_dicom_series(records, expected_slice_spacing_mm=None, position_tolerance_mm=0.05):
    """Check one de-identified DICOM series from already parsed safe metadata.

    Slice ordering is derived only from Image Position (Patient) projected onto
    the normal computed from Image Orientation (Patient). Instance Number and
    filenames are deliberately not accepted as geometry inputs.
    """
    reasons = []
    if not records:
        return _result(["SOURCE_FILES_MISSING"])
    preflight = []
    if any(record.get("partition") == "external_locked" for record in records):
        preflight.append("EXTERNAL_LOCKED_NOT_ACCESSIBLE")
    if any(record.get("governance_status") != "approved" for record in records):
        preflight.append("GOVERNANCE_NOT_APPROVED")
    if any(record.get("deidentification_status") != "verified" for record in records):
        preflight.append("DEIDENTIFICATION_UNVERIFIED")
    if preflight:
        return _result(preflight)
    for record in records:
        reasons.extend(_common_metadata_reasons(record, "DICOM_SERIES"))
    digests = [record.get("source_sha256") for record in records]
    if len(set(digests)) != len(digests):
        reasons.append("DUPLICATE_INSTANCE_BYTES")
    parent_fields = ("source_code", "patient_key", "exam_key", "series_key", "site_key", "partition")
    for field in parent_fields:
        if len({str(record.get(field, "")) for record in records}) != 1 or not records[0].get(field):
            reasons.append("INCONSISTENT_SERIES_LINKAGE")

    orientations = []
    spacings = []
    positions = []
    dimensions = []
    for record in records:
        orientation = _number_vector(record.get("image_orientation_patient"), 6)
        position = _number_vector(record.get("image_position_patient"), 3)
        pixel_spacing = _number_vector(record.get("pixel_spacing_mm"), 2)
        if orientation is None or position is None:
            reasons.append("INVALID_DICOM_SLICE_GEOMETRY")
            continue
        if pixel_spacing is None or (pixel_spacing <= 0).any():
            reasons.append("INVALID_PIXEL_SPACING")
            continue
        row_direction, column_direction = orientation[:3], orientation[3:]
        row_norm, column_norm = np.linalg.norm(row_direction), np.linalg.norm(column_direction)
        if (abs(row_norm - 1) > 1e-3 or abs(column_norm - 1) > 1e-3
                or abs(float(np.dot(row_direction, column_direction))) > 1e-3):
            reasons.append("INVALID_ORIENTATION_VECTORS")
            continue
        normal = np.cross(row_direction, column_direction)
        normal_norm = np.linalg.norm(normal)
        if not math.isfinite(float(normal_norm)) or normal_norm < 1e-8:
            reasons.append("INVALID_ORIENTATION_VECTORS")
            continue
        orientations.append((orientation, normal / normal_norm))
        spacings.append(pixel_spacing)
        positions.append(position)
        try:
            dimensions.append((int(record["rows"]), int(record["columns"])))
        except (KeyError, TypeError, ValueError):
            reasons.append("INVALID_IMAGE_DIMENSIONS")

    if reasons or len(positions) != len(records):
        return _result(reasons)
    first_orientation, normal = orientations[0]
    if any(not np.allclose(item[0], first_orientation, atol=1e-4, rtol=0) for item in orientations[1:]):
        reasons.append("INCONSISTENT_ORIENTATION")
    if any(not np.allclose(item, spacings[0], atol=1e-4, rtol=0) for item in spacings[1:]):
        reasons.append("INCONSISTENT_PIXEL_SPACING")
    if len(set(dimensions)) != 1 or any(rows <= 0 or cols <= 0 for rows, cols in dimensions):
        reasons.append("INCONSISTENT_IMAGE_DIMENSIONS")

    projected = np.asarray([float(np.dot(position, normal)) for position in positions])
    order = np.argsort(projected, kind="stable")
    sorted_positions = projected[order]
    differences = np.diff(sorted_positions)
    if len(records) < 2:
        reasons.append("INSUFFICIENT_SLICES")
        return _result(reasons, order)
    if (differences <= position_tolerance_mm).any():
        reasons.append("DUPLICATE_SLICE_POSITION")
    positive = differences[differences > position_tolerance_mm]
    if len(positive):
        nominal = float(np.median(positive))
        expected = expected_slice_spacing_mm
        if expected is not None:
            try:
                expected = float(expected)
                if not math.isfinite(expected) or expected <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                reasons.append("INVALID_EXPECTED_SLICE_SPACING")
                expected = None
        reference = expected if expected is not None else nominal
        tolerance = max(position_tolerance_mm, reference * 0.05)
        for difference in positive:
            if difference > reference * 1.5 + tolerance:
                reasons.append("SLICE_GAP")
            if abs(float(difference) - reference) > tolerance:
                reasons.append("NONUNIFORM_SLICE_SPACING")
        return _result(reasons, order, (nominal,))
    return _result(reasons, order)


def validate_nifti_header(metadata, affine_tolerance_mm=1e-4):
    """Validate already parsed NIfTI geometry metadata; never reads voxel data."""
    preflight = []
    if metadata.get("partition") == "external_locked":
        preflight.append("EXTERNAL_LOCKED_NOT_ACCESSIBLE")
    if metadata.get("governance_status") != "approved":
        preflight.append("GOVERNANCE_NOT_APPROVED")
    if metadata.get("deidentification_status") != "verified":
        preflight.append("DEIDENTIFICATION_UNVERIFIED")
    if preflight:
        return _result(preflight)
    reasons = _common_metadata_reasons(metadata, "NIFTI")
    shape = metadata.get("shape")
    if not isinstance(shape, (list, tuple)):
        reasons.append("INVALID_DIMENSIONS")
    elif len(shape) != 3:
        reasons.append("UNEXPLAINED_4D" if len(shape) > 3 else "NOT_3D")
    else:
        try:
            if any(int(size) <= 0 for size in shape):
                raise ValueError
        except (TypeError, ValueError):
            reasons.append("INVALID_DIMENSIONS")
    if metadata.get("spatial_unit") != "mm":
        reasons.append("UNSUPPORTED_SPATIAL_UNIT")
    if metadata.get("coordinate_system") != "RAS+":
        reasons.append("UNVERIFIED_COORDINATE_CONVENTION")

    coded_affines = []
    for form_name in ("qform", "sform"):
        try:
            code = int(metadata.get(f"{form_name}_code", 0))
        except (TypeError, ValueError):
            code = 0
        if code <= 0:
            continue
        try:
            affine = np.asarray(metadata.get(form_name), dtype=np.float64)
        except (TypeError, ValueError):
            reasons.append("INVALID_AFFINE")
            continue
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            reasons.append("INVALID_AFFINE")
            continue
        if not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
            reasons.append("INVALID_AFFINE")
            continue
        determinant = float(np.linalg.det(affine[:3, :3]))
        if not math.isfinite(determinant) or abs(determinant) < 1e-8:
            reasons.append("SINGULAR_AFFINE")
            continue
        coded_affines.append((form_name, affine))
    if not coded_affines:
        reasons.append("NO_VALID_AFFINE")
    elif len(coded_affines) == 2 and not np.allclose(
        coded_affines[0][1], coded_affines[1][1], atol=affine_tolerance_mm, rtol=1e-6
    ):
        reasons.append("QFORM_SFORM_CONFLICT")

    if coded_affines:
        active = coded_affines[0][1][:3, :3]
        spacing = np.linalg.norm(active, axis=0)
        if not np.isfinite(spacing).all() or (spacing <= 0).any():
            reasons.append("INVALID_VOXEL_SPACING")
        declared = metadata.get("voxel_spacing_mm")
        if declared is not None:
            declared_vector = _number_vector(declared, 3)
            if declared_vector is None or (declared_vector <= 0).any():
                reasons.append("INVALID_VOXEL_SPACING")
            elif not np.allclose(declared_vector, spacing, atol=affine_tolerance_mm, rtol=1e-4):
                reasons.append("AFFINE_SPACING_MISMATCH")
        spacing_value = tuple(float(value) for value in spacing)
    else:
        spacing_value = ()
    result = _result(reasons, spacing=spacing_value)
    return result


def verify_file_sha256(
    data_root,
    relative_path,
    expected_sha256,
    *,
    governance_status=None,
    deidentification_status=None,
    partition=None,
):
    """Verify an approved development file; fail closed before opening otherwise."""
    if partition == "external_locked":
        return ("EXTERNAL_LOCKED_NOT_ACCESSIBLE",)
    if governance_status != "approved":
        return ("GOVERNANCE_NOT_APPROVED",)
    if deidentification_status != "verified":
        return ("DEIDENTIFICATION_UNVERIFIED",)
    try:
        root = Path(data_root).resolve(strict=True)
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            return ("UNSAFE_RELATIVE_PATH",)
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            return ("SOURCE_FILE_UNAVAILABLE",)
        if not _SHA256.fullmatch(str(expected_sha256 or "")):
            return ("INVALID_SOURCE_SHA256",)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return () if digest == expected_sha256 else ("SOURCE_SHA256_MISMATCH",)
    except (OSError, RuntimeError):
        return ("SOURCE_FILE_UNAVAILABLE",)