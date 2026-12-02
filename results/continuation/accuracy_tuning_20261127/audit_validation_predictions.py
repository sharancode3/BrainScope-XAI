"""Recompute validation-only metrics and cross-check saved manifests/history."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parent
SPLIT = ROOT / "Dataset/splits/splits.csv"
EXPECTED_SPLIT = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"
CLASS_NAMES = ("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")
PROBABILITY_COLUMNS = ("prob_mild", "prob_moderate", "prob_non", "prob_verymild")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sources():
    values = []
    for seed in (17, 42, 2026):
        values.append(("historical_control", seed, ROOT / f"results/experiments/raw_rot5_seed{seed}"))
    for config in ("raw_rot5_control", "raw_rot5_epochs12", "raw_rot5_wd1e-4"):
        for seed in (17, 42, 2026):
            values.append((config, seed, OUTPUT / f"runs/{config}/seed_{seed}"))
    return values


def main():
    if sha256(SPLIT) != EXPECTED_SPLIT:
        raise RuntimeError("Fixed split checksum differs")
    with SPLIT.open("r", encoding="utf-8-sig", newline="") as handle:
        validation = {
            row["image_path"]: int(row["label"])
            for row in csv.DictReader(handle)
            if row["split"] == "validation"
        }
    if len(validation) != 960:
        raise RuntimeError("Validation manifest count differs")
    results = []
    for config, seed, run_dir in sources():
        manifest_path = run_dir / "run_manifest.json"
        predictions_path = run_dir / "val_predictions.csv"
        history_path = run_dir / "history.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with predictions_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 960 or len({row["image_path"] for row in rows}) != 960:
            raise RuntimeError(f"Unexpected validation rows/duplicate paths in {config} seed {seed}")
        if {row["image_path"] for row in rows} != set(validation):
            raise RuntimeError(f"Prediction paths differ from the fixed validation manifest in {config} seed {seed}")
        labels = np.asarray([int(row["actual"]) for row in rows], dtype=np.int64)
        predictions = np.asarray([int(row["predicted"]) for row in rows], dtype=np.int64)
        expected_labels = np.asarray([validation[row["image_path"]] for row in rows], dtype=np.int64)
        probabilities = np.asarray(
            [[float(row[column]) for column in PROBABILITY_COLUMNS] for row in rows], dtype=np.float64
        )
        if not np.array_equal(labels, expected_labels):
            raise RuntimeError(f"Saved labels disagree with manifest in {config} seed {seed}")
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5, rtol=0):
            raise RuntimeError(f"Invalid saved probability vector in {config} seed {seed}")
        if not np.array_equal(predictions, probabilities.argmax(axis=1)):
            raise RuntimeError(f"Saved predicted indices disagree with probability argmax in {config} seed {seed}")
        confusion = confusion_matrix(labels, predictions, labels=[0, 1, 2, 3])
        precision, recall, class_f1, support = precision_recall_fscore_support(
            labels, predictions, labels=[0, 1, 2, 3], zero_division=0
        )
        accuracy = float(accuracy_score(labels, predictions))
        balanced = float(balanced_accuracy_score(labels, predictions))
        macro = float(f1_score(labels, predictions, average="macro", zero_division=0))
        if config == "historical_control":
            keys = ("best_val_accuracy", "best_val_balanced_accuracy", "best_val_macro_f1")
            matrix_key = "best_confusion_matrix"
        else:
            keys = ("best_validation_accuracy", "best_validation_balanced_accuracy", "best_validation_macro_f1")
            matrix_key = "confusion_matrix"
        for key, actual in zip(keys, (accuracy, balanced, macro)):
            if not np.isclose(float(manifest[key]), actual, atol=1e-12, rtol=0):
                raise RuntimeError(f"Manifest {key} mismatch in {config} seed {seed}")
        if not np.array_equal(np.asarray(manifest[matrix_key]), confusion):
            raise RuntimeError(f"Manifest confusion matrix mismatch in {config} seed {seed}")
        with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
        history_metric = "val_macro_f1" if "val_macro_f1" in history[0] else "validation_macro_f1"
        highest = max(float(row[history_metric]) for row in history)
        earliest = next(int(row["epoch"]) for row in history if float(row[history_metric]) == highest)
        best_epoch_key = "best_epoch"
        if int(manifest[best_epoch_key]) != earliest:
            raise RuntimeError(f"Selected epoch is not earliest best validation macro-F1 in {config} seed {seed}")
        results.append({
            "config": config, "seed": seed, "run_id": manifest.get("run_id"),
            "rows": len(rows), "unique_paths": 960, "validation_paths_match": True,
            "labels_match_manifest": True, "probabilities_valid": True, "argmax_matches": True,
            "metrics_match_manifest": True, "confusion_matrix_matches_manifest": True,
            "best_epoch_matches_history": True, "best_epoch": earliest,
            "accuracy": accuracy, "balanced_accuracy": balanced, "macro_f1": macro,
            "class_support": support.tolist(), "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(), "per_class_f1": class_f1.tolist(),
            "confusion_matrix": confusion.tolist(),
            "moderate_correct": int(confusion[1, 1]), "moderate_support": int(support[1]),
            "prediction_file_sha256": sha256(predictions_path),
            "run_manifest_sha256": sha256(manifest_path),
            "test_rows_read": False,
        })
    output = OUTPUT / "prediction_metric_audit.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing prediction audit")
    output.write_text(json.dumps({
        "analysis_unit": "validation image",
        "split_sha256": EXPECTED_SPLIT,
        "historical_mean_accuracy": float(np.mean([r["accuracy"] for r in results if r["config"] == "historical_control"])),
        "fresh_control_mean_accuracy": float(np.mean([r["accuracy"] for r in results if r["config"] == "raw_rot5_control"])),
        "all_rows_validation_only": True,
        "runs": results,
    }, indent=2), encoding="utf-8")
    print(f"Audited {len(results)} validation prediction files; all metrics/manifests/confusion matrices/epochs match. No test predictions read.")


if __name__ == "__main__":
    main()