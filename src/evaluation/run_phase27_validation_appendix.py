"""Summarize archived Phase 1 validation probabilities; never reads test scores/images."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.evaluation.reliability import evaluate_reliability


ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "results/experiments/raw_rot5_seed17/val_predictions.csv"
RUN_MANIFEST = ROOT / "results/experiments/raw_rot5_seed17/run_manifest.json"
SELECTION = ROOT / "results/continuation/raw_rot5_imbalance/selection.json"
SPLIT = ROOT / "Dataset/splits/splits.csv"
OUTPUT = ROOT / "results/continuation/phase2_7_uncertainty_20261127"
CLASS_NAMES = ("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")
PROBABILITY_COLUMNS = ("prob_mild", "prob_moderate", "prob_non", "prob_verymild")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_validation_paths_only():
    paths = set()
    with SPLIT.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "validation":
                paths.add(str((ROOT / row["image_path"]).resolve()).casefold())
    return paths


def main():
    run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if run_manifest.get("run_id") != "raw_rot5_seed17" or selection.get("selected_seed") != 17:
        raise RuntimeError("Archived source is not the selected Phase 1 seed-17 run")
    if run_manifest.get("splits_manifest_sha256") != sha256(SPLIT):
        raise RuntimeError("Archived run manifest does not match the fixed split bytes")
    validation_paths = read_validation_paths_only()
    labels = []
    probabilities = []
    seen_paths = set()
    with PREDICTIONS.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "actual", "predicted", *PROBABILITY_COLUMNS}
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError("Archived validation prediction schema is incomplete")
        for row in reader:
            key = str((ROOT / row["image_path"]).resolve()).casefold()
            if key not in validation_paths:
                raise RuntimeError("A prediction row is not from the fixed validation partition")
            if key in seen_paths:
                raise RuntimeError("Duplicate validation prediction path")
            seen_paths.add(key)
            labels.append(int(row["actual"]))
            probabilities.append([float(row[column]) for column in PROBABILITY_COLUMNS])
    if len(labels) != 960 or seen_paths != validation_paths:
        raise RuntimeError("Expected exactly one saved prediction for each validation image")

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    predictions = probabilities.argmax(axis=1)
    report = evaluate_reliability(probabilities, labels, CLASS_NAMES, n_bins=10)
    confusion = np.asarray(report["confusion_matrix"])
    per_class = report["per_class"]
    results = {
        "analysis_type": "descriptive archived image-level validation appendix",
        "partition": "Phase 1 validation; also used in model selection",
        "run_id": run_manifest["run_id"],
        "checkpoint": "checkpoints/resnet18_frozen_winner.pth",
        "checkpoint_sha256": "6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f",
        "prediction_source": PREDICTIONS.relative_to(ROOT).as_posix(),
        "prediction_source_sha256": sha256(PREDICTIONS),
        "run_manifest_sha256": sha256(RUN_MANIFEST),
        "split_sha256": sha256(SPLIT),
        "unit": "image; no patient/exam identifiers exist",
        "n_images": int(len(labels)),
        "class_order": list(CLASS_NAMES),
        "predicted_column_matches_argmax": bool(np.array_equal(predictions, np.asarray([int(row["predicted"]) for row in csv.DictReader(PREDICTIONS.open(encoding="utf-8-sig"))]))),
        "metrics": report,
        "calibrator_fitted": False,
        "threshold_selected": False,
        "patient_level_reliability_evaluated": False,
        "external_cohort_accessed": False,
        "interpretation_limit": "Exploratory image-level summary from validation probabilities on a partition used in model selection; not independent patient-level calibration evidence.",
    }
    if not results["predicted_column_matches_argmax"]:
        raise RuntimeError("Saved predicted class differs from archived softmax argmax")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT / "phase1_validation_reliability.json"
    markdown_path = OUTPUT / "phase1_descriptive_appendix.md"
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase 2.7 appendix")
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    metric = report
    lines = [
        "# Phase 1 validation reliability appendix (descriptive)",
        "",
        "This is a bounded re-analysis of **archived seed-17 validation probabilities**, not new inference. The same validation partition was used in model selection. It has no patient IDs, and this analysis does not measure calibration on independent patients. No Phase 1 test predictions/images were read.",
        "",
        f"- Unit: image; N = {metric['n_observations']}.",
        f"- Accuracy: {metric['accuracy']:.4f}; macro-F1: {metric['macro_f1']:.4f}; balanced accuracy: {metric['balanced_accuracy']:.4f}.",
        f"- Multiclass NLL: {metric['nll']:.6f}; multiclass Brier: {metric['brier_multiclass']:.6f}.",
        f"- Top-label ECE: {metric['top_label_ece']:.6f} using 10 fixed equal-width bins `[0.0,0.1), ..., [0.9,1.0]`.",
        f"- Exact-zero true-class scores clipped for numerical log loss: {metric['zero_true_probability_count']}.",
        "- No patient-clustered interval: patient IDs are absent. No calibrator was fitted; no threshold or deferral curve was selected.",
        "",
        "## Per-class image support and scores",
        "",
        "| Dataset label | Support | Precision | Recall | F1 | One-vs-rest ECE (10 bins) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in metric["per_class"]:
        ece = metric["classwise"][item["class_index"]]["ece"]
        lines.append(
            f"| {item['class_name']} | {item['support']} | {item['precision']:.4f} | {item['recall']:.4f} | {item['f1']:.4f} | {ece:.6f} |"
        )
    lines.extend([
        "",
        "## Top-label reliability bins",
        "",
        "| Confidence interval | Images | Mean score | Observed accuracy |",
        "|---|---:|---:|---:|",
    ])
    for item in metric["top_label_reliability_bins"]:
        if item["count"] == 0:
            lines.append(f"| [{item['lower']:.1f}, {item['upper']:.1f}{']' if item['upper'] == 1 else ')'} | 0 | not estimable | not estimable |")
        else:
            close = "]" if item["upper"] == 1 else ")"
            lines.append(f"| [{item['lower']:.1f}, {item['upper']:.1f}{close} | {item['count']} | {item['mean_score']:.4f} | {item['observed_rate']:.4f} |")
    lines.extend([
        "",
        "ECE is a bin-dependent summary, not proof of reliable probabilities; consult the bins and proper scores as well. These image-level descriptive values inherit model-selection reuse and unknown patient clustering. They do not support referral safety, clinical reliability or generalization to new people.",
        "",
        f"Archived probability file SHA-256: `{results['prediction_source_sha256']}`. Split-file SHA-256: `{results['split_sha256']}`.",
    ])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "descriptive validation appendix written",
        "n_images": results["n_images"],
        "class_support": metric["class_support"],
        "accuracy": metric["accuracy"],
        "macro_f1": metric["macro_f1"],
        "balanced_accuracy": metric["balanced_accuracy"],
        "nll": metric["nll"],
        "brier": metric["brier_multiclass"],
        "top_label_ece_10": metric["top_label_ece"],
        "output": [json_path.as_posix(), markdown_path.as_posix()],
        "calibrator_fitted": False,
        "test_data_read": False,
    }, indent=2))


if __name__ == "__main__":
    main()