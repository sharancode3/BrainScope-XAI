"""Select balancing strategy from validation only and assess softmax scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, log_loss

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "continuation" / "raw_rot5_imbalance"
OLD = ROOT / "results" / "experiments"
SEEDS = (17, 42, 2026)
STRATEGIES = ("imb_class_weighted", "imb_unweighted", "imb_balanced_sampler")
PROB_COLUMNS = ("prob_mild", "prob_moderate", "prob_non", "prob_verymild")
CLASS_NAMES = ("Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented")


def run_path(strategy, seed):
    if strategy == "imb_class_weighted":
        return OLD / f"raw_rot5_seed{seed}"
    return OUT / f"raw_rot5_{strategy}_seed{seed}"


def expected_calibration_error(y_true, probabilities, bins=10):
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_true)
    error = 0.0
    for low, high in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        selected = (confidence >= low) & (confidence <= high if high == 1 else confidence < high)
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def main():
    rows = []
    for strategy in STRATEGIES:
        for seed in SEEDS:
            folder = run_path(strategy, seed)
            with (folder / "run_manifest.json").open(encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest["splits_manifest_sha256"].lower() != "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab":
                raise RuntimeError(f"Wrong split for {folder}")
            if strategy != "imb_class_weighted" and manifest["preprocessing"] != "original":
                raise RuntimeError(f"Wrong preprocessing for {folder}")
            data = pd.read_csv(folder / "val_predictions.csv")
            if len(data) != 960 or data.image_path.nunique() != 960:
                raise RuntimeError(f"Incomplete validation results: {folder}")
            actual = data.actual.to_numpy(dtype=int)
            predicted = data.predicted.to_numpy(dtype=int)
            probs = data[list(PROB_COLUMNS)].to_numpy(dtype=float)
            if not np.allclose(probs.sum(axis=1), 1, atol=1e-4):
                raise RuntimeError(f"Invalid probabilities: {folder}")
            # Archived CSV values have tiny floating-point sum drift (~1e-7).
            probs = probs / probs.sum(axis=1, keepdims=True)
            per_class_recall = recall_score(actual, predicted, labels=[0, 1, 2, 3], average=None, zero_division=0)
            per_class_precision = precision_score(actual, predicted, labels=[0, 1, 2, 3], average=None, zero_division=0)
            per_class_f1 = f1_score(actual, predicted, labels=[0, 1, 2, 3], average=None, zero_division=0)
            rows.append({
                "strategy": strategy,
                "seed": seed,
                "accuracy": accuracy_score(actual, predicted),
                "balanced_accuracy": balanced_accuracy_score(actual, predicted),
                "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
                **{f"recall_{CLASS_NAMES[i]}": per_class_recall[i] for i in range(4)},
                **{f"precision_{CLASS_NAMES[i]}": per_class_precision[i] for i in range(4)},
                **{f"f1_{CLASS_NAMES[i]}": per_class_f1[i] for i in range(4)},
                "ece_10_bins": expected_calibration_error(actual, probs),
                "brier_multiclass": float(np.mean(np.sum((probs - np.eye(4)[actual]) ** 2, axis=1))),
                "negative_log_likelihood": log_loss(actual, probs, labels=[0, 1, 2, 3]),
                "checkpoint": str((folder / "checkpoints" / "best_model.pth").relative_to(ROOT)),
            })
    results = pd.DataFrame(rows)
    weighted = results[results.strategy == "imb_class_weighted"].set_index("seed")
    eligible = []
    for strategy in STRATEGIES[1:]:
        alternative = results[results.strategy == strategy].set_index("seed")
        if not (alternative.macro_f1 > weighted.macro_f1).all():
            continue
        if (alternative.accuracy < weighted.accuracy).any() or (alternative.balanced_accuracy < weighted.balanced_accuracy).any():
            continue
        recalls_ok = all((alternative[f"recall_{c}"] >= weighted[f"recall_{c}"] - 0.02).all() for c in CLASS_NAMES)
        class_f1_ok = all((alternative[f"f1_{c}"] >= weighted[f"f1_{c}"] - 0.02).all() for c in CLASS_NAMES)
        if recalls_ok and class_f1_ok and (alternative.recall_Moderate_Demented >= weighted.recall_Moderate_Demented).all():
            eligible.append(strategy)

    selected_strategy = max(eligible, key=lambda strategy: results[results.strategy == strategy].macro_f1.mean()) if eligible else "imb_class_weighted"
    selected_rows = results[results.strategy == selected_strategy].sort_values(["macro_f1", "accuracy"], ascending=False)
    selected_seed = int(selected_rows.iloc[0].seed)
    selected_checkpoint = selected_rows.iloc[0].checkpoint
    if selected_strategy == "imb_class_weighted" and selected_seed == 17:
        selected_checkpoint = "checkpoints/resnet18_frozen_winner.pth"

    summary = {
        "selection_data": "validation only",
        "selected_strategy": selected_strategy,
        "selected_seed": selected_seed,
        "selected_checkpoint": selected_checkpoint,
        "calibration_status": "descriptive validation assessment only; no calibrated probability model fitted",
        "selection_rule": "An alternative must improve macro-F1 for every seed, avoid accuracy/balanced-accuracy decreases, and avoid >2-point class recall/F1 losses or any Moderate recall loss.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / name).exists() for name in ("validation_comparison.csv", "selection.json", "validation_selection_report.md")):
        raise FileExistsError("Selection artifacts already exist; preserve them and use a new analysis folder for a rerun")
    results.to_csv(OUT / "validation_comparison.csv", index=False)
    (OUT / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Raw + ±5° balancing comparison",
        "",
        "Fixed split: 4,480 train / 960 validation / 960 test, SHA-256 `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab`.",
        "Only validation images were used to choose a balancing method. The test set was previously consulted in older experiments and was not evaluated for this choice.",
        "",
        "| Strategy | Accuracy mean ± SD | Balanced accuracy mean ± SD | Macro-F1 mean ± SD | Moderate recall minimum |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for strategy in STRATEGIES:
        sub = results[results.strategy == strategy]
        def fmt(column):
            return f"{sub[column].mean() * 100:.2f}% ± {sub[column].std() * 100:.2f}%"
        lines.append(f"| {strategy} | {fmt('accuracy')} | {fmt('balanced_accuracy')} | {fmt('macro_f1')} | {sub.recall_Moderate_Demented.min() * 100:.1f}% |")
    lines += [
        "",
        f"Selected: **{selected_strategy}**, seed **{selected_seed}** checkpoint `{selected_checkpoint}`.",
        summary["selection_rule"],
        "Full per-seed accuracy, balanced accuracy, macro-F1, precision, recall, F1 for each class, and calibration metrics are in `validation_comparison.csv`.",
        "",
        "## Softmax calibration assessment",
        "",
        f"Selected strategy validation ECE (10 equal-width bins): {selected_rows.ece_10_bins.mean():.4f} mean across three seeds; multiclass Brier score: {selected_rows.brier_multiclass.mean():.4f}; negative log likelihood: {selected_rows.negative_log_likelihood.mean():.4f}.",
        "These are descriptive validation measurements. No calibration model or clinical threshold was fitted. A softmax score must not be presented as a reliable probability of correctness.",
        "",
        "## Limits",
        "",
        "The Moderate validation class has only 10 images. Subject overlap across splits is unknown because subject IDs are unavailable. An independent subject-identified dataset is needed for a stronger claim about new people.",
    ]
    (OUT / "validation_selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
