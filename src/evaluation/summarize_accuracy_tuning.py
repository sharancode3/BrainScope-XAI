"""Summarize paired validation-only accuracy-tuning runs and fixed guardrails."""

import csv
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/continuation/accuracy_tuning_20261127"
CONFIGS = ("raw_rot5_control", "raw_rot5_epochs12", "raw_rot5_wd1e-4")
SEEDS = (17, 42, 2026)
CLASS_NAMES = ("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")


def load_runs():
    runs = {}
    for config in CONFIGS:
        runs[config] = {}
        for seed in SEEDS:
            path = OUTPUT / "runs" / config / f"seed_{seed}" / "run_manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("status") != "completed" or manifest.get("seed") != seed:
                raise RuntimeError(f"Incomplete or mismatched run manifest: {path.name}")
            if manifest.get("test_partition_loaded") is not False:
                raise RuntimeError("A tuning run claims test partition access")
            if manifest.get("split_sha256") != "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab":
                raise RuntimeError("Run manifest split hash mismatch")
            runs[config][seed] = manifest
    return runs


def metric_value(manifest, key):
    return float(manifest[key])


def summarize(runs):
    paired = []
    candidate_summary = {}
    for config in CONFIGS:
        for seed in SEEDS:
            manifest = runs[config][seed]
            confusion = manifest["confusion_matrix"]
            support = manifest["per_class_support"]
            row = {
                "config": config,
                "seed": seed,
                "best_epoch": manifest["best_epoch"],
                "epochs_completed": manifest["epochs_completed"],
                "accuracy": metric_value(manifest, "best_validation_accuracy"),
                "balanced_accuracy": metric_value(manifest, "best_validation_balanced_accuracy"),
                "macro_f1": metric_value(manifest, "best_validation_macro_f1"),
                "moderate_correct": int(confusion[1][1]),
                "moderate_support": int(support[1]),
                "per_class_recall": manifest["per_class_recall"],
                "per_class_f1": manifest["per_class_f1"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
            }
            if config != "raw_rot5_control":
                control = runs["raw_rot5_control"][seed]
                row["accuracy_delta_pp"] = 100 * (
                    row["accuracy"] - metric_value(control, "best_validation_accuracy")
                )
                row["balanced_accuracy_delta_pp"] = 100 * (
                    row["balanced_accuracy"] - metric_value(control, "best_validation_balanced_accuracy")
                )
                row["macro_f1_delta_pp"] = 100 * (
                    row["macro_f1"] - metric_value(control, "best_validation_macro_f1")
                )
                row["class_guardrail_violations"] = []
                for class_index, name in enumerate(CLASS_NAMES):
                    recall_delta = 100 * (
                        row["per_class_recall"][class_index] - control["per_class_recall"][class_index]
                    )
                    f1_delta = 100 * (
                        row["per_class_f1"][class_index] - control["per_class_f1"][class_index]
                    )
                    if recall_delta < -2 or f1_delta < -2:
                        row["class_guardrail_violations"].append({
                            "class": name,
                            "recall_delta_pp": recall_delta,
                            "f1_delta_pp": f1_delta,
                        })
            paired.append(row)

    control_runs = [runs["raw_rot5_control"][seed] for seed in SEEDS]
    control_summary = {}
    for metric, key in (
        ("accuracy", "best_validation_accuracy"),
        ("balanced_accuracy", "best_validation_balanced_accuracy"),
        ("macro_f1", "best_validation_macro_f1"),
    ):
        values = [metric_value(run, key) for run in control_runs]
        control_summary[metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}

    for config in CONFIGS[1:]:
        candidates = [row for row in paired if row["config"] == config]
        fields = ("accuracy_delta_pp", "balanced_accuracy_delta_pp", "macro_f1_delta_pp")
        deltas = {
            field: {
                "by_seed": {str(row["seed"]): row[field] for row in candidates},
                "mean_pp": statistics.mean(row[field] for row in candidates),
                "sample_sd_pp": statistics.stdev(row[field] for row in candidates),
            }
            for field in fields
        }
        improves_macro_each_seed = all(row["macro_f1_delta_pp"] > 0 for row in candidates)
        no_accuracy_decrease = all(row["accuracy_delta_pp"] >= 0 for row in candidates)
        no_balanced_accuracy_decrease = all(row["balanced_accuracy_delta_pp"] >= 0 for row in candidates)
        no_class_guardrail_violation = all(not row["class_guardrail_violations"] for row in candidates)
        moderate_not_worse = all(
            row["moderate_correct"] >= runs["raw_rot5_control"][row["seed"]]["confusion_matrix"][1][1]
            for row in candidates
        )
        candidate_summary[config] = {
            "accuracy": {"mean": statistics.mean(metric_value(runs[config][s], "best_validation_accuracy") for s in SEEDS),
                         "sample_sd": statistics.stdev(metric_value(runs[config][s], "best_validation_accuracy") for s in SEEDS)},
            "balanced_accuracy": {"mean": statistics.mean(metric_value(runs[config][s], "best_validation_balanced_accuracy") for s in SEEDS),
                                  "sample_sd": statistics.stdev(metric_value(runs[config][s], "best_validation_balanced_accuracy") for s in SEEDS)},
            "macro_f1": {"mean": statistics.mean(metric_value(runs[config][s], "best_validation_macro_f1") for s in SEEDS),
                         "sample_sd": statistics.stdev(metric_value(runs[config][s], "best_validation_macro_f1") for s in SEEDS)},
            "paired_deltas": deltas,
            "guardrails": {
                "macro_f1_improves_every_seed": improves_macro_each_seed,
                "accuracy_no_seed_decrease": no_accuracy_decrease,
                "balanced_accuracy_no_seed_decrease": no_balanced_accuracy_decrease,
                "no_class_recall_or_f1_loss_over_2pp": no_class_guardrail_violation,
                "moderate_recall_not_worse": moderate_not_worse,
                "eligible_under_predeclared_rule": all((improves_macro_each_seed, no_accuracy_decrease,
                                                          no_balanced_accuracy_decrease,
                                                          no_class_guardrail_violation, moderate_not_worse)),
            },
            "class_guardrail_violations": [
                {"seed": row["seed"], **violation}
                for row in candidates for violation in row["class_guardrail_violations"]
            ],
        }
    return paired, control_summary, candidate_summary


def main():
    runs = load_runs()
    paired, control_summary, candidates = summarize(runs)
    summary = {
        "analysis_unit": "Phase 1 validation image; not patient",
        "validation_used_for_selection": True,
        "test_partition_loaded": False,
        "seed_set": list(SEEDS),
        "configurations": list(CONFIGS),
        "control": control_summary,
        "candidates": candidates,
        "recommendation": "retain existing frozen Phase 1 selected checkpoint; no candidate passes every predeclared guardrail",
        "existing_selection_rule": json.loads(
            (ROOT / "results/continuation/raw_rot5_imbalance/selection.json").read_text(encoding="utf-8")
        )["selection_rule"],
    }
    json_path = OUTPUT / "comparison_summary.json"
    csv_path = OUTPUT / "paired_comparison.csv"
    markdown_path = OUTPUT / "comparison_report.md"
    outputs = (json_path, csv_path, markdown_path)
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite an existing comparison summary")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    flat = []
    for row in paired:
        flat.append({key: value for key, value in row.items() if key not in {"per_class_recall", "per_class_f1", "class_guardrail_violations"}})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in flat for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)

    control = summary["control"]
    lines = [
        "# Controlled validation comparison",
        "",
        "Exploratory image-level model development on the fixed Phase 1 validation partition. Validation has been used repeatedly for selection; these results can overfit that partition. No test partition was loaded.",
        "",
        "## Across-seed metrics (mean ± sample SD; percentages)",
        "",
        "| Configuration | Accuracy | Balanced accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    lines.append(
        f"| Matched rerun control | {control['accuracy']['mean']*100:.2f} ± {control['accuracy']['sample_sd']*100:.2f}% | "
        f"{control['balanced_accuracy']['mean']*100:.2f} ± {control['balanced_accuracy']['sample_sd']*100:.2f}% | "
        f"{control['macro_f1']['mean']*100:.2f} ± {control['macro_f1']['sample_sd']*100:.2f}% |"
    )
    for config, label in (("raw_rot5_epochs12", "12-epoch ceiling"), ("raw_rot5_wd1e-4", "Adam weight decay 1e-4")):
        item = candidates[config]
        lines.append(
            f"| {label} | {item['accuracy']['mean']*100:.2f} ± {item['accuracy']['sample_sd']*100:.2f}% | "
            f"{item['balanced_accuracy']['mean']*100:.2f} ± {item['balanced_accuracy']['sample_sd']*100:.2f}% | "
            f"{item['macro_f1']['mean']*100:.2f} ± {item['macro_f1']['sample_sd']*100:.2f}% |"
        )
    lines.extend(["", "## Paired candidate deltas vs same-device control (percentage points)", "",
                  "| Candidate | Seed 17 | Seed 42 | Seed 2026 | Mean delta | Guardrail result |",
                  "|---|---:|---:|---:|---:|---|"])
    for config, label in (("raw_rot5_epochs12", "12-epoch ceiling"), ("raw_rot5_wd1e-4", "Weight decay 1e-4")):
        item = candidates[config]
        d = item["paired_deltas"]["accuracy_delta_pp"]
        g = item["guardrails"]
        failed = [name for name, passed in g.items() if not passed]
        guard = "passes all" if not failed else "fails: " + ", ".join(failed)
        lines.append(f"| {label} accuracy | {d['by_seed']['17']:+.2f} | {d['by_seed']['42']:+.2f} | {d['by_seed']['2026']:+.2f} | {d['mean_pp']:+.2f} | {guard} |")
    lines.extend(["", "## Per-seed metrics and Moderate support", "",
                  "| Configuration | Seed | Best epoch | Accuracy | Macro-F1 | Balanced accuracy | Moderate correct / 10 | Checkpoint SHA-256 |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    for row in paired:
        lines.append(f"| {row['config']} | {row['seed']} | {row['best_epoch']} | {row['accuracy']*100:.2f}% | {row['macro_f1']*100:.2f}% | {row['balanced_accuracy']*100:.2f}% | {row['moderate_correct']}/{row['moderate_support']} | `{row['checkpoint_sha256']}` |")
    lines.extend(["", "## Guardrail interpretation", "",
                  f"12-epoch arm Very Mild recall/F1 violations: `{json.dumps(candidates['raw_rot5_epochs12']['class_guardrail_violations'])}`.",
                  f"Weight-decay arm Very Mild recall/F1 violations: `{json.dumps(candidates['raw_rot5_wd1e-4']['class_guardrail_violations'])}`.",
                  "Both candidates improved mean validation accuracy versus the same-device control, but neither satisfies every predeclared cross-seed/class guardrail. Moderate support is only ten validation images per seed; 10/10 is not stable clinical evidence.",
                  "",
                  "## Recommendation", "",
                  "Retain the existing frozen Phase 1 selected checkpoint. Do not nominate either tuning checkpoint as a replacement under the predeclared rule. The weight-decay arm has the strongest repeatable accuracy gain, but its seed-2026 Very Mild recall drops by more than two percentage points; the 12-epoch arm ties control macro-F1 at seed 2026 and exceeds the Very Mild recall-loss guardrail at seed 42.",
                  "",
                  "The matched rerun control mean may differ from the historical RTX 3050 runs because this batch ran on the Quadro T2000. All candidate comparisons above use the fresh same-device control. These are image-level validation results, not patient-level, clinical, external or test-set results. The fixed validation set was used for selection and further tuning may overfit it.",
                  ""])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()