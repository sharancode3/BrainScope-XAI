"""Verify archived validation ablations share the intended fixed recipe."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "results" / "experiments"
OUTPUT = ROOT / "results" / "continuation" / "prior_ablation_verification.json"
SPLIT_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"
SEEDS = (17, 42, 2026)
PREP = ("raw_no_aug", "prep_he", "prep_clahe_1_5", "prep_clahe_2_0", "prep_clahe_2_5")
AUG = ("raw_no_aug", "raw_rot5", "raw_rot10", "raw_affine", "clahe15_no_aug", "clahe15_rot5", "clahe15_rot10", "clahe15_affine")
ALIASES = {
    "raw_rot10": "raw_rot10_legacy",
    "clahe15_no_aug": "prep_clahe_1_5",
}


def main():
    results = {}
    for condition in set(PREP + AUG):
        rows = []
        for seed in SEEDS:
            folder = EXPERIMENTS / f"{ALIASES.get(condition, condition)}_seed{seed}"
            data = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
            expected_aug = "rot5" if condition.endswith("rot5") else "RandomRotation(10)" if condition == "raw_rot10" else "rot10" if condition.endswith("rot10") else "affine" if condition.endswith("affine") else "none"
            if data["splits_manifest_sha256"].lower() != SPLIT_SHA256:
                raise RuntimeError(f"Different split: {folder}")
            if data["model"] != "ResNet18" or data["optimizer"] != "Adam" or data["learning_rate"] != 1e-4 or data["batch_size"] != 16:
                raise RuntimeError(f"Different model/training recipe: {folder}")
            if data["augmentation"] != expected_aug:
                raise RuntimeError(f"Unexpected augmentation in {folder}: {data['augmentation']}")
            if len(data["class_weights"]) != 4:
                raise RuntimeError(f"Missing train-derived class weights: {folder}")
            rows.append(data)
        results[condition] = {
            "seeds": list(SEEDS),
            "mean_val_accuracy": mean(row["best_val_accuracy"] for row in rows),
            "mean_val_macro_f1": mean(row["best_val_macro_f1"] for row in rows),
            "mean_val_balanced_accuracy": mean(row["best_val_balanced_accuracy"] for row in rows),
            "augmentation": rows[0]["augmentation"],
            "preprocessing": rows[0]["preprocessing"],
        }
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"split_sha256": SPLIT_SHA256, "preprocessing_arms": PREP,
                                  "augmentation_arms": AUG, "conditions": results}, indent=2), encoding="utf-8")
    print(f"Verified {len(results)} conditions across three seeds: {OUTPUT}")
    print(f"Raw + ±5° mean validation macro-F1: {results['raw_rot5']['mean_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
