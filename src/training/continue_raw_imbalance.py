"""Compare balancing methods on the current raw + rotation candidate.

The class-weighted arm already exists as raw_rot5_seed{seed}; this runner adds
unweighted loss and a balanced sampler in fresh, non-overwriting folders.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import pandas as pd
import torch

from src.training.stage5_imbalance import (
    REPO_ROOT,
    SPLITS_CSV,
    compute_file_sha256,
    run_imbalance_experiment,
)

SEEDS = (17, 42, 2026)
STRATEGIES = ("imb_unweighted", "imb_balanced_sampler")
EXPECTED_SPLIT_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"


def cache_rows(df):
    rows = []
    for row in df.itertuples(index=False):
        gray = cv2.imread(str(REPO_ROOT / row.image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(row.image_path)
        rows.append((gray, int(row.label), row.image_path))
    return rows


def main():
    actual_hash = compute_file_sha256(SPLITS_CSV)
    if actual_hash != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(f"Fixed split checksum changed: {actual_hash}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required for the planned multi-seed runs")

    df = pd.read_csv(SPLITS_CSV)
    counts = df["split"].value_counts().to_dict()
    if counts != {"train": 4480, "validation": 960, "test": 960}:
        raise RuntimeError(f"Fixed split counts changed: {counts}")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    train_cache = cache_rows(train_df)
    val_cache = cache_rows(val_df)

    output_root = REPO_ROOT / "results" / "continuation" / "raw_rot5_imbalance"
    output_root.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "split_sha256": actual_hash,
        "preprocessing": "original",
        "train_augmentation": "RandomRotation(5)",
        "validation_augmentation": "none",
        "seeds": SEEDS,
        "strategies": STRATEGIES,
        "class_weighted_reference": "results/experiments/raw_rot5_seed{seed}",
    }
    meta_path = output_root / "comparison_plan.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    device = torch.device("cuda")
    for strategy in STRATEGIES:
        for seed in SEEDS:
            run_imbalance_experiment(
                strategy, seed, train_cache, val_cache, train_df, val_df,
                device=device, preprocessing="original", output_root=output_root,
                run_prefix="raw_rot5_",
            )

    if compute_file_sha256(SPLITS_CSV) != actual_hash:
        raise RuntimeError("Fixed split checksum changed during training")


if __name__ == "__main__":
    main()
