"""Train one raw, no-augmentation reference for paired validation Grad-CAM."""

import cv2
import json
import pandas as pd
import torch

from src.training.stage4_augmentation import REPO_ROOT, SPLITS_CSV, compute_file_sha256, run_augmentation_experiment

SPLIT_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"


def main():
    if compute_file_sha256(SPLITS_CSV) != SPLIT_SHA256:
        raise RuntimeError("Fixed split checksum changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch required")
    data = pd.read_csv(SPLITS_CSV)
    train_df = data[data.split == "train"].copy()
    val_df = data[data.split == "validation"].copy()

    def cached(df):
        records = []
        for row in df.itertuples(index=False):
            gray = cv2.imread(str(REPO_ROOT / row.image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(row.image_path)
            records.append((gray, int(row.label), row.image_path))
        return records

    output_root = REPO_ROOT / "results" / "continuation" / "gradcam_reference"
    output_root.mkdir(parents=True, exist_ok=True)
    selection_path = REPO_ROOT / "results" / "continuation" / "raw_rot5_imbalance" / "selection.json"
    selected_seed = json.loads(selection_path.read_text(encoding="utf-8"))["selected_seed"] if selection_path.exists() else 17
    run_augmentation_experiment(
        "raw_no_aug", "original", "none", selected_seed,
        cached(train_df), cached(val_df), train_df, val_df,
        device=torch.device("cuda"), output_root=output_root,
        run_prefix="gradcam_",
    )
    if compute_file_sha256(SPLITS_CSV) != SPLIT_SHA256:
        raise RuntimeError("Fixed split checksum changed during training")


if __name__ == "__main__":
    main()
