"""Check frozen checkpoint identity using validation rows only."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.inference.input_pipeline import CLASS_FOLDERS, raw_image_to_tensor
from src.models.resnet import create_model

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "checkpoints" / "resnet18_frozen_winner.pth"
REFERENCE = ROOT / "results" / "experiments" / "raw_rot5_seed17" / "val_predictions.csv"
SPLIT = ROOT / "Dataset" / "splits" / "splits.csv"


def main():
    manifest = pd.read_csv(SPLIT)
    expected_labels = {name: idx for idx, name in enumerate(CLASS_FOLDERS)}
    if any(manifest.apply(lambda row: expected_labels.get(row.class_name) != row.label, axis=1)):
        raise RuntimeError("Class label order disagrees with checkpoint configuration")

    ref = pd.read_csv(REFERENCE)
    if len(ref) != 960 or not all(ref.image_path.isin(manifest[manifest.split == "validation"].image_path)):
        raise RuntimeError("Reference rows are not all in the fixed validation split")

    model = create_model(num_classes=4, pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(ref), 16):
            batch = []
            for path in ref.image_path.iloc[start:start + 16]:
                gray = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
                tensor, _ = raw_image_to_tensor(gray)
                batch.append(tensor)
            predictions.append(torch.softmax(model(torch.stack(batch)), dim=1).numpy())
    probabilities = np.concatenate(predictions)
    archived = ref[["prob_mild", "prob_moderate", "prob_non", "prob_verymild"]].to_numpy()
    differences = np.abs(probabilities - archived)
    max_abs_difference = float(np.max(differences))
    mean_abs_difference = float(np.mean(differences))
    mismatched_predictions = int(np.sum(probabilities.argmax(axis=1) != ref.predicted.to_numpy()))
    result = {
        "reference": str(REFERENCE.relative_to(ROOT)),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "validation_rows_compared": len(ref),
        "max_abs_probability_difference": max_abs_difference,
        "mean_abs_probability_difference": mean_abs_difference,
        "mismatched_predictions": mismatched_predictions,
        "matched": mismatched_predictions == 0 and mean_abs_difference < 0.0001 and max_abs_difference < 0.01,
    }
    print(json.dumps(result, indent=2))
    if not result["matched"]:
        raise RuntimeError("Frozen checkpoint does not match archived seed-17 validation predictions")


if __name__ == "__main__":
    main()
