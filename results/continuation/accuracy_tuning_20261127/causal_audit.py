"""Validation-only checkpoint replay and first-step training-path audit."""

import csv
import gc
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.input_pipeline import raw_image_to_tensor
from src.models.resnet import create_model
from src.training.run_accuracy_tuning import CachedRawDataset
from src.training.stage4_augmentation import AugmentedCachedDataset, seed_everything as historical_seed_everything, seed_worker


OUT = ROOT / "results/continuation/accuracy_tuning_20261127"
SPLIT = ROOT / "Dataset/splits/splits.csv"
SEEDS = (17, 42, 2026)
CLASS_NAMES = ("Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented")
CLASS_WEIGHTS = [1.7862838915470494, 24.88888888888889, 0.5, 0.7142857142857143]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def replay_archived_checkpoints(device):
    split = pd.read_csv(SPLIT)
    validation_paths = set(split.loc[split.split == "validation", "image_path"])
    results = []
    for seed in SEEDS:
        run = ROOT / f"results/experiments/raw_rot5_seed{seed}"
        predictions_path = run / "val_predictions.csv"
        checkpoint = run / "checkpoints/best_model.pth"
        checkpoint_role = "archived_seed_checkpoint"
        if not checkpoint.is_file() and seed == 17:
            checkpoint = ROOT / "checkpoints/resnet18_frozen_winner.pth"
            checkpoint_role = "currently_available_frozen_seed17_checkpoint; original per-run checkpoint file absent"
        archived = pd.read_csv(predictions_path)
        if len(archived) != 960 or set(archived.image_path) != validation_paths:
            raise RuntimeError(f"Archived seed-{seed} predictions are not exactly the validation partition")
        if not checkpoint.is_file():
            results.append({
                "seed": seed,
                "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
                "checkpoint_available": False,
                "replay_status": "not possible: historical per-run checkpoint file is absent",
                "archived_prediction_sha256": sha256(predictions_path),
            })
            continue
        model = create_model(num_classes=4, pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.to(device).eval()
        current_probabilities = []
        with torch.no_grad():
            for start in range(0, len(archived), 16):
                tensors = []
                for relative_path in archived.image_path.iloc[start:start + 16]:
                    gray = cv2.imread(str(ROOT / relative_path), cv2.IMREAD_GRAYSCALE)
                    tensor, _ = raw_image_to_tensor(gray)
                    tensors.append(tensor)
                logits = model(torch.stack(tensors).to(device))
                current_probabilities.extend(logits.softmax(dim=1).cpu().numpy().tolist())
        del model
        if device.type == "cuda":
            torch.cuda.synchronize()
        gc.collect()
        current = np.asarray(current_probabilities, dtype=np.float64)
        columns = ["prob_mild", "prob_moderate", "prob_non", "prob_verymild"]
        old = archived[columns].to_numpy(dtype=np.float64)
        predictions = current.argmax(axis=1)
        labels = archived.actual.to_numpy(dtype=np.int64)
        stored_predictions = archived.predicted.to_numpy(dtype=np.int64)
        mismatches = int(np.count_nonzero(predictions != stored_predictions))
        result = {
            "seed": seed,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_role": checkpoint_role,
            "checkpoint_available": True,
            "replay_status": "completed",
            "checkpoint_sha256": sha256(checkpoint),
            "archived_prediction_sha256": sha256(predictions_path),
            "rows": len(archived),
            "max_abs_probability_delta": float(np.max(np.abs(current - old))),
            "mean_abs_probability_delta": float(np.mean(np.abs(current - old))),
            "prediction_mismatch_count": mismatches,
            "current_pipeline_accuracy": float(accuracy_score(labels, predictions)),
            "current_pipeline_macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "current_pipeline_confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2, 3]).tolist(),
            "matches_archived_predictions": mismatches == 0 and np.allclose(current, old, rtol=0, atol=1e-4),
        }
        results.append(result)
    return results


class ProbeDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        gray, label, relative_path = self.records[index]
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return self.transform(Image.fromarray(rgb)), torch.tensor(label, dtype=torch.long), relative_path


def seed_training(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def first_training_step(seed, device, legacy_path, train_records, train_frame):
    """Run the actual Stage 4 or fresh-runner path through one update."""
    if legacy_path:
        historical_seed_everything(seed)
    else:
        seed_training(seed)
    generator = torch.Generator().manual_seed(seed)
    if legacy_path:
        counts = train_frame.label.value_counts().reindex(range(4), fill_value=0)
        class_weights = (len(train_frame) / (4.0 * counts.values)).tolist()
    else:
        class_weights = list(CLASS_WEIGHTS)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomRotation(5), transforms.ToTensor(), normalize
    ])
    if legacy_path:
        train_dataset = AugmentedCachedDataset(train_records, prep_type="original", transform=train_transform)
    else:
        train_dataset = CachedRawDataset(train_records, train_transform)
    loader_args = {
        "batch_size": 16, "shuffle": True, "num_workers": 0,
        "pin_memory": device.type == "cuda", "generator": generator,
    }
    if legacy_path:
        loader_args["worker_init_fn"] = seed_worker
    loader = DataLoader(train_dataset, **loader_args)
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 4)
    model.to(device).train()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    images, labels, paths = next(iter(loader))
    images = images.to(device)
    labels = labels.to(device)
    initial_parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
    logits = model(images)
    loss = criterion(logits, labels)
    optimizer.zero_grad()
    loss.backward()
    gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
    optimizer.step()
    updated_parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
    return {
        "class_weights": class_weights,
        "paths": list(paths),
        "images": images.detach().cpu(),
        "labels": labels.detach().cpu(),
        "initial_parameters": initial_parameters,
        "initial_logits": logits.detach().cpu(),
        "loss": float(loss.detach().item()),
        "gradients": gradients,
        "updated_parameters": updated_parameters,
    }


def tensor_max_delta(left, right):
    return max(float((left[key] - right[key]).abs().max().item()) for key in left)


def audit_first_step(device):
    manifest = pd.read_csv(SPLIT)
    train_frame = manifest[manifest.split == "train"].copy()
    records = []
    for row in train_frame.itertuples(index=False):
        gray = cv2.imread(str(ROOT / row.image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError("Unreadable training image during first-step audit")
        records.append((gray, int(row.label), row.image_path))
    results = []
    for seed in SEEDS:
        legacy = first_training_step(seed, device, True, records, train_frame)
        current = first_training_step(seed, device, False, records, train_frame)
        results.append({
            "seed": seed,
            "same_first_batch_paths": legacy["paths"] == current["paths"],
            "same_first_batch_labels": bool(torch.equal(legacy["labels"], current["labels"])),
            "first_batch_max_abs_tensor_delta": float((legacy["images"] - current["images"]).abs().max().item()),
            "initial_model_state_max_abs_delta": tensor_max_delta(legacy["initial_parameters"], current["initial_parameters"]),
            "initial_logits_max_abs_delta": float((legacy["initial_logits"] - current["initial_logits"]).abs().max().item()),
            "loss_abs_delta": abs(legacy["loss"] - current["loss"]),
            "gradient_max_abs_delta": tensor_max_delta(legacy["gradients"], current["gradients"]),
            "first_update_state_max_abs_delta": tensor_max_delta(legacy["updated_parameters"], current["updated_parameters"]),
            "historical_class_weights": legacy["class_weights"],
            "new_runner_class_weights": current["class_weights"],
        })
        del legacy, current
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = {
        "device": str(device),
        "seed_results": results,
        "worker_init_fn_difference": "Stage 4 sets worker_init_fn; both paths use num_workers=0, so no worker is created.",
        "note": "One controlled first training step per seed using actual Phase 1 training images; diagnostic only, not a model run or performance result.",
    }
    del records
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {
        "classification": "under investigation; historical and fresh same-device runs differ",
        "current_runtime": {
            "python": __import__("sys").version.split()[0], "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_deterministic_before_probe": torch.backends.cudnn.deterministic,
            "cudnn_benchmark_before_probe": torch.backends.cudnn.benchmark,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "historical_validation_replay": replay_archived_checkpoints(device),
        "first_batch_replay": audit_first_step(device),
        "test_partition_loaded": False,
    }
    first_steps_match = all(
        item["same_first_batch_paths"] and item["same_first_batch_labels"]
        and item["first_batch_max_abs_tensor_delta"] == 0
        and item["initial_model_state_max_abs_delta"] == 0
        and item["initial_logits_max_abs_delta"] == 0
        and item["loss_abs_delta"] == 0
        and item["gradient_max_abs_delta"] == 0
        and item["first_update_state_max_abs_delta"] == 0
        for item in results["first_batch_replay"]["seed_results"]
    )
    available_replays = [item for item in results["historical_validation_replay"] if item.get("checkpoint_available")]
    if not first_steps_match:
        results["classification"] = "confirmed training-order/transform discrepancy"
    elif available_replays and all(item["prediction_mismatch_count"] == 0 for item in available_replays) and len(available_replays) < len(SEEDS):
        results["classification"] = "unresolved; no first-step code discrepancy found, seed-17 predicted classes replay, but historical seed-42/2026 checkpoints and historical software versions are unavailable; platform effect is plausible but unproven"
    elif available_replays and all(item["matches_archived_predictions"] for item in available_replays):
        results["classification"] = "training paths match on current hardware; available archived checkpoints reproduce validation; historical environment details still limit attribution"
    else:
        results["classification"] = "saved historical checkpoints do not reproduce archived probabilities under current validation pipeline"
    path = OUT / "causal_audit.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()