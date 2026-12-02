"""Bounded raw+rotation validation tuning; never constructs a test dataset."""

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get(
    "BRAINX_ACCURACY_OUTPUT_DIR",
    ROOT / "results/continuation/accuracy_tuning_20261127",
)).resolve()
SPLIT_PATH = ROOT / "Dataset/splits/splits.csv"
EXPECTED_SPLIT_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"
FROZEN_CHECKPOINT_SHA256 = "6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f"
SEEDS = (17, 42, 2026)
CLASS_FOLDERS = ("Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented")
CLASS_NAMES = tuple(value.replace("_", " ") for value in CLASS_FOLDERS)
CLASS_WEIGHTS = [1.7862838915470494, 24.88888888888889, 0.5, 0.7142857142857143]
SELECTION_RULE = json.loads(
    (ROOT / "results/continuation/raw_rot5_imbalance/selection.json").read_text(encoding="utf-8")
)["selection_rule"]

CONFIGS = {
    "control": {"name": "raw_rot5_control", "lr": 1e-4, "weight_decay": 0.0, "max_epochs": 8},
    "longer_epochs12": {"name": "raw_rot5_epochs12", "lr": 1e-4, "weight_decay": 0.0, "max_epochs": 12},
    "weight_decay_1e-4": {"name": "raw_rot5_wd1e-4", "lr": 1e-4, "weight_decay": 1e-4, "max_epochs": 8},
}
PATIENCE = 5
BATCH_SIZE = 16


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_train_validation_rows():
    """Stream only training/validation metadata into records; skip test rows."""
    train, validation = [], []
    with SPLIT_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "class_name", "label", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError("Phase 1 split manifest schema changed")
        for row in reader:
            partition = row["split"]
            if partition == "test":
                continue
            if partition not in {"train", "validation"}:
                raise RuntimeError("Unexpected split name in manifest")
            item = {
                "image_path": row["image_path"],
                "class_name": row["class_name"],
                "label": int(row["label"]),
            }
            (train if partition == "train" else validation).append(item)
    return train, validation


def cache_grayscale(records, expected_split):
    cached = []
    class_counts = [0, 0, 0, 0]
    for row in records:
        if row["class_name"] not in CLASS_FOLDERS:
            raise RuntimeError("Unexpected dataset class label")
        label = int(row["label"])
        expected_label = CLASS_FOLDERS.index(row["class_name"])
        if label != expected_label:
            raise RuntimeError("Manifest label order differs from frozen checkpoint class order")
        image_path = ROOT / row["image_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Unreadable {expected_split} image in tuning input")
        cached.append((image, label, row["image_path"]))
        class_counts[label] += 1
    return cached, class_counts


class CachedRawDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        gray, label, path = self.records[index]
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        image = self.transform(Image.fromarray(rgb))
        return image, label, path


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def run_one(run_id, config_key, seed):
    config = CONFIGS[config_key]
    run_dir = OUTPUT_ROOT / "runs" / config["name"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = run_dir / "best_model.pth"
    manifest_path = run_dir / "run_manifest.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    environment = {
        "python": sys.version.split()[0], "platform": sys.platform, "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__, "opencv": cv2.__version__,
        "numpy": np.__version__, "pillow": __import__("PIL").__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
    }
    initial_manifest = {
        "run_id": run_id, "status": "running", "config": config, "seed": seed,
        "selection_metric": "validation macro-F1; strict improvement; patience 5",
        "selection_guardrail": SELECTION_RULE, "split_sha256": EXPECTED_SPLIT_SHA256,
        "frozen_reference_checkpoint_sha256": FROZEN_CHECKPOINT_SHA256,
        "architecture": "torchvision ResNet-18 with four-output head",
        "initialization": "torchvision ResNet18_Weights.DEFAULT (ImageNet)",
        "class_order": list(CLASS_NAMES), "class_weights": CLASS_WEIGHTS,
        "preprocessing": "OpenCV grayscale -> RGB channel replication -> PIL Resize(224,224) -> ToTensor -> ImageNet normalization",
        "training_transform": "Resize(224,224), torchvision RandomRotation(5), ToTensor, ImageNet normalization",
        "validation_transform": "Resize(224,224), ToTensor, ImageNet normalization; no stochastic augmentation",
        "batch_size": BATCH_SIZE, "optimizer": "Adam", "loss": "weighted CrossEntropyLoss",
        "patience": PATIENCE, "device": str(device), "environment": environment,
        "test_partition_loaded": False,
    }
    write_json(manifest_path, initial_manifest)
    try:
        set_seeds(seed)
        train_rows, validation_rows = read_train_validation_rows()
        if len(train_rows) != 4480 or len(validation_rows) != 960:
            raise RuntimeError("Training/validation split counts changed")
        train_cache, train_counts = cache_grayscale(train_rows, "train")
        validation_cache, validation_counts = cache_grayscale(validation_rows, "validation")
        if train_counts != [627, 45, 2240, 1568] or validation_counts != [134, 10, 480, 336]:
            raise RuntimeError("Train/validation class support differs from frozen manifest")
        shared_normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.RandomRotation(5),
            transforms.ToTensor(), shared_normalize,
        ])
        validation_transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(), shared_normalize,
        ])
        train_dataset = CachedRawDataset(train_cache, train_transform)
        validation_dataset = CachedRawDataset(validation_cache, validation_transform)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
            generator=generator, pin_memory=device.type == "cuda",
        )
        validation_loader = DataLoader(
            validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
            pin_memory=device.type == "cuda",
        )

        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 4)
        model.to(device)
        weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
        )
        history = []
        best_macro_f1 = -1.0
        best_epoch = None
        best_validation = None
        epochs_without_improvement = 0
        peak_memory = 0
        for epoch in range(1, int(config["max_epochs"]) + 1):
            start = time.time()
            model.train()
            total_train_loss = 0.0
            for images, labels, _ in train_loader:
                images = images.to(device, non_blocking=True)
                labels = torch.as_tensor(labels, dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_train_loss += float(loss.detach().item())
            train_loss = total_train_loss / len(train_loader)

            model.eval()
            total_validation_loss = 0.0
            true_labels, predicted_labels, probability_rows, image_paths = [], [], [], []
            with torch.no_grad():
                for images, labels, paths in validation_loader:
                    images = images.to(device, non_blocking=True)
                    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
                    logits = model(images)
                    total_validation_loss += float(criterion(logits, labels).item())
                    probs = logits.softmax(dim=1)
                    predictions = logits.argmax(dim=1)
                    true_labels.extend(labels.cpu().tolist())
                    predicted_labels.extend(predictions.cpu().tolist())
                    probability_rows.extend(probs.cpu().tolist())
                    image_paths.extend(paths)
            validation_loss = total_validation_loss / len(validation_loader)
            accuracy = float(accuracy_score(true_labels, predicted_labels))
            balanced_accuracy = float(balanced_accuracy_score(true_labels, predicted_labels))
            macro_f1 = float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0))
            precision, recall, class_f1, support = precision_recall_fscore_support(
                true_labels, predicted_labels, labels=[0, 1, 2, 3], zero_division=0
            )
            matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2, 3])
            epoch_record = {
                "epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss,
                "validation_accuracy": accuracy, "validation_balanced_accuracy": balanced_accuracy,
                "validation_macro_f1": macro_f1,
                "per_class_precision": precision.tolist(), "per_class_recall": recall.tolist(),
                "per_class_f1": class_f1.tolist(), "per_class_support": support.tolist(),
                "confusion_matrix": matrix.tolist(), "epoch_seconds": time.time() - start,
            }
            history.append(epoch_record)
            if device.type == "cuda":
                peak_memory = max(peak_memory, int(torch.cuda.max_memory_allocated(device)))
            print(
                f"{run_id} epoch={epoch}/{config['max_epochs']} "
                f"train_loss={train_loss:.4f} val_loss={validation_loss:.4f} "
                f"val_acc={accuracy:.4f} val_macro_f1={macro_f1:.4f} "
                f"moderate={int(matrix[1, 1])}/{int(support[1])}", flush=True,
            )
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                best_epoch = epoch
                epochs_without_improvement = 0
                best_validation = {
                    "true": list(true_labels), "predicted": list(predicted_labels),
                    "probabilities": list(probability_rows), "paths": list(image_paths),
                    "accuracy": accuracy, "balanced_accuracy": balanced_accuracy,
                    "macro_f1": macro_f1, "precision": precision.tolist(),
                    "recall": recall.tolist(), "f1": class_f1.tolist(),
                    "support": support.tolist(), "confusion_matrix": matrix.tolist(),
                }
                torch.save(model.state_dict(), checkpoint_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= PATIENCE:
                    break

        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        predictions = pd.DataFrame({
            "image_path": best_validation["paths"], "actual": best_validation["true"],
            "predicted": best_validation["predicted"],
            "prob_mild": [row[0] for row in best_validation["probabilities"]],
            "prob_moderate": [row[1] for row in best_validation["probabilities"]],
            "prob_non": [row[2] for row in best_validation["probabilities"]],
            "prob_verymild": [row[3] for row in best_validation["probabilities"]],
        })
        predictions.to_csv(run_dir / "val_predictions.csv", index=False)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        frame = pd.DataFrame(history)
        axes[0].plot(frame.epoch, frame.train_loss, label="train")
        axes[0].plot(frame.epoch, frame.validation_loss, label="validation")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
        axes[1].plot(frame.epoch, frame.validation_accuracy)
        axes[1].set_title("Validation accuracy"); axes[1].set_xlabel("Epoch")
        axes[2].plot(frame.epoch, frame.validation_macro_f1)
        axes[2].set_title("Validation macro-F1"); axes[2].set_xlabel("Epoch")
        fig.tight_layout(); fig.savefig(run_dir / "training_curves.png", dpi=140); plt.close(fig)

        fig, axis = plt.subplots(figsize=(6, 5))
        axis.imshow(best_validation["confusion_matrix"], cmap="Blues")
        axis.set_xticks(range(4), CLASS_NAMES, rotation=35, ha="right")
        axis.set_yticks(range(4), CLASS_NAMES)
        axis.set_xlabel("Predicted dataset label"); axis.set_ylabel("True dataset label")
        axis.set_title(f"{run_id}: validation confusion matrix")
        for row in range(4):
            for column in range(4):
                axis.text(column, row, best_validation["confusion_matrix"][row][column], ha="center", va="center")
        fig.tight_layout(); fig.savefig(run_dir / "validation_confusion_matrix.png", dpi=140); plt.close(fig)

        initial_manifest.update({
            "status": "completed", "epochs_completed": len(history), "best_epoch": best_epoch,
            "best_validation_accuracy": best_validation["accuracy"],
            "best_validation_balanced_accuracy": best_validation["balanced_accuracy"],
            "best_validation_macro_f1": best_validation["macro_f1"],
            "per_class_precision": best_validation["precision"],
            "per_class_recall": best_validation["recall"], "per_class_f1": best_validation["f1"],
            "per_class_support": best_validation["support"],
            "confusion_matrix": best_validation["confusion_matrix"],
            "train_support": train_counts, "validation_support": validation_counts,
            "checkpoint_sha256": sha256(checkpoint_path),
            "peak_cuda_allocated_bytes": peak_memory,
        })
        write_json(manifest_path, initial_manifest)
        print(f"COMPLETED {run_id} best_epoch={best_epoch} acc={best_validation['accuracy']:.4f} "
              f"macro_f1={best_validation['macro_f1']:.4f} checkpoint_sha256={initial_manifest['checkpoint_sha256']}", flush=True)
        return initial_manifest
    except Exception as exc:
        initial_manifest.update({"status": "failed", "failure_type": type(exc).__name__, "failure_message": str(exc)})
        write_json(manifest_path, initial_manifest)
        raise


def summarize(output_root):
    manifests = []
    for path in sorted((output_root / "runs").glob("*/seed_*/run_manifest.json")):
        manifests.append(json.loads(path.read_text(encoding="utf-8")))
    with (output_root / "run_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = ["config", "seed", "status", "best_epoch", "epochs_completed", "accuracy",
                   "balanced_accuracy", "macro_f1", "moderate_correct", "moderate_support",
                   "checkpoint_sha256", "peak_cuda_allocated_bytes"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for manifest in manifests:
            confusion = manifest.get("confusion_matrix") or [[0] * 4 for _ in range(4)]
            writer.writerow({
                "config": manifest["config"]["name"], "seed": manifest["seed"], "status": manifest["status"],
                "best_epoch": manifest.get("best_epoch"), "epochs_completed": manifest.get("epochs_completed"),
                "accuracy": manifest.get("best_validation_accuracy"),
                "balanced_accuracy": manifest.get("best_validation_balanced_accuracy"),
                "macro_f1": manifest.get("best_validation_macro_f1"),
                "moderate_correct": confusion[1][1] if manifest["status"] == "completed" else None,
                "moderate_support": manifest.get("per_class_support", [None, None, None, None])[1]
                if manifest["status"] == "completed" else None,
                "checkpoint_sha256": manifest.get("checkpoint_sha256"),
                "peak_cuda_allocated_bytes": manifest.get("peak_cuda_allocated_bytes"),
            })
    return manifests


def orchestrate():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs_dir = OUTPUT_ROOT / "runs"
    runs_dir.mkdir(exist_ok=False)
    if sha256(SPLIT_PATH) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("Fixed split checksum differs; refusing to train")
    frozen_path = ROOT / "checkpoints/resnet18_frozen_winner.pth"
    if sha256(frozen_path) != FROZEN_CHECKPOINT_SHA256:
        raise RuntimeError("Frozen Phase 1 checkpoint differs; refusing to train")
    environment = os.environ.copy()
    environment["BRAINX_ACCURACY_OUTPUT_DIR"] = str(OUTPUT_ROOT)
    commands = []
    for config_key, config in CONFIGS.items():
        for seed in SEEDS:
            run_id = f"{config['name']}_seed{seed}"
            log_path = OUTPUT_ROOT / f"{run_id}.log"
            command = [sys.executable, str(Path(__file__).resolve()), "--run-id", run_id,
                       "--config", config_key, "--seed", str(seed)]
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT, env={**environment, "PYTHONHASHSEED": str(seed)},
                                           stdout=log, stderr=subprocess.STDOUT, check=False)
            commands.append({"run_id": run_id, "exit_code": completed.returncode, "log": log_path.name})
            print(f"{run_id}: exit_code={completed.returncode}; log={log_path}", flush=True)
            if completed.returncode:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                print(tail, flush=True)
    manifests = summarize(OUTPUT_ROOT)
    write_json(OUTPUT_ROOT / "orchestration.json", {
        "plan": "experiment_plan.md", "split_sha256": EXPECTED_SPLIT_SHA256,
        "frozen_checkpoint_sha256": FROZEN_CHECKPOINT_SHA256, "commands": commands,
        "completed": sum(item["status"] == "completed" for item in manifests),
        "failed": sum(item["status"] != "completed" for item in manifests),
        "test_partition_loaded": False,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--config", choices=tuple(CONFIGS))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.run_id:
        if not args.config or args.seed is None:
            parser.error("--run-id requires --config and --seed")
        config = CONFIGS[args.config]
        expected = f"{config['name']}_seed{args.seed}"
        if args.run_id != expected:
            parser.error("run ID does not match the predeclared config and seed")
        run_one(args.run_id, args.config, args.seed)
    else:
        orchestrate()


if __name__ == "__main__":
    main()