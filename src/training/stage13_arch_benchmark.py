"""Stage 13: Bounded image-level pretrained architecture comparison (ResNet-18 vs EfficientNet-B0 vs Swin-T).

Strictly excludes split=='test', uses frozen train/val manifest and matched training recipe.
"""

import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    Swin_T_Weights,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_CSV = REPO_ROOT / "Dataset" / "splits" / "splits.csv"
EXPECTED_SPLITS_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"
RAW_ROT5_MANIFEST = REPO_ROOT / "results" / "experiments" / "raw_rot5_seed17" / "run_manifest.json"
OUT_ROOT = REPO_ROOT / "results" / "continuation" / "stage13_arch_comparison_2026-12-07"
RUNS_DIR = OUT_ROOT / "runs"

CLASS_NAMES = (
    "Mild_Demented",
    "Moderate_Demented",
    "Non_Demented",
    "Very_Mild_Demented",
)
SEEDS = (17, 42, 2026)

ARCH_SPECS = {
    "resnet18": {
        "display_name": "ResNet-18 (Matched Control)",
        "weight_enum": "ResNet18_Weights.IMAGENET1K_V1",
        "official_source": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "cache_filename": "resnet18-f37072fd.pth",
        "expected_weight_sha256": "F37072FD47E89C5E827621C5BAFFA7500819F7896BBACEC160B1A16C560E07EC",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "weight_enum": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "official_source": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
        "cache_filename": "efficientnet_b0_rwightman-7f5810bc.pth",
        "expected_weight_sha256": "7F5810BC96DEF8F7552D5B7E68D53C4786F81167D28291B21C0D90E1FCA14934",
    },
    "swin_t": {
        "display_name": "Swin-Tiny (Compact Transformer)",
        "weight_enum": "Swin_T_Weights.IMAGENET1K_V1",
        "official_source": "https://download.pytorch.org/models/swin_t-704ceda3.pth",
        "cache_filename": "swin_t-704ceda3.pth",
        "expected_weight_sha256": "704CEDA373461B0A224FCDDDD75CD2A5E9F8064512ED47ADBDDEF7F343FD147B",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class CachedRawMRIDataset(Dataset):
    """In-memory raw grayscale MRI slice dataset matching Stage 4 RGB-replicated PIL transform."""

    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        raw_gray, label, rel_path = self.records[idx]
        rgb = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img)
        return tensor, torch.tensor(label, dtype=torch.long), rel_path


def build_candidate_model(arch: str, num_classes: int = 4) -> nn.Module:
    """Verify cached official ImageNet weights SHA-256, then construct model with 4-class linear head."""
    spec = ARCH_SPECS[arch]
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / spec["cache_filename"]
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cached pretrained weight file missing for {arch}: {cache_path}")
    actual_sha = sha256_file(cache_path)
    if actual_sha != spec["expected_weight_sha256"]:
        raise RuntimeError(f"Weight hash mismatch for {arch}: {actual_sha} != {spec['expected_weight_sha256']}")

    if arch == "resnet18":
        model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "swin_t":
        model = models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return model


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 4) -> float:
    one_hot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def train_one_run(
    arch: str,
    seed: int,
    train_cache,
    val_cache,
    class_weights: list[float],
    splits_sha256: str,
    device: torch.device,
    lr: float = 1e-4,
    batch_size: int = 16,
    max_epochs: int = 8,
    patience: int = 5,
) -> dict:
    run_id = f"{arch}_raw_rot5_seed{seed}"
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        raise RuntimeError(f"Immutable run directory already exists: {run_dir}")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=False)

    seed_everything(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
        norm,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm,
    ])

    train_loader = DataLoader(
        CachedRawMRIDataset(train_cache, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        CachedRawMRIDataset(val_cache, val_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_candidate_model(arch, num_classes=4).to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_ckpt_path = ckpt_dir / "best_model.pth"
    best_val_preds = None
    epochs_no_improve = 0

    t_run_start = time.time()
    for epoch in range(1, max_epochs + 1):
        t_ep = time.time()
        model.train()
        running_train_loss = 0.0
        for imgs, lbls, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            running_train_loss += float(loss.item())

        train_loss = running_train_loss / len(train_loader)

        model.eval()
        running_val_loss = 0.0
        val_targets, val_preds, val_probs, val_paths = [], [], [], []
        with torch.no_grad():
            for imgs, lbls, paths in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)
                logits = model(imgs)
                loss = criterion(logits, lbls)
                running_val_loss += float(loss.item())
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                val_targets.extend(lbls.cpu().tolist())
                val_preds.extend(preds.cpu().tolist())
                val_probs.extend(probs.cpu().tolist())
                val_paths.extend(paths)

        val_loss = running_val_loss / len(val_loader)
        y_true = np.asarray(val_targets, dtype=np.int64)
        y_pred = np.asarray(val_preds, dtype=np.int64)
        probs_np = np.asarray(val_probs, dtype=np.float64)

        val_acc = float(accuracy_score(y_true, y_pred))
        val_bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        val_nll = float(log_loss(y_true, np.clip(probs_np, 1e-12, 1.0), labels=[0, 1, 2, 3]))
        val_brier = multiclass_brier(y_true, probs_np, num_classes=4)
        prec = precision_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        rec = recall_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        f1s = f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
        ep_sec = time.time() - t_ep

        print(
            f"[{run_id}] Epoch {epoch:02d}/{max_epochs:02d} ({ep_sec:.1f}s) | "
            f"TrLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"Acc {val_acc:.4f} | BalAcc {val_bal_acc:.4f} | MacroF1 {val_macro_f1:.4f} | "
            f"ModRec {rec[1]:.4f}",
            flush=True,
        )

        epoch_rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_balanced_accuracy": val_bal_acc,
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_weighted_f1,
            "val_nll": val_nll,
            "val_brier": val_brier,
            "per_class_precision": [float(x) for x in prec],
            "per_class_recall": [float(x) for x in rec],
            "per_class_f1": [float(x) for x in f1s],
            "confusion_matrix": cm,
            "epoch_duration_sec": ep_sec,
        }
        history.append(epoch_rec)

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_ckpt_path)
            best_val_preds = pd.DataFrame({
                "image_path": val_paths,
                "actual": val_targets,
                "predicted": val_preds,
                "prob_mild": probs_np[:, 0],
                "prob_moderate": probs_np[:, 1],
                "prob_non": probs_np[:, 2],
                "prob_verymild": probs_np[:, 3],
            })
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{run_id}] Early stop triggered at epoch {epoch}", flush=True)
                break

    total_sec = time.time() - t_run_start
    peak_vram_bytes = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    ckpt_sha256 = sha256_file(best_ckpt_path).lower()

    pd.DataFrame([
        {
            "epoch": h["epoch"],
            "train_loss": h["train_loss"],
            "val_loss": h["val_loss"],
            "val_accuracy": h["val_accuracy"],
            "val_balanced_accuracy": h["val_balanced_accuracy"],
            "val_macro_f1": h["val_macro_f1"],
            "val_nll": h["val_nll"],
            "val_brier": h["val_brier"],
            "mild_recall": h["per_class_recall"][0],
            "moderate_recall": h["per_class_recall"][1],
            "non_recall": h["per_class_recall"][2],
            "verymild_recall": h["per_class_recall"][3],
            "duration_sec": h["epoch_duration_sec"],
        }
        for h in history
    ]).to_csv(run_dir / "history.csv", index=False)

    best_val_preds.to_csv(run_dir / "val_predictions.csv", index=False)
    best_rec = next(h for h in history if h["epoch"] == best_epoch)
    spec = ARCH_SPECS[arch]

    manifest = {
        "run_id": run_id,
        "arch_code": arch,
        "arch_display_name": spec["display_name"],
        "seed": seed,
        "test_partition_loaded": False,
        "validation_exploratory_only": True,
        "splits_manifest_sha256": splits_sha256,
        "class_index_mapping": {str(i): c for i, c in enumerate(CLASS_NAMES)},
        "train_count": len(train_cache),
        "validation_count": len(val_cache),
        "class_weights": class_weights,
        "weight_provenance": {
            "package": f"torchvision=={sys.modules['torchvision'].__version__}",
            "weight_enum": spec["weight_enum"],
            "official_source": spec["official_source"],
            "pretrained_weight_file_sha256": spec["expected_weight_sha256"].lower(),
        },
        "param_count": param_count,
        "trainable_params": trainable_params,
        "config": {
            "preprocessing": "raw_grayscale_rgb_pil_224",
            "train_augmentation": "RandomRotation(5)",
            "val_augmentation": "none",
            "optimizer": "Adam",
            "lr": lr,
            "weight_decay": 0.0,
            "effective_batch_size": batch_size,
            "physical_batch_size": batch_size,
            "grad_accum_steps": 1,
            "max_epochs": max_epochs,
            "patience": patience,
            "scheduler": None,
            "label_smoothing": 0.0,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": sys.modules["torchvision"].__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "None",
            "gpu_total_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory) if device.type == "cuda" else 0,
            "peak_cuda_allocated_bytes": peak_vram_bytes,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
        "duration_sec": round(total_sec, 2),
        "best_epoch": best_epoch,
        "best_checkpoint_path": str(best_ckpt_path.relative_to(REPO_ROOT)),
        "best_checkpoint_sha256": ckpt_sha256,
        "best_val_accuracy": best_rec["val_accuracy"],
        "best_val_balanced_accuracy": best_rec["val_balanced_accuracy"],
        "best_val_macro_f1": best_rec["val_macro_f1"],
        "best_val_weighted_f1": best_rec["val_weighted_f1"],
        "best_val_nll": best_rec["val_nll"],
        "best_val_brier": best_rec["val_brier"],
        "best_per_class_precision": dict(zip(CLASS_NAMES, best_rec["per_class_precision"])),
        "best_per_class_recall": dict(zip(CLASS_NAMES, best_rec["per_class_recall"])),
        "best_per_class_f1": dict(zip(CLASS_NAMES, best_rec["per_class_f1"])),
        "best_confusion_matrix": best_rec["confusion_matrix"],
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Free GPU memory cleanly between runs
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return manifest


def mean_sd(vals: list[float]) -> dict:
    return {
        "mean": float(statistics.mean(vals)),
        "sd": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def evaluate_promotion(arch: str, runs_by_seed: dict, control_runs_by_seed: dict) -> dict:
    reasons = []
    macro_f1_gains = []
    for s in SEEDS:
        r_cand = runs_by_seed[s]
        r_ctrl = control_runs_by_seed[s]
        df1 = r_cand["best_val_macro_f1"] - r_ctrl["best_val_macro_f1"]
        macro_f1_gains.append(df1)
        if df1 <= 0.0:
            reasons.append(f"Seed {s}: Macro-F1 delta {df1*100:+.2f} pp (not strictly > 0)")

        d_mod_rec = r_cand["best_per_class_recall"]["Moderate_Demented"] - r_ctrl["best_per_class_recall"]["Moderate_Demented"]
        if d_mod_rec < -1e-9:
            reasons.append(f"Seed {s}: Moderate recall regressed {d_mod_rec*100:+.2f} pp")

        for cls_name in CLASS_NAMES:
            d_rec = (r_cand["best_per_class_recall"][cls_name] - r_ctrl["best_per_class_recall"][cls_name]) * 100.0
            d_f1 = (r_cand["best_per_class_f1"][cls_name] - r_ctrl["best_per_class_f1"][cls_name]) * 100.0
            if d_rec < -2.0:
                reasons.append(f"Seed {s}: {cls_name} recall dropped {d_rec:+.2f} pp (< -2.0 pp)")
            if d_f1 < -2.0:
                reasons.append(f"Seed {s}: {cls_name} F1 dropped {d_f1:+.2f} pp (< -2.0 pp)")

    mean_acc_cand = statistics.mean(runs_by_seed[s]["best_val_accuracy"] for s in SEEDS)
    mean_acc_ctrl = statistics.mean(control_runs_by_seed[s]["best_val_accuracy"] for s in SEEDS)
    if mean_acc_cand < mean_acc_ctrl - 1e-9:
        reasons.append(f"Mean accuracy dropped {(mean_acc_cand - mean_acc_ctrl)*100:+.2f} pp")

    mean_bal_cand = statistics.mean(runs_by_seed[s]["best_val_balanced_accuracy"] for s in SEEDS)
    mean_bal_ctrl = statistics.mean(control_runs_by_seed[s]["best_val_balanced_accuracy"] for s in SEEDS)
    if mean_bal_cand < mean_bal_ctrl - 1e-9:
        reasons.append(f"Mean balanced accuracy dropped {(mean_bal_cand - mean_bal_ctrl)*100:+.2f} pp")

    return {
        "candidate": arch,
        "promoted": len(reasons) == 0,
        "macro_f1_deltas_pp": {str(s): round(g * 100.0, 4) for s, g in zip(SEEDS, macro_f1_gains)},
        "failure_reasons": reasons,
    }


def main():
    splits_sha256 = sha256_file(SPLITS_CSV).lower()
    if splits_sha256 != EXPECTED_SPLITS_SHA256:
        raise RuntimeError(f"splits.csv SHA-256 mismatch: {splits_sha256}")

    df = pd.read_csv(SPLITS_CSV)
    # Strictly filter out test split before reading any image bytes
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    assert len(train_df) == 4480 and len(val_df) == 960
    assert not any(train_df["split"] == "test") and not any(val_df["split"] == "test")

    counts = train_df["label"].value_counts().reindex(range(4), fill_value=0)
    class_weights = (len(train_df) / (4.0 * counts.values)).tolist()
    saved_manifest = json.loads(RAW_ROT5_MANIFEST.read_text(encoding="utf-8"))
    weight_diff = max(abs(a - b) for a, b in zip(class_weights, saved_manifest["class_weights"]))
    if weight_diff > 1e-12:
        raise RuntimeError(f"Recomputed class weights differ from saved manifest by {weight_diff}")

    print(f"Verified splits.csv SHA-256: {splits_sha256}", flush=True)
    print(f"Verified recomputed train class weights match saved manifest (max_diff={weight_diff:.1e})", flush=True)

    train_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in train_df.iterrows()
    ]
    val_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in val_df.iterrows()
    ]
    if any(img is None for img, _, _ in train_cache + val_cache):
        raise RuntimeError("Failed to decode one or more train/validation images.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    all_runs = []
    by_arch = {}
    for arch in ("resnet18", "efficientnet_b0", "swin_t"):
        by_arch[arch] = {}
        for seed in SEEDS:
            manifest = train_one_run(
                arch=arch,
                seed=seed,
                train_cache=train_cache,
                val_cache=val_cache,
                class_weights=class_weights,
                splits_sha256=splits_sha256,
                device=device,
            )
            by_arch[arch][seed] = manifest
            all_runs.append(manifest)

    # Compile per-run CSV and cross-seed aggregate summary
    run_rows = []
    for m in all_runs:
        cm = m["best_confusion_matrix"]
        run_rows.append({
            "run_id": m["run_id"],
            "arch_code": m["arch_code"],
            "seed": m["seed"],
            "param_count": m["param_count"],
            "peak_vram_gb": round(m["environment"]["peak_cuda_allocated_bytes"] / (1024**3), 3),
            "duration_sec": m["duration_sec"],
            "best_epoch": m["best_epoch"],
            "val_accuracy": m["best_val_accuracy"],
            "val_balanced_accuracy": m["best_val_balanced_accuracy"],
            "val_macro_f1": m["best_val_macro_f1"],
            "val_nll": m["best_val_nll"],
            "val_brier": m["best_val_brier"],
            "mild_rec_n134": m["best_per_class_recall"]["Mild_Demented"],
            "mod_rec_n10": m["best_per_class_recall"]["Moderate_Demented"],
            "non_rec_n480": m["best_per_class_recall"]["Non_Demented"],
            "verymild_rec_n336": m["best_per_class_recall"]["Very_Mild_Demented"],
            "mild_f1": m["best_per_class_f1"]["Mild_Demented"],
            "mod_f1": m["best_per_class_f1"]["Moderate_Demented"],
            "non_f1": m["best_per_class_f1"]["Non_Demented"],
            "verymild_f1": m["best_per_class_f1"]["Very_Mild_Demented"],
            "checkpoint_sha256": m["best_checkpoint_sha256"],
        })
    pd.DataFrame(run_rows).to_csv(OUT_ROOT / "stage13_per_run_metrics.csv", index=False)

    aggregates = {}
    for arch in ("resnet18", "efficientnet_b0", "swin_t"):
        runs = [by_arch[arch][s] for s in SEEDS]
        aggregates[arch] = {
            "display_name": ARCH_SPECS[arch]["display_name"],
            "param_count": runs[0]["param_count"],
            "val_accuracy": mean_sd([r["best_val_accuracy"] for r in runs]),
            "val_balanced_accuracy": mean_sd([r["best_val_balanced_accuracy"] for r in runs]),
            "val_macro_f1": mean_sd([r["best_val_macro_f1"] for r in runs]),
            "val_nll": mean_sd([r["best_val_nll"] for r in runs]),
            "val_brier": mean_sd([r["best_val_brier"] for r in runs]),
            "moderate_recall_n10": mean_sd([r["best_per_class_recall"]["Moderate_Demented"] for r in runs]),
            "verymild_recall_n336": mean_sd([r["best_per_class_recall"]["Very_Mild_Demented"] for r in runs]),
            "peak_vram_gb_max": max(r["environment"]["peak_cuda_allocated_bytes"] for r in runs) / (1024**3),
        }

    promotion = {
        "reference": "resnet18",
        "candidates": {
            "efficientnet_b0": evaluate_promotion("efficientnet_b0", by_arch["efficientnet_b0"], by_arch["resnet18"]),
            "swin_t": evaluate_promotion("swin_t", by_arch["swin_t"], by_arch["resnet18"]),
        },
    }
    promoted_list = [k for k, v in promotion["candidates"].items() if v["promoted"]]
    if promoted_list:
        best_promoted = max(promoted_list, key=lambda a: aggregates[a]["val_macro_f1"]["mean"])
        promotion["selected_architecture"] = best_promoted
    else:
        promotion["selected_architecture"] = "resnet18 (retain matched reference)"

    summary_payload = {
        "stage": "Stage 13 — Bounded Pretrained Architecture Comparison",
        "test_partition_loaded": False,
        "splits_manifest_sha256": splits_sha256,
        "train_class_weights": class_weights,
        "recomputed_weights_max_diff": weight_diff,
        "aggregates": aggregates,
        "promotion_evaluation": promotion,
    }
    (OUT_ROOT / "stage13_comparison_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
