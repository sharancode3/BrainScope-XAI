"""Stage 14: Justified training-only low-magnitude brightness/contrast/gamma jitter on ResNet-18.

Reuses Stage 13's verified ResNet-18 raw + ±5° runs as the completed matched control.
Strictly excludes split=='test'.
"""

import json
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
from torchvision import transforms
from torchvision.transforms import functional as TF

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.training.stage13_arch_benchmark import (  # noqa: E402
    CLASS_NAMES,
    EXPECTED_SPLITS_SHA256,
    RAW_ROT5_MANIFEST,
    SEEDS,
    SPLITS_CSV,
    build_candidate_model,
    evaluate_promotion,
    mean_sd,
    multiclass_brier,
    seed_everything,
    seed_worker,
    sha256_file,
)

STAGE13_RUNS = REPO_ROOT / "results" / "continuation" / "stage13_arch_comparison_2026-12-07" / "runs"
OUT_ROOT = REPO_ROOT / "results" / "continuation" / "stage14_aug_ablation_2026-12-07"
RUNS_DIR = OUT_ROOT / "runs"


class LowMagnitudeBCGJitter:
    """Apply small training-only brightness, contrast, and gamma jitter within train IQR bounds."""

    def __init__(self, brightness=(0.94, 1.06), contrast=(0.94, 1.06), gamma=(0.94, 1.06), p=0.5):
        self.brightness = brightness
        self.contrast = contrast
        self.gamma = gamma
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            img = TF.adjust_brightness(img, random.uniform(*self.brightness))
        if random.random() < self.p:
            img = TF.adjust_contrast(img, random.uniform(*self.contrast))
        if random.random() < self.p:
            img = TF.adjust_gamma(img, random.uniform(*self.gamma), gain=1.0)
        return img


class RawTrainValDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        raw_gray, label, rel_path = self.records[idx]
        rgb = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2RGB)
        tensor = self.transform(Image.fromarray(rgb))
        return tensor, torch.tensor(label, dtype=torch.long), rel_path


def run_candidate_arm(seed: int, train_cache, val_cache, class_weights: list[float], splits_sha256: str, device: torch.device) -> dict:
    run_id = f"resnet18_raw_rot5_bcg06_seed{seed}"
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
        LowMagnitudeBCGJitter(brightness=(0.94, 1.06), contrast=(0.94, 1.06), gamma=(0.94, 1.06), p=0.5),
        transforms.ToTensor(),
        norm,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm,
    ])

    train_loader = DataLoader(
        RawTrainValDataset(train_cache, train_tf),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        RawTrainValDataset(val_cache, val_tf),
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_candidate_model("resnet18", num_classes=4).to(device)
    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights_t)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_ckpt_path = ckpt_dir / "best_model.pth"
    best_val_preds = None
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, 9):
        t_ep = time.time()
        model.train()
        tr_loss_sum = 0.0
        for imgs, lbls, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item())
        tr_loss = tr_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0.0
        val_targets, val_preds, val_probs, val_paths = [], [], [], []
        with torch.no_grad():
            for imgs, lbls, paths in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)
                logits = model(imgs)
                val_loss_sum += float(criterion(logits, lbls).item())
                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                val_targets.extend(lbls.cpu().tolist())
                val_preds.extend(preds.cpu().tolist())
                val_probs.extend(probs.cpu().tolist())
                val_paths.extend(paths)

        val_loss = val_loss_sum / len(val_loader)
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
            f"[{run_id}] Epoch {epoch:02d}/08 ({ep_sec:.1f}s) | TrLoss {tr_loss:.4f} | "
            f"ValLoss {val_loss:.4f} | Acc {val_acc:.4f} | BalAcc {val_bal_acc:.4f} | "
            f"MacroF1 {val_macro_f1:.4f} | ModRec {rec[1]:.4f}",
            flush=True,
        )

        rec_dict = {
            "epoch": epoch,
            "train_loss": tr_loss,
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
        history.append(rec_dict)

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
            if epochs_no_improve >= 5:
                break

    total_sec = time.time() - t_start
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

    manifest = {
        "run_id": run_id,
        "arch_code": "resnet18",
        "arm": "raw_rot5_bcg06",
        "seed": seed,
        "test_partition_loaded": False,
        "validation_exploratory_only": True,
        "splits_manifest_sha256": splits_sha256,
        "class_index_mapping": {str(i): c for i, c in enumerate(CLASS_NAMES)},
        "train_count": len(train_cache),
        "validation_count": len(val_cache),
        "class_weights": class_weights,
        "config": {
            "preprocessing": "raw_grayscale_rgb_pil_224",
            "train_augmentation": "RandomRotation(5) + LowMagnitudeBCGJitter(0.94..1.06, p=0.5)",
            "val_augmentation": "none",
            "optimizer": "Adam",
            "lr": 1e-4,
            "weight_decay": 0.0,
            "batch_size": 16,
            "max_epochs": 8,
            "patience": 5,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "None",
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
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def mcnemar_pair(ref_csv: Path, cand_csv: Path) -> dict:
    ref = pd.read_csv(ref_csv)
    cand = pd.read_csv(cand_csv)
    assert list(ref["image_path"]) == list(cand["image_path"])
    r_ok = (ref["actual"] == ref["predicted"]).to_numpy()
    c_ok = (cand["actual"] == cand["predicted"]).to_numpy()
    b = int(np.sum(c_ok & (~r_ok)))  # cand right, ref wrong
    c = int(np.sum((~c_ok) & r_ok))  # cand wrong, ref right
    chi2 = ((abs(b - c) - 1) ** 2 / (b + c)) if (b + c) > 0 and abs(b - c) >= 1 else 0.0
    return {
        "n": len(ref),
        "both_correct": int(np.sum(c_ok & r_ok)),
        "cand_right_ctrl_wrong": b,
        "ctrl_right_cand_wrong": c,
        "both_wrong": int(np.sum((~c_ok) & (~r_ok))),
        "edwards_chi2": round(float(chi2), 4),
    }


def main():
    splits_sha256 = sha256_file(SPLITS_CSV).lower()
    if splits_sha256 != EXPECTED_SPLITS_SHA256:
        raise RuntimeError(f"splits.csv SHA-256 mismatch: {splits_sha256}")

    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    assert len(train_df) == 4480 and len(val_df) == 960
    assert not any(train_df["split"] == "test") and not any(val_df["split"] == "test")

    counts = train_df["label"].value_counts().reindex(range(4), fill_value=0)
    class_weights = (len(train_df) / (4.0 * counts.values)).tolist()
    saved_manifest = json.loads(RAW_ROT5_MANIFEST.read_text(encoding="utf-8"))
    if max(abs(a - b) for a, b in zip(class_weights, saved_manifest["class_weights"])) > 1e-12:
        raise RuntimeError("Train class weight mismatch.")

    train_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in train_df.iterrows()
    ]
    val_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in val_df.iterrows()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ctrl_by_seed = {
        s: json.loads((STAGE13_RUNS / f"resnet18_raw_rot5_seed{s}" / "run_manifest.json").read_text(encoding="utf-8"))
        for s in SEEDS
    }
    cand_by_seed = {}
    paired_by_seed = {}
    for s in SEEDS:
        cand_by_seed[s] = run_candidate_arm(s, train_cache, val_cache, class_weights, splits_sha256, device)
        paired_by_seed[str(s)] = mcnemar_pair(
            STAGE13_RUNS / f"resnet18_raw_rot5_seed{s}" / "val_predictions.csv",
            RUNS_DIR / f"resnet18_raw_rot5_bcg06_seed{s}" / "val_predictions.csv",
        )

    promo = evaluate_promotion("resnet18_raw_rot5_bcg06", cand_by_seed, ctrl_by_seed)
    rows = []
    for arm_name, src_dict in [("control_raw_rot5", ctrl_by_seed), ("candA_raw_rot5_bcg06", cand_by_seed)]:
        for s in SEEDS:
            m = src_dict[s]
            rows.append({
                "arm": arm_name,
                "seed": s,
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
                "checkpoint_sha256": m["best_checkpoint_sha256"],
            })
    pd.DataFrame(rows).to_csv(OUT_ROOT / "stage14_per_run_metrics.csv", index=False)

    summary = {
        "stage": "Stage 14 — Justified Training-Only Intensity Augmentation Ablation",
        "test_partition_loaded": False,
        "control_arm": "resnet18_raw_rot5 (completed in Stage 13)",
        "candidate_a": {
            "val_accuracy": mean_sd([cand_by_seed[s]["best_val_accuracy"] for s in SEEDS]),
            "val_balanced_accuracy": mean_sd([cand_by_seed[s]["best_val_balanced_accuracy"] for s in SEEDS]),
            "val_macro_f1": mean_sd([cand_by_seed[s]["best_val_macro_f1"] for s in SEEDS]),
            "val_nll": mean_sd([cand_by_seed[s]["best_val_nll"] for s in SEEDS]),
            "val_brier": mean_sd([cand_by_seed[s]["best_val_brier"] for s in SEEDS]),
            "moderate_recall_n10": mean_sd([cand_by_seed[s]["best_per_class_recall"]["Moderate_Demented"] for s in SEEDS]),
        },
        "control_summary": {
            "val_accuracy": mean_sd([ctrl_by_seed[s]["best_val_accuracy"] for s in SEEDS]),
            "val_balanced_accuracy": mean_sd([ctrl_by_seed[s]["best_val_balanced_accuracy"] for s in SEEDS]),
            "val_macro_f1": mean_sd([ctrl_by_seed[s]["best_val_macro_f1"] for s in SEEDS]),
            "val_nll": mean_sd([ctrl_by_seed[s]["best_val_nll"] for s in SEEDS]),
            "val_brier": mean_sd([ctrl_by_seed[s]["best_val_brier"] for s in SEEDS]),
            "moderate_recall_n10": mean_sd([ctrl_by_seed[s]["best_per_class_recall"]["Moderate_Demented"] for s in SEEDS]),
        },
        "paired_mcnemar_vs_control": paired_by_seed,
        "promotion_evaluation": promo,
        "candidate_b_mixup": "EXCLUDED_NOT_SUPPORTED_BY_LITERATURE_REVIEW",
    }
    (OUT_ROOT / "stage14_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
