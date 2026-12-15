"""Stage 15: Predeclared optimization & seed-ensemble comparison on ResNet-18 (raw + ±5°).

Uses predeclared minimum validation-loss epoch selection rule across all arms and seeds.
Strictly excludes split=='test'.
"""

import json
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

OUT_ROOT = REPO_ROOT / "results" / "continuation" / "stage15_opt_ensemble_2026-12-07"
RUNS_DIR = OUT_ROOT / "runs"


class CachedMRIRaw(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        raw_gray, label, rel_path = self.records[idx]
        rgb = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2RGB)
        return self.transform(Image.fromarray(rgb)), torch.tensor(label, dtype=torch.long), rel_path


def run_opt_arm(arm: str, seed: int, train_cache, val_cache, class_weights: list[float], splits_sha256: str, device: torch.device) -> dict:
    run_id = f"{arm}_seed{seed}"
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
        CachedMRIRaw(train_cache, train_tf),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=gen,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        CachedMRIRaw(val_cache, val_tf),
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_candidate_model("resnet18", num_classes=4).to(device)
    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    steps_per_epoch = len(train_loader)  # 4480 / 16 = 280
    total_steps = 8 * steps_per_epoch

    if arm == "ctrl_valloss":
        criterion = nn.CrossEntropyLoss(weight=weights_t, label_smoothing=0.0)
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
        scheduler = None
    elif arm == "armA_adamw_cosine":
        criterion = nn.CrossEntropyLoss(weight=weights_t, label_smoothing=0.0)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=steps_per_epoch)
        cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - steps_per_epoch, eta_min=1e-6)
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[steps_per_epoch])
    elif arm == "armB_ls005":
        criterion = nn.CrossEntropyLoss(weight=weights_t, label_smoothing=0.05)
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0)
        scheduler = None
    else:
        raise ValueError(f"Unknown arm: {arm}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history = []
    best_val_loss = float("inf")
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
            if scheduler is not None:
                scheduler.step()
            tr_loss_sum += float(loss.item())
        tr_loss = tr_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0.0
        val_targets, val_preds, val_probs, val_logits, val_paths = [], [], [], [], []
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
                val_logits.extend(logits.cpu().tolist())
                val_paths.extend(paths)

        val_loss = val_loss_sum / len(val_loader)
        y_true = np.asarray(val_targets, dtype=np.int64)
        y_pred = np.asarray(val_preds, dtype=np.int64)
        probs_np = np.asarray(val_probs, dtype=np.float64)
        logits_np = np.asarray(val_logits, dtype=np.float64)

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

        # Stage 15 predeclared rule: select checkpoint by minimum validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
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
                "logit_mild": logits_np[:, 0],
                "logit_moderate": logits_np[:, 1],
                "logit_non": logits_np[:, 2],
                "logit_verymild": logits_np[:, 3],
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
        "arm": arm,
        "arch_code": "resnet18",
        "seed": seed,
        "test_partition_loaded": False,
        "validation_exploratory_only": True,
        "epoch_selection_criterion": "min_val_loss",
        "splits_manifest_sha256": splits_sha256,
        "class_index_mapping": {str(i): c for i, c in enumerate(CLASS_NAMES)},
        "train_count": len(train_cache),
        "validation_count": len(val_cache),
        "class_weights": class_weights,
        "config": {
            "optimizer": "AdamW(weight_decay=0.01)" if arm == "armA_adamw_cosine" else "Adam(weight_decay=0.0)",
            "scheduler": "LinearWarmup(1ep)+Cosine(7ep,eta_min=1e-6)" if arm == "armA_adamw_cosine" else None,
            "label_smoothing": 0.05 if arm == "armB_ls005" else 0.0,
            "lr": 1e-4,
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
        "best_val_loss": best_rec["val_loss"],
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


def evaluate_seed_ensemble(arm: str, best_single_manifest: dict) -> dict:
    """Average saved 3-seed validation probabilities (and logits separately) without tuning weights."""
    dfs = [pd.read_csv(RUNS_DIR / f"{arm}_seed{s}" / "val_predictions.csv") for s in SEEDS]
    for df in dfs[1:]:
        assert list(df["image_path"]) == list(dfs[0]["image_path"])
        assert list(df["actual"]) == list(dfs[0]["actual"])

    y_true = dfs[0]["actual"].to_numpy(dtype=np.int64)
    prob_cols = ["prob_mild", "prob_moderate", "prob_non", "prob_verymild"]
    logit_cols = ["logit_mild", "logit_moderate", "logit_non", "logit_verymild"]

    mean_probs = np.mean([d[prob_cols].to_numpy(dtype=np.float64) for d in dfs], axis=0)
    mean_logits = np.mean([d[logit_cols].to_numpy(dtype=np.float64) for d in dfs], axis=0)
    softmax_of_mean_logits = np.exp(mean_logits - mean_logits.max(axis=1, keepdims=True))
    softmax_of_mean_logits /= softmax_of_mean_logits.sum(axis=1, keepdims=True)

    y_pred_prob = mean_probs.argmax(axis=1)
    y_pred_logit = softmax_of_mean_logits.argmax(axis=1)

    def summarize(yp, probs):
        rec = recall_score(y_true, yp, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        prec = precision_score(y_true, yp, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        f1s = f1_score(y_true, yp, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
        return {
            "val_accuracy": float(accuracy_score(y_true, yp)),
            "val_balanced_accuracy": float(balanced_accuracy_score(y_true, yp)),
            "val_macro_f1": float(f1_score(y_true, yp, average="macro", zero_division=0)),
            "val_nll": float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=[0, 1, 2, 3])),
            "val_brier": multiclass_brier(y_true, probs, num_classes=4),
            "per_class_precision": dict(zip(CLASS_NAMES, [float(x) for x in prec])),
            "per_class_recall": dict(zip(CLASS_NAMES, [float(x) for x in rec])),
            "per_class_f1": dict(zip(CLASS_NAMES, [float(x) for x in f1s])),
            "confusion_matrix": confusion_matrix(y_true, yp, labels=[0, 1, 2, 3]).tolist(),
        }

    prob_res = summarize(y_pred_prob, mean_probs)
    logit_res = summarize(y_pred_logit, softmax_of_mean_logits)

    reasons = []
    if prob_res["val_macro_f1"] <= best_single_manifest["best_val_macro_f1"]:
        reasons.append(
            f"Ensemble Macro-F1 ({prob_res['val_macro_f1']:.4f}) <= best single seed ({best_single_manifest['best_val_macro_f1']:.4f})"
        )
    if prob_res["val_accuracy"] < best_single_manifest["best_val_accuracy"] - 1e-9:
        reasons.append("Ensemble accuracy dropped vs best single seed")
    if prob_res["val_balanced_accuracy"] < best_single_manifest["best_val_balanced_accuracy"] - 1e-9:
        reasons.append("Ensemble balanced accuracy dropped vs best single seed")
    if prob_res["per_class_recall"]["Moderate_Demented"] < best_single_manifest["best_per_class_recall"]["Moderate_Demented"] - 1e-9:
        reasons.append("Moderate recall regressed vs best single seed")
    for cls_name in CLASS_NAMES:
        d_rec = (prob_res["per_class_recall"][cls_name] - best_single_manifest["best_per_class_recall"][cls_name]) * 100.0
        d_f1 = (prob_res["per_class_f1"][cls_name] - best_single_manifest["best_per_class_f1"][cls_name]) * 100.0
        if d_rec < -2.0:
            reasons.append(f"{cls_name} recall dropped {d_rec:+.2f} pp")
        if d_f1 < -2.0:
            reasons.append(f"{cls_name} F1 dropped {d_f1:+.2f} pp")

    pd.DataFrame({
        "image_path": dfs[0]["image_path"],
        "actual": y_true,
        "predicted": y_pred_prob,
        "prob_mild": mean_probs[:, 0],
        "prob_moderate": mean_probs[:, 1],
        "prob_non": mean_probs[:, 2],
        "prob_verymild": mean_probs[:, 3],
    }).to_csv(OUT_ROOT / f"{arm}_seed_ensemble_val_predictions.csv", index=False)

    return {
        "arm_ensembled": arm,
        "best_single_seed": best_single_manifest["run_id"],
        "soft_voting_prob_avg": prob_res,
        "logit_avg_reference": logit_res,
        "promoted": len(reasons) == 0,
        "failure_reasons": reasons,
        "independent_confirmation": False,
        "calibrated": False,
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
        raise RuntimeError("Train class weights mismatch.")

    train_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in train_df.iterrows()
    ]
    val_cache = [
        (cv2.imread(str(REPO_ROOT / row["image_path"]), cv2.IMREAD_GRAYSCALE), int(row["label"]), row["image_path"])
        for _, row in val_df.iterrows()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_arm = {}
    all_rows = []
    for arm in ("ctrl_valloss", "armA_adamw_cosine", "armB_ls005"):
        by_arm[arm] = {}
        for s in SEEDS:
            m = run_opt_arm(arm, s, train_cache, val_cache, class_weights, splits_sha256, device)
            by_arm[arm][s] = m
            all_rows.append({
                "arm": arm,
                "seed": s,
                "best_epoch": m["best_epoch"],
                "best_val_loss": m["best_val_loss"],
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
    pd.DataFrame(all_rows).to_csv(OUT_ROOT / "stage15_per_run_metrics.csv", index=False)

    aggregates = {
        arm: {
            "val_loss": mean_sd([by_arm[arm][s]["best_val_loss"] for s in SEEDS]),
            "val_accuracy": mean_sd([by_arm[arm][s]["best_val_accuracy"] for s in SEEDS]),
            "val_balanced_accuracy": mean_sd([by_arm[arm][s]["best_val_balanced_accuracy"] for s in SEEDS]),
            "val_macro_f1": mean_sd([by_arm[arm][s]["best_val_macro_f1"] for s in SEEDS]),
            "val_nll": mean_sd([by_arm[arm][s]["best_val_nll"] for s in SEEDS]),
            "val_brier": mean_sd([by_arm[arm][s]["best_val_brier"] for s in SEEDS]),
            "moderate_recall_n10": mean_sd([by_arm[arm][s]["best_per_class_recall"]["Moderate_Demented"] for s in SEEDS]),
        }
        for arm in ("ctrl_valloss", "armA_adamw_cosine", "armB_ls005")
    }

    promo_a = evaluate_promotion("armA_adamw_cosine", by_arm["armA_adamw_cosine"], by_arm["ctrl_valloss"])
    promo_b = evaluate_promotion("armB_ls005", by_arm["armB_ls005"], by_arm["ctrl_valloss"])
    winners = [k for k, p in [("armA_adamw_cosine", promo_a), ("armB_ls005", promo_b)] if p["promoted"]]
    frozen_single_arm = max(winners, key=lambda a: aggregates[a]["val_macro_f1"]["mean"]) if winners else "ctrl_valloss"

    best_single_manifest = max(by_arm[frozen_single_arm].values(), key=lambda m: m["best_val_macro_f1"])
    ensemble_eval = evaluate_seed_ensemble(frozen_single_arm, best_single_manifest)

    payload = {
        "stage": "Stage 15 — Tiny Predeclared Optimization & Seed-Ensemble Evaluation",
        "test_partition_loaded": False,
        "epoch_selection_criterion": "min_val_loss",
        "aggregates": aggregates,
        "single_model_promotion": {
            "armA_adamw_cosine": promo_a,
            "armB_ls005": promo_b,
            "frozen_selected_arm": frozen_single_arm,
            "single_model_promoted_over_control": len(winners) > 0,
        },
        "ensemble_evaluation": ensemble_eval,
    }
    (OUT_ROOT / "stage15_comparison_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
