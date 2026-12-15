"""Stage 18: Single-pass evaluation of the frozen Stage 15 armA_adamw_cosine 3-seed ensemble
on the previously consulted internal test split.

Strictly enforces Stage 17 protocol verification before reading any test pixels,
uses immutable output creation, zero training, zero TTA/calibration/threshold tuning,
and zero model selection.
"""

from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import PIL
from PIL import Image
from scipy import stats
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = (
    REPO_ROOT
    / "results"
    / "continuation"
    / "stage17_ensemble_freeze_2026-12-07"
    / "stage18_test_protocol.json"
)
SPLITS_CSV = REPO_ROOT / "Dataset" / "splits" / "splits.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    half = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return float(max(0.0, (center - half) / denom)), float(min(1.0, (center + half) / denom))


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 4) -> float:
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


class FrozenTestMRIDataset(Dataset):
    """Loads verified split=='test' slices once through the frozen deterministic Stage 15 transform."""

    def __init__(self, test_df: pd.DataFrame):
        if list(test_df["split"].unique()) != ["test"]:
            raise RuntimeError("FrozenTestMRIDataset only accepts split=='test' rows.")

        self.records = []
        for _, row in test_df.iterrows():
            rel_path = str(row["image_path"])
            full_path = REPO_ROOT / rel_path
            raw_gray = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
            if raw_gray is None:
                raise RuntimeError(f"Evaluation failure: missing or unreadable test image: {rel_path}")
            self.records.append((raw_gray, int(row["label"]), rel_path, int(row["manifest_row_id"])))

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        raw_gray, label, rel_path, manifest_row_id = self.records[idx]
        rgb = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img)
        return tensor, label, rel_path, manifest_row_id


def verify_protocol_and_manifest() -> tuple[dict, pd.DataFrame, dict]:
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen Stage 17 protocol: {PROTOCOL_PATH}")

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))

    required_top_keys = {
        "protocol_version",
        "result_directory",
        "governance",
        "split_manifest",
        "class_order",
        "class_index_mapping",
        "model_contract",
        "ensemble_checkpoints",
        "ensemble_method",
        "deterministic_evaluation_transform",
        "metric_definitions",
    }
    missing_keys = sorted(required_top_keys - set(protocol.keys()))
    if missing_keys:
        raise RuntimeError(f"Stage 17 protocol incomplete; missing keys: {missing_keys}")

    gov = protocol["governance"]
    if gov.get("previously_consulted_internal_test") is not True or gov.get("governance_flag") != "previously_consulted_internal_test=true":
        raise RuntimeError("Protocol governance flag previously_consulted_internal_test=true missing/false.")

    ens_cfg = protocol["ensemble_method"]
    if ens_cfg.get("name") != "mean of softmax probabilities":
        raise RuntimeError(f"Unexpected ensemble method: {ens_cfg.get('name')}")
    if (
        ens_cfg.get("logit_averaging_allowed") is not False
        or ens_cfg.get("majority_voting_allowed") is not False
        or ens_cfg.get("test_time_augmentation") is not False
        or ens_cfg.get("threshold_tuning") is not False
    ):
        raise RuntimeError("Protocol forbids TTA/threshold tuning/logit/majority overrides.")

    ckpts = protocol["ensemble_checkpoints"]
    if len(ckpts) != 3 or [int(c["seed"]) for c in ckpts] != [17, 42, 2026]:
        raise RuntimeError("Protocol must specify exact seeds [17, 42, 2026].")
    for c in ckpts:
        if not str(c.get("run_id", "")).startswith("armA_adamw_cosine_seed"):
            raise RuntimeError(f"Unexpected candidate run_id in protocol: {c.get('run_id')}")

    out_dir = REPO_ROOT / protocol["result_directory"]
    if out_dir.exists():
        raise RuntimeError(f"Immutable Stage 18 output directory already exists: {out_dir}")

    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(f"Missing split manifest: {SPLITS_CSV}")
    actual_splits_sha = sha256_file(SPLITS_CSV)
    expected_splits_sha = str(protocol["split_manifest"]["sha256"]).lower()
    if actual_splits_sha != expected_splits_sha:
        raise RuntimeError(f"splits.csv SHA-256 mismatch: {actual_splits_sha} != {expected_splits_sha}")

    ckpt_checks = []
    for c in ckpts:
        ckpt_path = REPO_ROOT / c["checkpoint_path"]
        manifest_path = REPO_ROOT / c["run_manifest_path"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Run manifest missing: {manifest_path}")
        actual_ckpt_sha = sha256_file(ckpt_path)
        expected_ckpt_sha = str(c["checkpoint_sha256"]).lower()
        if actual_ckpt_sha != expected_ckpt_sha:
            raise RuntimeError(f"Checkpoint hash mismatch for seed {c['seed']}: {actual_ckpt_sha} != {expected_ckpt_sha}")
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(run_manifest.get("best_checkpoint_sha256", "")).lower() != actual_ckpt_sha:
            raise RuntimeError(f"Seed {c['seed']} run_manifest hash mismatch against protocol.")
        ckpt_checks.append({
            "seed": int(c["seed"]),
            "run_id": c["run_id"],
            "checkpoint_path": c["checkpoint_path"],
            "checkpoint_sha256": actual_ckpt_sha,
            "sha256_verified": True,
        })

    # Read manifest rows and verify test path list strictly before any pixel read
    df = pd.read_csv(SPLITS_CSV)
    df["manifest_row_id"] = df.index.astype(int)
    if set(df["split"].unique()) != {"train", "validation", "test"}:
        raise RuntimeError(f"Unexpected split values: {df['split'].unique().tolist()}")

    test_df = df[df["split"] == "test"].copy()
    non_test_df = df[df["split"] != "test"].copy()

    expected_test_n = int(protocol["split_manifest"]["expected_test_row_count"])
    if len(test_df) != expected_test_n:
        raise RuntimeError(f"Test row count mismatch: {len(test_df)} != {expected_test_n}")

    expected_class_counts = protocol["split_manifest"]["expected_test_per_class_counts_manifest"]
    idx_map = {int(k): v for k, v in protocol["class_index_mapping"].items()}
    actual_class_counts = {}
    for label_idx in range(4):
        cname = idx_map[label_idx]
        sub = test_df[test_df["label"] == label_idx]
        cnt = int(len(sub))
        actual_class_counts[cname] = cnt
        if cnt != int(expected_class_counts[cname]):
            raise RuntimeError(f"Class {cname} test count mismatch: {cnt} != {expected_class_counts[cname]}")
        if sub["class_name"].unique().tolist() != [cname]:
            raise RuntimeError(f"Class label name mismatch for label={label_idx}: {sub['class_name'].unique().tolist()}")

    test_paths = [str(p) for p in test_df["image_path"].tolist()]
    non_test_paths = set(str(p) for p in non_test_df["image_path"].tolist())
    if len(set(test_paths)) != len(test_paths):
        raise RuntimeError("Duplicate paths found inside split=='test'.")
    overlap = set(test_paths) & non_test_paths
    if overlap:
        raise RuntimeError(f"Path overlap between test and train/validation: {len(overlap)}")

    missing_files = [p for p in test_paths if not (REPO_ROOT / p).is_file()]
    if missing_files:
        raise RuntimeError(f"Missing {len(missing_files)} test image files on disk (first={missing_files[0]}).")

    test_path_list_sha256 = hashlib.sha256("\n".join(test_paths).encode("utf-8")).hexdigest().lower()

    precheck_results = {
        "protocol_path": str(PROTOCOL_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "splits_manifest_sha256": actual_splits_sha,
        "checkpoint_verifications": ckpt_checks,
        "test_row_count_verified": int(len(test_df)),
        "test_class_counts_verified": actual_class_counts,
        "all_test_paths_unique": True,
        "all_test_paths_exist_on_disk": True,
        "zero_train_or_val_overlap": True,
        "test_path_list_sha256": test_path_list_sha256,
    }
    return protocol, test_df, precheck_results


def load_frozen_models(protocol: dict, device: torch.device) -> dict[int, nn.Module]:
    loaded = {}
    for c in protocol["ensemble_checkpoints"]:
        seed = int(c["seed"])
        ckpt_path = REPO_ROOT / c["checkpoint_path"]
        model = models.resnet18(weights=None)
        if int(model.fc.in_features) != 512:
            raise RuntimeError(f"Unexpected ResNet-18 fc.in_features: {model.fc.in_features}")
        model.fc = nn.Linear(model.fc.in_features, 4)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if list(state_dict["fc.weight"].shape) != [4, 512] or list(state_dict["fc.bias"].shape) != [4]:
            raise RuntimeError(f"Unexpected head shapes in seed {seed} state_dict.")
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        loaded[seed] = model.to(device)
    return loaded


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    protocol, test_df, prechecks = verify_protocol_and_manifest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = load_frozen_models(protocol, device)

    test_ds = FrozenTestMRIDataset(test_df)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    expected_paths = [str(p) for p in test_df["image_path"].tolist()]
    expected_row_ids = [int(x) for x in test_df["manifest_row_id"].tolist()]
    expected_labels = [int(x) for x in test_df["label"].tolist()]

    seen_paths, seen_row_ids, seen_labels = [], [], []
    probs_by_seed = {17: [], 42: [], 2026: []}

    with torch.no_grad():
        for imgs, lbls, paths, row_ids in test_loader:
            imgs_dev = imgs.to(device)
            for seed, model in loaded_models.items():
                logits = model(imgs_dev)
                probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
                if not np.all(np.isfinite(probs)) or probs.shape[1] != 4:
                    raise RuntimeError(f"Non-finite or malformed probabilities from seed {seed}.")
                probs_by_seed[seed].append(probs)
            seen_paths.extend(str(p) for p in paths)
            seen_row_ids.extend(int(r) for r in row_ids)
            seen_labels.extend(int(y) for y in lbls)

    if seen_paths != expected_paths or seen_row_ids != expected_row_ids or seen_labels != expected_labels:
        raise RuntimeError("Loaded test sequence does not exactly match manifest order/labels.")

    seed_prob_arrays = {seed: np.vstack(chunks) for seed, chunks in probs_by_seed.items()}
    mean_probs = (seed_prob_arrays[17] + seed_prob_arrays[42] + seed_prob_arrays[2026]) / 3.0
    if mean_probs.shape != (len(expected_labels), 4) or not np.all(np.isfinite(mean_probs)):
        raise RuntimeError("Invalid ensemble probability tensor shape or non-finite values.")

    y_true = np.asarray(expected_labels, dtype=np.int64)
    y_pred = mean_probs.argmax(axis=1).astype(np.int64)

    n_total = int(len(y_true))
    n_correct = int(np.sum(y_pred == y_true))
    n_errors = int(n_total - n_correct)
    overall_acc = float(n_correct / n_total)
    wilson_low, wilson_high = wilson_ci(n_correct, n_total, confidence=0.95)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="weighted", zero_division=0))
    uncal_nll = float(log_loss(y_true, np.clip(mean_probs, 1e-12, 1.0), labels=[0, 1, 2, 3]))
    uncal_brier = multiclass_brier(y_true, mean_probs, num_classes=4)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    precs = precision_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
    recs = recall_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0).tolist()

    idx_to_manifest = {int(k): v for k, v in protocol["class_index_mapping"].items()}
    display_names = list(protocol["class_order"])
    per_class = {}
    for i in range(4):
        actual_sup = int(cm[i, :].sum())
        pred_sup = int(cm[:, i].sum())
        tp = int(cm[i, i])
        per_class[idx_to_manifest[i]] = {
            "display_name": display_names[i],
            "tp_count": tp,
            "actual_support": actual_sup,
            "predicted_support": pred_sup,
            "precision_ratio": f"{tp}/{pred_sup}",
            "precision": float(precs[i]),
            "recall_ratio": f"{tp}/{actual_sup}",
            "recall": float(recs[i]),
            "f1": float(f1s[i]),
        }

    # Log secondary per-seed test counts strictly for completeness without seed selection
    seed_transparency_counts = {}
    for s in (17, 42, 2026):
        s_pred = seed_prob_arrays[s].argmax(axis=1)
        s_corr = int(np.sum(s_pred == y_true))
        seed_transparency_counts[str(s)] = {
            "correct_count": s_corr,
            "total_count": n_total,
            "accuracy": float(s_corr / n_total),
            "moderate_recall_tp_over_9": f"{int(np.sum((y_true == 1) & (s_pred == 1)))}/9",
        }

    out_dir = REPO_ROOT / protocol["result_directory"]
    out_dir.mkdir(parents=True, exist_ok=False)

    preds_df = pd.DataFrame({
        "manifest_row_id": expected_row_ids,
        "image_path": expected_paths,
        "actual": y_true,
        "actual_label": [display_names[int(i)] for i in y_true],
        "predicted": y_pred,
        "predicted_label": [display_names[int(i)] for i in y_pred],
        "correct": (y_pred == y_true),
        "prob_mild": mean_probs[:, 0],
        "prob_moderate": mean_probs[:, 1],
        "prob_non": mean_probs[:, 2],
        "prob_verymild": mean_probs[:, 3],
    })
    preds_csv_path = out_dir / "test_predictions.csv"
    preds_df.to_csv(preds_csv_path, index=False)
    preds_csv_sha256 = sha256_file(preds_csv_path)

    run_manifest = {
        "stage": "Stage 18 — Frozen Stage 15 Ensemble One-Time Internal Test Evaluation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_partition_loaded": True,
        "training_performed": False,
        "model_selection_performed": False,
        "previously_consulted_internal_test": True,
        "independent_confirmation": False,
        "calibrated": False,
        "no_seed_selection_or_comparison_performed": True,
        "interpretation_label": "previously consulted internal test-set performance (image-level slices; not untouched, external, clinical, or patient-level accuracy)",
        "prechecks": prechecks,
        "transform_contract": protocol["deterministic_evaluation_transform"],
        "ensemble_method": protocol["ensemble_method"],
        "class_order": display_names,
        "class_index_mapping": protocol["class_index_mapping"],
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "opencv": cv2.__version__,
            "pillow": getattr(PIL, "__version__", "unknown"),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "None",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
        "metrics": {
            "total_count": n_total,
            "correct_count": n_correct,
            "error_count": n_errors,
            "accuracy_ratio": f"{n_correct}/{n_total}",
            "accuracy": overall_acc,
            "wilson_95_ci": [wilson_low, wilson_high],
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "uncalibrated_nll": uncal_nll,
            "uncalibrated_brier": uncal_brier,
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        },
        "secondary_frozen_seed_logs_no_selection": seed_transparency_counts,
        "artifacts": {
            "test_predictions_csv": str(preds_csv_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "test_predictions_csv_sha256": preds_csv_sha256,
        },
    }

    manifest_out_path = out_dir / "run_manifest.json"
    manifest_out_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    print(json.dumps(run_manifest, indent=2))


if __name__ == "__main__":
    main()
