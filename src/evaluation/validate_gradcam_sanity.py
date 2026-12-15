"""Stage 08 read-only Grad-CAM pipeline audit, 4-class paired comparison, and Adebayo sanity checks."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from src.explainability.gradcam import GradCAM
from src.inference.input_pipeline import CLASS_NAMES, raw_image_to_tensor
from src.models.resnet import create_model

ROOT = Path(__file__).resolve().parents[2]
SPLIT_CSV = ROOT / "Dataset" / "splits" / "splits.csv"
EXPECTED_SPLIT_SHA = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"
SELECTED_CKPT = ROOT / "checkpoints" / "resnet18_frozen_winner.pth"
SELECTED_VAL_CSV = ROOT / "results" / "experiments" / "raw_rot5_seed17" / "val_predictions.csv"

# Fixed, predeclared 8-image validation list spanning all 4 classes + both correct & incorrect outcomes
FIXED_SAMPLES = [
    ("VAL_MOD_OK_1", "Dataset/Moderate_Demented/moderate_26.jpg", "both_correct"),
    ("VAL_MILD_OK_1", "Dataset/Mild_Demented/mild_102.jpg", "both_correct"),
    ("VAL_NON_OK_1", "Dataset/Non_Demented/non_1006.jpg", "both_correct"),
    ("VAL_VM_OK_1", "Dataset/Very_Mild_Demented/verymild_1009.jpg", "both_correct"),
    ("VAL_MILD_DIFF", "Dataset/Mild_Demented/mild_188.jpg", "selected_correct / ref_wrong"),
    ("VAL_VM_DIFF", "Dataset/Very_Mild_Demented/verymild_1014.jpg", "selected_correct / ref_wrong"),
    ("VAL_VM_ERR", "Dataset/Very_Mild_Demented/verymild_100.jpg", "selected_wrong / ref_correct"),
    ("VAL_NON_ERR", "Dataset/Non_Demented/non_712.jpg", "both_wrong"),
]


def _sim(a: np.ndarray, b: np.ndarray) -> dict:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    pr = float(pearsonr(af, bf).statistic) if (np.std(af) > 1e-12 and np.std(bf) > 1e-12) else float("nan")
    sr = float(spearmanr(af, bf).statistic) if (np.std(af) > 1e-12 and np.std(bf) > 1e-12) else float("nan")
    mae = float(np.mean(np.abs(af - bf)))
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / denom) if denom > 1e-12 else 0.0
    return {"pearson_r": round(pr, 4), "spearman_rho": round(sr, 4), "mae": round(mae, 4), "cosine": round(cos, 4)}


def _overlay(rgb: np.ndarray, heat: np.ndarray) -> np.ndarray:
    cmap_bgr = cv2.applyColorMap(np.uint8(np.clip(heat, 0.0, 1.0) * 255), cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 0.6, cmap_rgb, 0.4, 0)


def _reset_module_weights(module: torch.nn.Module):
    for m in module.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            m.reset_parameters()
        elif isinstance(m, torch.nn.BatchNorm2d):
            m.reset_parameters()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-checkpoint", required=True, help="Path to raw_no_aug_seed17 best_model.pth")
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "continuation" / "stage08_gradcam_validation_2026-12-07"))
    args = parser.parse_args()

    split_sha = hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest()
    assert split_sha == EXPECTED_SPLIT_SHA, f"Split hash mismatch: {split_sha}"
    splits = pd.read_csv(SPLIT_CSV)
    val_paths = set(splits.loc[splits["split"] == "validation", "image_path"])

    sel_sha = hashlib.sha256(SELECTED_CKPT.read_bytes()).hexdigest()
    ref_ckpt_path = Path(args.ref_checkpoint).resolve()
    ref_sha = hashlib.sha256(ref_ckpt_path.read_bytes()).hexdigest()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sel_model = create_model(num_classes=4, pretrained=False)
    sel_model.load_state_dict(torch.load(SELECTED_CKPT, map_location="cpu", weights_only=True))
    sel_model = sel_model.to(device).eval()
    sel_cam = GradCAM(sel_model, sel_model.layer4[-1])

    ref_model = create_model(num_classes=4, pretrained=False)
    ref_model.load_state_dict(torch.load(ref_ckpt_path, map_location="cpu", weights_only=True))
    ref_model = ref_model.to(device).eval()
    ref_cam = GradCAM(ref_model, ref_model.layer4[-1])

    # Adebayo Check Model A: cascade top block randomization (layer4 + fc)
    torch.manual_seed(777)
    top_rand_model = copy.deepcopy(sel_model).to("cpu")
    _reset_module_weights(top_rand_model.layer4)
    _reset_module_weights(top_rand_model.fc)
    top_rand_model = top_rand_model.to(device).eval()
    top_rand_cam = GradCAM(top_rand_model, top_rand_model.layer4[-1])

    # Adebayo Check Model B: full network randomization (untrained random ResNet-18)
    torch.manual_seed(999)
    full_rand_model = create_model(num_classes=4, pretrained=False)
    _reset_module_weights(full_rand_model)
    full_rand_model = full_rand_model.to(device).eval()
    full_rand_cam = GradCAM(full_rand_model, full_rand_model.layer4[-1])

    val_df = pd.read_csv(SELECTED_VAL_CSV).set_index("image_path")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(FIXED_SAMPLES), 6, figsize=(19, 3.0 * len(FIXED_SAMPLES)))
    col_titles = [
        "Raw Input (224x224)",
        "No-Aug Seed 17 (Pred)",
        "Selected ±5° Seed 17 (Pred)",
        "Selected Alt Target (True / 2nd)",
        "Top-Block Rand (layer4+fc)",
        "Full-Model Rand (all layers)",
    ]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=10, fontweight="bold")

    records = []
    sel_maps_for_cross = []

    for i, (sample_id, rel_path, expected_cat) in enumerate(FIXED_SAMPLES):
        assert rel_path in val_paths, f"Sample {rel_path} is NOT in validation split!"
        true_idx = int(splits.loc[splits["image_path"] == rel_path, "label"].iloc[0])
        true_name = CLASS_NAMES[true_idx]

        gray = cv2.imread(str(ROOT / rel_path), cv2.IMREAD_GRAYSCALE)
        tensor, rgb = raw_image_to_tensor(gray)
        batch = tensor.unsqueeze(0).to(device)

        # Generate maps explicitly documenting target class
        ref_map, ref_logits = ref_cam.generate(batch, target_class=None)
        ref_pred_idx = int(ref_logits.argmax(dim=1).item())

        sel_map, sel_logits = sel_cam.generate(batch, target_class=None)
        sel_pred_idx = int(sel_logits.argmax(dim=1).item())
        sel_probs = torch.softmax(sel_logits, dim=1)[0].detach().cpu().numpy()

        # Verify prediction matches archived seed-17 val_predictions row
        archived_pred_idx = int(val_df.loc[rel_path, "predicted"])
        assert sel_pred_idx == archived_pred_idx, f"Mismatch vs archived prediction on {sample_id}"

        # Alt target: true_idx if misclassified, else runner-up class index
        if sel_pred_idx != true_idx:
            alt_idx = true_idx
            alt_role = "True"
        else:
            order = np.argsort(-sel_probs)
            alt_idx = int(order[1])
            alt_role = "2nd"
        alt_map, _ = sel_cam.generate(batch, target_class=alt_idx)

        # Adebayo checks evaluated using SAME input & SAME target_class=sel_pred_idx (plus recording rand model's own argmax)
        top_rand_map, top_rand_logits = top_rand_cam.generate(batch, target_class=sel_pred_idx)
        full_rand_map, full_rand_logits = full_rand_cam.generate(batch, target_class=sel_pred_idx)
        top_rand_pred = CLASS_NAMES[int(top_rand_logits.argmax(dim=1).item())]
        full_rand_pred = CLASS_NAMES[int(full_rand_logits.argmax(dim=1).item())]

        # Confirm zero hooks remain
        hooks_after = (
            len(sel_cam.target_layer._forward_hooks)
            + len(ref_cam.target_layer._forward_hooks)
            + len(top_rand_cam.target_layer._forward_hooks)
            + len(full_rand_cam.target_layer._forward_hooks)
        )
        assert hooks_after == 0, f"Hook leak detected: {hooks_after}"

        map_ok = bool(np.isfinite(sel_map).all() and sel_map.max() > 0.0 and sel_map.shape == (224, 224))
        sim_ref = _sim(sel_map, ref_map)
        sim_alt = _sim(sel_map, alt_map)
        sim_top_rand = _sim(sel_map, top_rand_map)
        sim_full_rand = _sim(sel_map, full_rand_map)
        sel_maps_for_cross.append((sample_id, sel_map))

        panels = [
            rgb,
            _overlay(rgb, ref_map),
            _overlay(rgb, sel_map),
            _overlay(rgb, alt_map),
            _overlay(rgb, top_rand_map),
            _overlay(rgb, full_rand_map),
        ]
        sublabels = [
            f"{sample_id}\nTrue: {true_name}",
            f"Pred: {CLASS_NAMES[ref_pred_idx]}",
            f"Pred: {CLASS_NAMES[sel_pred_idx]} ({sel_probs[sel_pred_idx]:.1%})",
            f"{alt_role}: {CLASS_NAMES[alt_idx]} (r={sim_alt['pearson_r']})",
            f"r={sim_top_rand['pearson_r']} | rho={sim_top_rand['spearman_rho']}",
            f"r={sim_full_rand['pearson_r']} | rho={sim_full_rand['spearman_rho']}",
        ]
        for j, (pan, lbl) in enumerate(zip(panels, sublabels)):
            axes[i, j].imshow(pan)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            axes[i, j].set_xlabel(lbl, fontsize=8)
        axes[i, 0].set_ylabel(expected_cat, fontsize=8, fontweight="bold")

        records.append({
            "sample_id": sample_id,
            "image_path": rel_path,
            "category": expected_cat,
            "true_class": true_name,
            "ref_predicted": CLASS_NAMES[ref_pred_idx],
            "selected_predicted": CLASS_NAMES[sel_pred_idx],
            "selected_uncalibrated_softmax": round(float(sel_probs[sel_pred_idx]), 4),
            "target_primary_map": CLASS_NAMES[sel_pred_idx],
            "target_alt_map": f"{alt_role}:{CLASS_NAMES[alt_idx]}",
            "top_rand_own_pred": top_rand_pred,
            "full_rand_own_pred": full_rand_pred,
            "layer": "layer4[-1]",
            "selected_ckpt_sha256": sel_sha,
            "ref_ckpt_sha256": ref_sha,
            "hooks_remaining": hooks_after,
            "map_status": "valid_finite_non_trivial" if map_ok else "FAILED",
            "sim_vs_no_aug": sim_ref,
            "sim_vs_alt_target": sim_alt,
            "sim_vs_top_block_rand": sim_top_rand,
            "sim_vs_full_rand": sim_full_rand,
        })

    # Compute cross-input pairwise similarity across the 8 selected maps to verify input dependence
    cross_pairs = []
    for a in range(len(sel_maps_for_cross)):
        for b in range(a + 1, len(sel_maps_for_cross)):
            s = _sim(sel_maps_for_cross[a][1], sel_maps_for_cross[b][1])
            cross_pairs.append({"pair": f"{sel_maps_for_cross[a][0]} vs {sel_maps_for_cross[b][0]}", **s})

    fig.tight_layout()
    panel_path = out_dir / "gradcam_sanity_panel.png"
    fig.savefig(panel_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "split": "validation_only (0 test images loaded)",
        "split_sha256": split_sha,
        "selected_checkpoint": str(SELECTED_CKPT.relative_to(ROOT)),
        "selected_ckpt_sha256": sel_sha,
        "ref_checkpoint": str(ref_ckpt_path),
        "ref_ckpt_sha256": ref_sha,
        "target_layer": "layer4[-1]",
        "deterministic_input": "cv2 IMREAD_GRAYSCALE -> GRAY2RGB -> PIL Resize((224,224)) bilinear -> ToTensor -> ImageNet norm",
        "map_normalization_scaling": "ReLU -> bilinear 224x224 -> min-max (cam-min)/(max+1e-8) -> COLORMAP_JET -> 0.6*img + 0.4*heat",
        "localization_accuracy": "NOT MEASURABLE (no independent radiologist masks or ROI annotations exist)",
        "records": records,
        "aggregate_adebayo_checks": {
            "mean_r_vs_top_block_rand": round(float(np.mean([r["sim_vs_top_block_rand"]["pearson_r"] for r in records])), 4),
            "mean_rho_vs_top_block_rand": round(float(np.mean([r["sim_vs_top_block_rand"]["spearman_rho"] for r in records])), 4),
            "mean_r_vs_full_rand": round(float(np.mean([r["sim_vs_full_rand"]["pearson_r"] for r in records])), 4),
            "mean_rho_vs_full_rand": round(float(np.mean([r["sim_vs_full_rand"]["spearman_rho"] for r in records])), 4),
            "mean_r_vs_alt_target": round(float(np.mean([r["sim_vs_alt_target"]["pearson_r"] for r in records])), 4),
            "mean_r_cross_input_pairs": round(float(np.mean([p["pearson_r"] for p in cross_pairs])), 4),
        },
        "cross_input_pairs_sample": cross_pairs[:6],
    }
    (out_dir / "gradcam_sanity_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([
        {
            "sample_id": r["sample_id"],
            "image_path": r["image_path"],
            "category": r["category"],
            "true_class": r["true_class"],
            "ref_pred": r["ref_predicted"],
            "sel_pred": r["selected_predicted"],
            "sel_softmax": r["selected_uncalibrated_softmax"],
            "target_primary": r["target_primary_map"],
            "target_alt": r["target_alt_map"],
            "r_vs_no_aug": r["sim_vs_no_aug"]["pearson_r"],
            "r_vs_alt_target": r["sim_vs_alt_target"]["pearson_r"],
            "r_vs_top_rand": r["sim_vs_top_block_rand"]["pearson_r"],
            "rho_vs_top_rand": r["sim_vs_top_block_rand"]["spearman_rho"],
            "r_vs_full_rand": r["sim_vs_full_rand"]["pearson_r"],
            "rho_vs_full_rand": r["sim_vs_full_rand"]["spearman_rho"],
            "map_status": r["map_status"],
        }
        for r in records
    ]).to_csv(out_dir / "gradcam_sanity_table.csv", index=False)

    print(json.dumps(summary["aggregate_adebayo_checks"], indent=2))
    print("Saved panel:", panel_path)


if __name__ == "__main__":
    main()
