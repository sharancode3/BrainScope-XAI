"""Paired exploratory Grad-CAM panel on unaugmented validation images."""

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.explainability.gradcam import GradCAM
from src.inference.input_pipeline import CLASS_NAMES, raw_image_to_tensor
from src.inference.pipeline import selected_config
from src.models.resnet import create_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "continuation" / "gradcam_comparison"
SPLIT_SHA256 = "d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab"


def load_model(path, device):
    model = create_model(num_classes=4, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model = model.to(device).eval()
    return model, GradCAM(model, model.layer4[-1])


def main():
    cfg = selected_config()
    seed = cfg["seed"]
    selected_run = (ROOT / "results" / "experiments" / f"raw_rot5_seed{seed}") if cfg["imbalance_strategy"] == "imb_class_weighted" else (
        ROOT / "results" / "continuation" / "raw_rot5_imbalance" / f"raw_rot5_{cfg['imbalance_strategy']}_seed{seed}"
    )
    reference_run = ROOT / "results" / "continuation" / "gradcam_reference" / f"gradcam_raw_no_aug_seed{seed}"
    selected_data = pd.read_csv(selected_run / "val_predictions.csv")
    reference_data = pd.read_csv(reference_run / "val_predictions.csv")
    for folder in (selected_run, reference_run):
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["splits_manifest_sha256"].lower() != SPLIT_SHA256:
            raise RuntimeError(f"Wrong split: {folder}")

    joined = selected_data.merge(reference_data[["image_path", "actual", "predicted"]], on="image_path", suffixes=("_selected", "_reference"), validate="one_to_one")
    if len(joined) != 960 or not (joined.actual_selected == joined.actual_reference).all():
        raise RuntimeError("Selected and reference predictions do not cover the same validation images")
    selected_ok = joined.predicted_selected == joined.actual_selected
    reference_ok = joined.predicted_reference == joined.actual_selected
    categories = {
        "both correct": joined[selected_ok & reference_ok],
        "selected correct / reference wrong": joined[selected_ok & ~reference_ok],
        "selected wrong / reference correct": joined[~selected_ok & reference_ok],
        "both wrong": joined[~selected_ok & ~reference_ok],
    }
    cases = pd.concat([group.sort_values("image_path").head(2).assign(category=name)
                       for name, group in categories.items() if not group.empty], ignore_index=True)
    if cases.empty:
        raise RuntimeError("No paired validation cases")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_model, selected_cam = load_model(cfg["path"], device)
    reference_model, reference_cam = load_model(reference_run / "checkpoints" / "best_model.pth", device)
    fig, axes = plt.subplots(len(cases), 5, figsize=(15, 3 * len(cases)), squeeze=False)
    rows = []
    for i, row in cases.iterrows():
        gray = cv2.imread(str(ROOT / row.image_path), cv2.IMREAD_GRAYSCALE)
        tensor, image = raw_image_to_tensor(gray)
        batch = tensor.unsqueeze(0).to(device)
        reference_heat, reference_logits = reference_cam.generate(batch)
        selected_heat, selected_logits = selected_cam.generate(batch)
        heat_ref_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(reference_heat * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        heat_sel_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(selected_heat * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        panels = [image, heat_ref_rgb, cv2.addWeighted(image, 0.6, heat_ref_rgb, 0.4, 0),
                  heat_sel_rgb, cv2.addWeighted(image, 0.6, heat_sel_rgb, 0.4, 0)]
        for j, panel in enumerate(panels):
            axes[i, j].imshow(panel)
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(f"{row.category}\nTrue: {CLASS_NAMES[row.actual_selected]}", fontsize=9)
        rows.append({
            "image_path": row.image_path,
            "category": row.category,
            "actual": CLASS_NAMES[row.actual_selected],
            "reference_predicted": CLASS_NAMES[row.predicted_reference],
            "selected_predicted": CLASS_NAMES[row.predicted_selected],
            "reference_panel_predicted": CLASS_NAMES[int(reference_logits.argmax(dim=1).item())],
            "selected_panel_predicted": CLASS_NAMES[int(selected_logits.argmax(dim=1).item())],
        })
    for ax, label in zip(axes[0], ["Raw image", "No augmentation CAM", "No augmentation overlay", "±5° CAM", "±5° overlay"]):
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    output_dir = OUT / f"{cfg['imbalance_strategy']}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=False)
    fig.savefig(output_dir / "paired_validation_gradcam.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output_dir / "paired_validation_cases.csv", index=False)
    (output_dir / "interpretation.md").write_text(
        "# Paired validation Grad-CAM review\n\n"
        f"Selected checkpoint: `{cfg['checkpoint']}`. Reference: `{reference_run.relative_to(ROOT)}`. "
        "Both models received the same unaugmented validation images and deterministic input transform.\n\n"
        "The panel includes available correct and incorrect prediction categories. Grad-CAM appearance is exploratory "
        "and does not establish anatomical or clinical validity. No test images were used.\n",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} paired validation cases to {output_dir}")


if __name__ == "__main__":
    main()
