"""Check whether archived CLAHE clip limits produce distinct JPEG inputs."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "continuation" / "clahe_distinctness_train_validation.json"


def main():
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    selected = manifest[manifest.split.isin(("train", "validation"))]
    processors = {clip: cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)) for clip in (1.5, 2.0, 2.5)}
    pairs = ((1.5, 2.0), (2.0, 2.5))
    differing_images = {f"{a}_vs_{b}": 0 for a, b in pairs}
    total_differing_pixels = {f"{a}_vs_{b}": 0 for a, b in pairs}
    for path in selected.image_path:
        gray = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        outputs = {clip: processor.apply(gray) for clip, processor in processors.items()}
        for a, b in pairs:
            changed = int(np.count_nonzero(outputs[a] != outputs[b]))
            differing_images[f"{a}_vs_{b}"] += changed > 0
            total_differing_pixels[f"{a}_vs_{b}"] += changed
    result = {"splits": ["train", "validation"], "images": len(selected),
              "differing_images": differing_images, "total_differing_pixels": total_differing_pixels}
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
