"""Verify that the isolated Stage 20 app engine reproduces Stage 15 validation ensemble (956/960)."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
os.environ["BRAINX_RUNS_DIR"] = str(Path(tempfile.mkdtemp(prefix="brainx_stage20_verify_")))

from src.inference.input_pipeline import decode_grayscale, raw_image_to_tensor  # noqa: E402
from src.inference.pipeline import EXPECTED_CHECKPOINT_HASHES, MRIAnalysisEngine  # noqa: E402


def main():
    splits = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    val_df = splits[splits["split"] == "validation"].copy()
    ens_csv = pd.read_csv(
        ROOT / "results" / "continuation" / "stage15_opt_ensemble_2026-12-07"
        / "armA_adamw_cosine_seed_ensemble_val_predictions.csv"
    )
    assert len(val_df) == 960 and len(ens_csv) == 960
    assert list(val_df["image_path"]) == list(ens_csv["image_path"])

    engine = MRIAnalysisEngine()
    assert engine.ensemble_loaded is True
    assert engine.verified_checkpoint_hashes == EXPECTED_CHECKPOINT_HASHES

    prob_cols = ["prob_mild", "prob_moderate", "prob_non", "prob_verymild"]
    archived_probs = ens_csv[prob_cols].to_numpy(dtype=np.float64)
    archived_preds = ens_csv["predicted"].to_numpy(dtype=np.int64)
    actuals = ens_csv["actual"].to_numpy(dtype=np.int64)

    live_probs = []
    live_preds = []
    for rel_path in val_df["image_path"]:
        img_bytes = (ROOT / rel_path).read_bytes()
        gray = decode_grayscale(img_bytes)
        tensor, _ = raw_image_to_tensor(gray)
        out = engine._run_verified_ensemble(tensor.unsqueeze(0).to(engine.device))
        live_probs.append(out["mean_probs"])
        live_preds.append(out["pred_idx"])

    live_probs_np = np.vstack(live_probs)
    live_preds_np = np.asarray(live_preds, dtype=np.int64)

    max_abs_diff = float(np.max(np.abs(live_probs_np - archived_probs)))
    mean_abs_diff = float(np.mean(np.abs(live_probs_np - archived_probs)))
    mismatches = int(np.sum(live_preds_np != archived_preds))
    correct_count = int(np.sum(live_preds_np == actuals))

    result = {
        "rows_checked": int(len(val_df)),
        "correct_count": correct_count,
        "validation_accuracy": float(correct_count / len(val_df)),
        "pred_mismatches_vs_stage15_ensemble_csv": mismatches,
        "max_prob_abs_diff": max_abs_diff,
        "mean_prob_abs_diff": mean_abs_diff,
        "verified_checkpoint_hashes": engine.verified_checkpoint_hashes,
        "matched": bool(mismatches == 0 and correct_count == 956 and max_abs_diff < 0.005),
    }
    print(json.dumps(result, indent=2))
    if not result["matched"]:
        raise RuntimeError(f"Stage 20 validation ensemble parity failed: {result}")


if __name__ == "__main__":
    main()
