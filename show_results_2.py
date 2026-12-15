"""Structured terminal summary of BRAINSCOPE-XAI's frozen ensemble model & final results."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
SPLITS_CSV = ROOT / "Dataset" / "splits" / "splits.csv"
VAL_JSON = ROOT / "results" / "continuation" / "stage15_opt_ensemble_2026-12-07" / "stage15_comparison_summary.json"
TEST_JSON = ROOT / "results" / "continuation" / "stage18_ensemble_test_eval_2026-12-07" / "run_manifest.json"

TOTAL_WIDTH = 100
INNER_WIDTH = TOTAL_WIDTH - 4

CLASSES = [
    ("Mild_Demented", "Mild Demented"),
    ("Moderate_Demented", "Moderate Demented"),
    ("Non_Demented", "Non Demented"),
    ("Very_Mild_Demented", "Very Mild Demented"),
]


def print_banner(title: str) -> None:
    print("\n╔" + "═" * (TOTAL_WIDTH - 2) + "╗")
    print("║ " + title.center(INNER_WIDTH) + " ║")
    print("╚" + "═" * (TOTAL_WIDTH - 2) + "╝")


def print_section(num: int, title: str) -> None:
    label = f" [{num}] {title} "
    fill = max(2, TOTAL_WIDTH - len(label) - 3)
    print("\n┌─" + label + "─" * fill + "┐")


def print_note_box(lines: list[str]) -> None:
    print("┌" + "─" * (TOTAL_WIDTH - 2) + "┐")
    for raw in lines:
        wrapped = textwrap.wrap(raw, width=INNER_WIDTH) or [""]
        for line in wrapped:
            print(f"│ {line:<{INNER_WIDTH}} │")
    print("└" + "─" * (TOTAL_WIDTH - 2) + "┘")


def _fit(val: object, width: int, align: str) -> str:
    txt = str(val)
    if len(txt) > width:
        txt = txt[: max(1, width - 3)] + "..."
    if align == "R":
        return f" {txt:>{width}} "
    if align == "C":
        return f" {txt:^{width}} "
    return f" {txt:<{width}} "


def print_table(
    headers: list[str],
    rows: list[list[object]],
    widths: list[int],
    aligns: list[str],
    footer: list[object] | None = None,
) -> None:
    assert sum(widths) + 3 * len(widths) + 1 == TOTAL_WIDTH, "Table widths must sum to TOTAL_WIDTH."
    top = "┌" + "┬".join("─" * (w + 2) for w in widths) + "┐"
    sep = "├" + "┼".join("─" * (w + 2) for w in widths) + "┤"
    bot = "└" + "┴".join("─" * (w + 2) for w in widths) + "┘"

    print(top)
    print("│" + "│".join(_fit(h, w, al) for h, w, al in zip(headers, widths, aligns)) + "│")
    print(sep)
    for row in rows:
        print("│" + "│".join(_fit(v, w, al) for v, w, al in zip(row, widths, aligns)) + "│")
    if footer is not None:
        print(sep)
        print("│" + "│".join(_fit(v, w, al) for v, w, al in zip(footer, widths, aligns)) + "│")
    print(bot)


def short_sha(repo_dir: Path, ref: str = "HEAD") -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", ref],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "?"
    except Exception:
        return "?"


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV)
    val_ens = json.loads(VAL_JSON.read_text(encoding="utf-8"))["ensemble_evaluation"]["soft_voting_prob_avg"]
    test_m = json.loads(TEST_JSON.read_text(encoding="utf-8"))["metrics"]
    ci = test_m["wilson_95_ci"]

    n_tr = int((splits["split"] == "train").sum())
    n_va = int((splits["split"] == "validation").sum())
    n_te = int((splits["split"] == "test").sum())
    val_corr = int(round(val_ens["val_accuracy"] * n_va))

    print_banner("BRAINSCOPE-XAI — PRESENT FROZEN ENSEMBLE & FINAL RESULTS")

    print_section(1, "PRESENT SELECTED MODEL & DATASET")
    print_table(
        headers=["Specification", "Verified Project Configuration"],
        rows=[
            ["Candidate Model", "Stage 15 ResNet-18 x 3 Seeds (17, 42, 2026 | Mean Softmax Prob.)"],
            ["Training Recipe", "AdamW (lr=1e-4, wd=0.01) + Warmup/Cosine | Train ±5° | min val_loss"],
            ["Input Transform", "8-bit Grayscale -> RGB -> PIL Resize (224x224) -> ImageNet Norm (0 TTA)"],
            ["Dataset (splits.csv)", f"{len(splits):,} 2D JPEG slices ({n_tr:,} Train / {n_va} Val / {n_te} Test | 0 Patient IDs)"],
            ["Probability Output", "Uncalibrated softmax (calibrator_fitted=False, 0 external scans)"],
        ],
        widths=[22, 71],
        aligns=["L", "L"],
    )

    print_section(2, "FROZEN ENSEMBLE ACCURACY BY EVALUATION SPLIT")
    print_table(
        headers=["Evaluation Split", "Correct", "Accuracy", "Macro-F1", "Bal Acc", "95% CI / Scope"],
        rows=[
            [
                "Internal Test (consulted)",
                f"{test_m['correct_count']}/{test_m['total_count']}",
                f"{test_m['accuracy'] * 100:.2f}%",
                f"{test_m['macro_f1'] * 100:.2f}%",
                f"{test_m['balanced_accuracy'] * 100:.2f}%",
                f"CI [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%]",
            ],
            [
                "Validation (reused/expl.)",
                f"{val_corr}/{n_va}",
                f"{val_ens['val_accuracy'] * 100:.2f}%",
                f"{val_ens['val_macro_f1'] * 100:.2f}%",
                f"{val_ens['val_balanced_accuracy'] * 100:.2f}%",
                "Model-selection split",
            ],
            ["External Hospital Cohort", "0/0", "N/A", "N/A", "N/A", "None collected yet"],
        ],
        widths=[27, 9, 8, 8, 8, 21],
        aligns=["L", "R", "R", "R", "R", "L"],
    )

    print_section(3, "PER-CLASS METRICS ON PREVIOUSLY CONSULTED INTERNAL TEST (n = 960)")
    per_class_rows = []
    for idx, (manifest_name, display_name) in enumerate(CLASSES):
        pc = test_m["per_class"][manifest_name]
        per_class_rows.append([
            f"{display_name} ({idx})",
            pc["actual_support"],
            f"{pc['precision_ratio']} ({pc['precision'] * 100:.2f}%)",
            f"{pc['recall_ratio']} ({pc['recall'] * 100:.2f}%)",
            f"{pc['f1'] * 100:.2f}%",
        ])

    print_table(
        headers=["Disease Stage (ID)", "Support", "Precision", "Recall", "F1-Score"],
        rows=per_class_rows,
        widths=[22, 9, 19, 20, 14],
        aligns=["L", "R", "R", "R", "R"],
        footer=[
            "Overall (n = 960)",
            test_m["total_count"],
            f"Weighted F1: {test_m['weighted_f1'] * 100:.2f}%",
            f"Acc {test_m['correct_count']}/{test_m['total_count']} ({test_m['accuracy'] * 100:.2f}%)",
            f"Macro: {test_m['macro_f1'] * 100:.2f}%",
        ],
    )

    print_section(4, "INTERNAL TEST CONFUSION MATRIX (ACTUAL ROWS x PREDICTED COLS)")
    cm = test_m["confusion_matrix"]
    cm_rows = []
    col_sums = [sum(cm[r][c] for r in range(len(CLASSES))) for c in range(len(CLASSES))]
    for idx, (_, display_name) in enumerate(CLASSES):
        row_vals = cm[idx]
        cm_rows.append([display_name, row_vals[0], row_vals[1], row_vals[2], row_vals[3], sum(row_vals)])

    print_table(
        headers=["Actual \\ Predicted", "Mild", "Moderate", "Non", "Very Mild", "Total"],
        rows=cm_rows,
        widths=[23, 11, 11, 11, 13, 12],
        aligns=["L", "R", "R", "R", "R", "R"],
        footer=["Predicted Totals", col_sums[0], col_sums[1], col_sums[2], col_sums[3], sum(col_sums)],
    )

    print_section(5, "REPOSITORY BRANCHES & ESSENTIAL LIMITATIONS")
    print_table(
        headers=["Branch / Role", "Commit", "Model Served", "Benchmark & Status"],
        rows=[
            ["final-main (GitHub)", short_sha(ROOT, "final-main"), "Stage 20 + Docs", "GitHub default branch (live)"],
            ["codex/phase3-handoff", short_sha(ROOT, "codex/phase3-handoff"), "Stage 20 + Handoff", "Frozen Stage 22/23 baseline"],
            ["stage20-ensemble", short_sha(ROOT, "stage20-ensemble-backend"), "Stage 15 3-Seed Ens.", "99.06% internal test (review)"],
            ["stage11-selected", short_sha(ROOT, "stage11-selected-backend"), "Single Seed 17", "97.50% Stage 7 (unmerged)"],
            ["main (local base)", short_sha(ROOT, "main"), "Legacy baseline.pth", "94.38% legacy app (untouched)"],
        ],
        widths=[21, 10, 23, 33],
        aligns=["L", "C", "L", "L"],
    )
    print_note_box([
        "LIMITS: (1) Internal test split was consulted earlier & validation was reused across 80+ runs;",
        "99.06% is an internal 2D slice score — NOT untouched external or clinical accuracy.",
        "(2) Dataset lacks patient IDs (543 dHash slice groups) and has only 9 Moderate test scans.",
        "(3) Clean clones of final-main require local provisioning of the 3 Stage 15 .pth weights.",
    ])
    print()


if __name__ == "__main__":
    main()
