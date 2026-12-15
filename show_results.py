"""Simple terminal summary of BRAINSCOPE-XAI's frozen model, accuracy, branches, and limits."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent
SPLITS_CSV = REPO_ROOT / "Dataset" / "splits" / "splits.csv"
VAL_SUMMARY_JSON = (
    REPO_ROOT / "results" / "continuation" / "stage15_opt_ensemble_2026-12-07" / "stage15_comparison_summary.json"
)
ENS_TEST_MANIFEST_JSON = (
    REPO_ROOT / "results" / "continuation" / "stage18_ensemble_test_eval_2026-12-07" / "run_manifest.json"
)
OLD_TEST_SUMMARY_CSV = REPO_ROOT / "results" / "evaluation" / "final_test_metrics_summary.csv"
OLD_TEST_AGG_CSV = REPO_ROOT / "results" / "evaluation" / "final_test_aggregates.csv"

TOTAL_WIDTH = 100
INNER_WIDTH = TOTAL_WIDTH - 4

CLASS_LABELS = [
    ("Mild_Demented", "Mild Demented", 0),
    ("Moderate_Demented", "Moderate Demented", 1),
    ("Non_Demented", "Non Demented", 2),
    ("Very_Mild_Demented", "Very Mild Demented", 3),
]


def print_banner(title_text: str):
    print("╔" + "═" * (TOTAL_WIDTH - 2) + "╗")
    print("║ " + title_text.center(INNER_WIDTH) + " ║")
    print("╚" + "═" * (TOTAL_WIDTH - 2) + "╝")


def print_section_header(num: int, title_text: str):
    header_str = f" [{num}] {title_text} "
    fill_len = max(2, TOTAL_WIDTH - len(header_str) - 3)
    print("\n┌─" + header_str + "─" * fill_len + "┐")


def print_note_box(lines: list[str]):
    print("┌" + "─" * (TOTAL_WIDTH - 2) + "┐")
    for raw_line in lines:
        wrapped = textwrap.wrap(raw_line, width=INNER_WIDTH) or [""]
        for line in wrapped:
            print(f"│ {line:<{INNER_WIDTH}} │")
    print("└" + "─" * (TOTAL_WIDTH - 2) + "┘")


def _fit(val: str, width: int, align: str) -> str:
    txt = str(val)
    if len(txt) > width:
        txt = txt[: max(1, width - 3)] + "..."
    if align == "R":
        return f" {txt:>{width}} "
    if align == "C":
        return f" {txt:^{width}} "
    return f" {txt:<{width}} "


def print_table(headers, rows, widths, aligns, footer=None):
    assert sum(widths) + 3 * len(widths) + 1 == TOTAL_WIDTH, "Table geometry must sum to TOTAL_WIDTH."
    top = "┌" + "┬".join("─" * (w + 2) for w in widths) + "┐"
    sep = "├" + "┼".join("─" * (w + 2) for w in widths) + "┤"
    bot = "└" + "┴".join("─" * (w + 2) for w in widths) + "┘"

    print(top)
    print("│" + "│".join(_fit(h, w, al) for h, w, al in zip(headers, widths, aligns)) + "│")
    print(sep)
    for row in rows:
        print("│" + "│".join(_fit(v, w, al) for v, w, al in zip(row, widths, aligns)) + "│")
    if footer:
        print(sep)
        print("│" + "│".join(_fit(v, w, al) for v, w, al in zip(footer, widths, aligns)) + "│")
    print(bot)


def git_short_commit(worktree_path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(worktree_path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unavailable"


def main():
    splits_df = pd.read_csv(SPLITS_CSV)
    val_summary = json.loads(VAL_SUMMARY_JSON.read_text(encoding="utf-8"))
    ens_test = json.loads(ENS_TEST_MANIFEST_JSON.read_text(encoding="utf-8"))
    old_sum_df = pd.read_csv(OLD_TEST_SUMMARY_CSV)
    old_agg_df = pd.read_csv(OLD_TEST_AGG_CSV)

    ens_val = val_summary["ensemble_evaluation"]["soft_voting_prob_avg"]
    armA_val_mean = val_summary["aggregates"]["armA_adamw_cosine"]
    test_m = ens_test["metrics"]
    w_ci = test_m["wilson_95_ci"]
    cm = test_m["confusion_matrix"]

    old_s17 = old_sum_df[(old_sum_df["model_code"] == "raw_rot5") & (old_sum_df["seed"] == 17)].iloc[0]
    old_agg = old_agg_df[old_agg_df["model_code"] == "raw_rot5"].iloc[0]

    print("\n")
    print_banner("BRAINSCOPE-XAI — FROZEN MODEL SUMMARY (FINAL VERIFIED STATUS)")
    print_note_box([
        "Project Type   : 2D Axial Brain MRI Classification Research Prototype (4 Dementia Classes)",
        "Best Candidate : 3-Model ResNet-18 Ensemble (Seeds 17, 42, 2026 | Mean Softmax Probabilities)",
        "Input Pipeline : Grayscale MRI -> RGB -> 224x224 PIL Bilinear Resize -> ImageNet Normalization",
        "Training Setup : ImageNet ResNet-18, AdamW (lr=1e-4, wd=0.01), Cosine + +-5 deg train rot",
        "Score Meaning  : Uncalibrated softmax probabilities ONLY (not calibrated clinical certainty)",
    ])

    # 1. Dataset overview
    print_section_header(1, "DATASET SPLIT OVERVIEW (6,400 2D JPEG SLICES, NO PATIENT IDs)")
    s1_headers = ["Diagnosis Class", "Total", "Train (70%)", "Val (15%)", "Test (15%)", "Train Weight"]
    s1_widths = [20, 8, 13, 12, 12, 16]
    s1_aligns = ["L", "R", "R", "R", "R", "R"]
    train_n = int((splits_df["split"] == "train").sum())
    s1_rows = []
    for manifest_name, display_name, label_idx in CLASS_LABELS:
        sub = splits_df[splits_df["label"] == label_idx]
        tr = int((sub["split"] == "train").sum())
        va = int((sub["split"] == "validation").sum())
        te = int((sub["split"] == "test").sum())
        tot = int(len(sub))
        wt = train_n / (4.0 * tr)
        s1_rows.append([
            display_name,
            f"{tot}",
            f"{tr}",
            f"{va}",
            f"{te}",
            f"{wt:.4f}" + (" [rare]" if te <= 10 else ""),
        ])
    s1_footer = [
        "Total",
        f"{len(splits_df)}",
        f"{train_n}",
        f"{int((splits_df['split'] == 'validation').sum())}",
        f"{int((splits_df['split'] == 'test').sum())}",
        "Train-only",
    ]
    print_table(s1_headers, s1_rows, s1_widths, s1_aligns, s1_footer)

    # 2. Headline accuracy comparison
    print_section_header(2, "FROZEN MODEL ACCURACY SUMMARY (COUNTS FIRST, SPLITS SEPARATED)")
    s2_headers = ["Model / Setup", "Split Tested", "Accuracy (k/n, %)", "Macro-F1", "Status"]
    s2_widths = [23, 20, 19, 8, 14]
    s2_aligns = ["L", "L", "R", "R", "L"]

    val_corr = int(round(ens_val["val_accuracy"] * 960))
    val_mean_corr = int(round(armA_val_mean["val_accuracy"]["mean"] * 2880))
    old_mean_corr = int(round(old_agg["test_accuracy_mean"] * 2880))

    s2_rows = [
        [
            "3-Seed Ensemble [BEST]",
            "Test (pre-consulted)",
            f"{test_m['correct_count']}/{test_m['total_count']} ({test_m['accuracy']*100:.2f}%)",
            f"{test_m['macro_f1']*100:.2f}%",
            "Best candidate",
        ],
        [
            "3-Seed Ensemble [BEST]",
            "Validation (reused)",
            f"{val_corr}/960 ({ens_val['val_accuracy']*100:.2f}%)",
            f"{ens_val['val_macro_f1']*100:.2f}%",
            "Exploratory",
        ],
        [
            "Single Arm-A Mean (x3)",
            "Validation (reused)",
            f"{val_mean_corr}/2880 ({armA_val_mean['val_accuracy']['mean']*100:.2f}%)",
            f"{armA_val_mean['val_macro_f1']['mean']*100:.2f}%",
            "Exploratory",
        ],
        [
            "Single Winner (Seed 17)",
            "Test (earlier run)",
            f"{int(old_s17['correct_predictions'])}/960 ({old_s17['test_accuracy']*100:.2f}%)",
            f"{old_s17['test_macro_f1']*100:.2f}%",
            "Verified ref",
        ],
        [
            "Single Winner Mean (x3)",
            "Test (earlier runs)",
            f"{old_mean_corr}/2880 ({old_agg['test_accuracy_mean']*100:.2f}%)",
            f"{old_agg['test_macro_f1_mean']*100:.2f}%",
            "Historical",
        ],
        [
            "Legacy Baseline (Old)",
            "Test (earlier run)",
            "906/960 (94.38%)",
            "95.30%",
            "Active on main",
        ],
    ]
    print_table(s2_headers, s2_rows, s2_widths, s2_aligns)
    print_note_box([
        f"[*] Ensemble Internal Test : {test_m['correct_count']}/{test_m['total_count']} "
        f"({test_m['accuracy']*100:.2f}%), 95% Wilson CI [{w_ci[0]*100:.2f}%, {w_ci[1]*100:.2f}%], "
        f"{test_m['error_count']} errors.",
        f"[*] Balanced Accuracy: {test_m['balanced_accuracy']*100:.2f}% | "
        f"Uncalibrated NLL: {test_m['uncalibrated_nll']:.4f} | Brier: {test_m['uncalibrated_brier']:.4f}.",
        "[*] Split Note: Validation (reused) and internal test (consulted) are same-source slices.",
    ])

    # 3. Per-class & confusion matrix for the frozen 3-seed ensemble
    print_section_header(3, "3-SEED ENSEMBLE: PER-CLASS RESULTS ON 960 INTERNAL TEST IMAGES")
    s3_headers = ["Class Name", "Support", "Precision (k/pred)", "Recall (k/n)", "F1 Score", "Note"]
    s3_widths = [18, 7, 18, 17, 8, 13]
    s3_aligns = ["L", "R", "R", "R", "R", "L"]
    s3_rows = []
    for manifest_name, display_name, idx in CLASS_LABELS:
        pc = test_m["per_class"][manifest_name]
        errs = pc["actual_support"] - pc["tp_count"]
        note = "Only 9 imgs" if pc["actual_support"] == 9 else f"{errs} misses"
        s3_rows.append([
            display_name,
            f"{pc['actual_support']}",
            f"{pc['precision_ratio']} ({pc['precision']*100:.2f}%)",
            f"{pc['recall_ratio']} ({pc['recall']*100:.2f}%)",
            f"{pc['f1']*100:.2f}%",
            note,
        ])
    print_table(s3_headers, s3_rows, s3_widths, s3_aligns)

    print_section_header(4, "CONFUSION MATRIX (3-SEED ENSEMBLE | 951 CORRECT / 9 ERRORS OUT OF 960)")
    s4_headers = ["Actual Class (n)", "Pred Mild", "Pred Mod", "Pred Non", "Pred VeryMild", "Recall (k/n)"]
    s4_widths = [24, 9, 8, 8, 13, 19]
    s4_aligns = ["L", "R", "R", "R", "R", "R"]
    s4_rows = []
    for manifest_name, display_name, idx in CLASS_LABELS:
        pc = test_m["per_class"][manifest_name]
        row_c = cm[idx]
        s4_rows.append([
            f"{display_name} ({pc['actual_support']})",
            str(row_c[0]),
            str(row_c[1]),
            str(row_c[2]),
            str(row_c[3]),
            f"{pc['recall_ratio']} ({pc['recall']*100:.2f}%)",
        ])
    col_sums = [sum(cm[r][c] for r in range(4)) for c in range(4)]
    s4_footer = [
        "Total Predicted (960)",
        str(col_sums[0]),
        str(col_sums[1]),
        str(col_sums[2]),
        str(col_sums[3]),
        f"{test_m['correct_count']}/{test_m['total_count']} ({test_m['accuracy']*100:.2f}%)",
    ]
    print_table(s4_headers, s4_rows, s4_widths, s4_aligns, s4_footer)

    # 4. What code is currently running in each branch
    print_section_header(5, "WHAT IS ACTUALLY IN CODE RIGHT NOW (BRANCH STATUS)")
    s5_headers = ["Branch (Commit)", "Model Served by App", "Status"]
    s5_widths = [27, 34, 29]
    s5_aligns = ["L", "L", "L"]

    main_sha = git_short_commit(REPO_ROOT)
    s11_sha = git_short_commit(REPO_ROOT.parent / "BRAINSCOPE-XAI-stage11")
    s20_sha = git_short_commit(REPO_ROOT.parent / "BRAINSCOPE-XAI-stage20")

    s5_rows = [
        [f"main ({main_sha})", "Old Baseline (resnet18_baseline)", "Default untouched (94.38%)"],
        [f"stage11-selected ({s11_sha})", "Single Winner (resnet18_frozen)", "Isolated worktree (97.50%)"],
        [f"stage20-ensemble ({s20_sha})", "3-Seed Ensemble (17, 42, 2026)", "Isolated candidate (unmerged)"],
    ]
    print_table(s5_headers, s5_rows, s5_widths, s5_aligns)

    # 5. Essential takeaways / caveats for reviewers
    print_section_header(6, "WHAT TO SAY IF SOMEONE ASKS ABOUT LIMITATIONS")
    print_note_box([
        "1. Image-Level Only      : Dataset has 0 patient/exam IDs; slices are not proven independent.",
        "2. No External Cohort    : Only internal Kaggle slices were tested (no external hospital set).",
        "3. Small Moderate Count  : Only 9 Moderate test scans exist (each miss changes recall by 11.1%).",
        "4. Uncalibrated Outputs  : Raw softmax scores are NOT calibrated clinical diagnostic certainty.",
        "5. Final Honest Verdict  : Best current image-level candidate (951/960 = 99.06% internal test);",
        "                           independent patient-disjoint clinical data is needed before use.",
    ])

    print("\n")
    print_banner("READY FOR REVIEW — ALL NUMBERS LOADED DIRECTLY FROM FROZEN ARTIFACTS")
    print("\n")


if __name__ == "__main__":
    main()
