import os
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _active_model_entries(analysis_data: dict) -> list[tuple[str, dict]]:
    """Collect the primary 3-seed ensemble entry plus any non-errored optional references."""
    models_data = analysis_data.get("models", {})
    ordered_keys = ["baseline", "ensemble", "he", "clahe"]
    entries = []
    seen_ids = set()
    for key in ordered_keys:
        if key in models_data:
            entry = models_data[key]
            canonical = entry.get("canonical_id", key)
            if canonical in seen_ids or "error" in entry:
                continue
            seen_ids.add(canonical)
            entries.append((key, entry))
    return entries


def create_probability_chart(analysis_data, class_names, output_chart_path):
    """Generate softmax score chart labeling scores explicitly as uncalibrated."""
    entries = _active_model_entries(analysis_data)
    fig, ax = plt.subplots(figsize=(7, 3), dpi=200)
    x = np.arange(len(class_names))
    n_models = max(1, len(entries))
    width = min(0.55, 0.75 / n_models)
    palette = {"baseline": "#2563eb", "ensemble": "#2563eb", "he": "#dc2626", "clahe": "#16a34a"}

    for idx, (key, model) in enumerate(entries):
        offset = (idx - (n_models - 1) / 2.0) * width
        vals = [model["probabilities"].get(c, 0.0) for c in class_names]
        label = "Stage 15 3-Seed Ensemble (Primary)" if model.get("role") == "selected_primary_ensemble" else model["name"]
        bars = ax.bar(x + offset, vals, width, label=label, color=palette.get(key, "#475569"))
        for rect in bars:
            h = rect.get_height()
            if h > 0.05:
                ax.annotate(
                    f"{h:.1%}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                )

    ax.set_ylabel("Uncalibrated softmax probability", fontsize=9)
    ax.set_title("Uncalibrated Softmax Probabilities Across Classes (Ensemble vs. Non-Voting Refs)", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_chart_path, dpi=200, bbox_inches="tight")
    plt.close()


def generate_pdf_report(analysis_data: dict, output_pdf_path: str):
    """Generate a PDF research report with uncalibrated ensemble disclosures."""
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, textColor=colors.HexColor("#0f172a"), spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.5, leading=13, textColor=colors.HexColor("#475569"), spaceAfter=10,
    )
    section_heading = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=16, textColor=colors.HexColor("#1e293b"), spaceBefore=10, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyDark", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9, leading=13, textColor=colors.HexColor("#334155"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"], fontName="Helvetica-Oblique",
        fontSize=8, leading=11, textColor=colors.HexColor("#b45309"),
    )

    story = []
    story.append(Paragraph("BrainScope-XAI: Stage 15 Ensemble MRI Research Report", title_style))
    story.append(Paragraph(
        "Verified 3-Seed ResNet-18 Ensemble (Mean Softmax Probabilities), Non-Voting Refs & Exploratory Grad-CAM",
        subtitle_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#cbd5e1"), spaceAfter=10))

    run_dir = analysis_data.get("run_dir", "")
    metadata_data = [
        [
            Paragraph(f"<b>Run ID:</b> {escape(str(analysis_data.get('run_id', '')))}", body_style),
            Paragraph(f"<b>Timestamp:</b> {escape(str(analysis_data.get('timestamp', '')))}", body_style),
            Paragraph(f"<b>Device:</b> {escape(str(analysis_data.get('device', '')))}", body_style),
        ],
        [
            Paragraph(f"<b>File:</b> {escape(str(analysis_data.get('filename', '')))}", body_style),
            Paragraph(f"<b>Dimensions:</b> {escape(str(analysis_data.get('image_dimensions', '')))}", body_style),
            Paragraph("<b>Method:</b> 3-Seed Mean Softmax (ResNet-18)", body_style),
        ],
    ]
    meta_table = Table(metadata_data, colWidths=[180, 180, 180])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    agreement = analysis_data.get("agreement", {})
    agree_table = Table(
        [
            [Paragraph(f"<b>PRIMARY ENSEMBLE OUTPUT:</b> {escape(str(agreement.get('status', 'Unknown')))}",
                       ParagraphStyle("AgreeStatus", parent=body_style, fontName="Helvetica-Bold", fontSize=10.5, textColor=colors.HexColor("#1d4ed8")))],
            [Paragraph(escape(str(agreement.get("summary", ""))), body_style)],
        ],
        colWidths=[540],
    )
    agree_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#2563eb")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(agree_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Predictions & Uncalibrated Softmax Probabilities", section_heading))
    class_names = analysis_data["class_names"]
    entries = _active_model_entries(analysis_data)

    pred_table_data = [
        ["Model (Role)", "Input", "Predicted Label", "Uncalibrated Prob", "Validation Split", "Macro-F1"]
    ]
    for _, m in entries:
        role_tag = "3-Seed Ensemble" if m.get("role") == "selected_primary_ensemble" else "Non-Voting Ref"
        pred_table_data.append([
            Paragraph(f"{escape(m['name'])}<br/><i>[{role_tag}]</i>", body_style),
            escape(str(m.get("preprocessing", ""))),
            escape(str(m.get("predicted_class", ""))),
            f"{m.get('confidence_pct', 0.0)}% (uncal.)",
            Paragraph(escape(str(m.get("benchmark_acc", ""))), body_style),
            Paragraph(escape(str(m.get("benchmark_macro_f1", ""))), body_style),
        ])

    pred_table = Table(pred_table_data, colWidths=[115, 72, 85, 70, 106, 92])
    pred_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (3, 0), (3, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 10))

    chart_path = os.path.join(run_dir, "prob_chart.png")
    create_probability_chart(analysis_data, class_names, chart_path)
    if os.path.exists(chart_path):
        story.append(RLImage(chart_path, width=540, height=210))
    story.append(Spacer(1, 12))

    story.append(Paragraph("2. Exploratory Layer-4 Grad-CAM Visualizations", section_heading))
    story.append(Paragraph(
        "Layer-4 Grad-CAM for the primary ensemble averages the normalized Layer-4 gradient-weighted activations "
        "across seeds 17, 42, and 2026 for the ensemble predicted class. Visual overlays are exploratory only and "
        "do not establish clinical localization.",
        body_style,
    ))
    story.append(Spacer(1, 6))

    gradcam_table_data = [["Model", "Input / Prep", "Grad-CAM Heatmap", "Heatmap Overlay", "Uncalibrated Output"]]
    for key, m in entries:
        prep_f = os.path.join(run_dir, f"prep_{key}.png")
        if not os.path.exists(prep_f):
            prep_f = os.path.join(run_dir, "original_raw.png")
        heat_f = os.path.join(run_dir, f"heatmap_{key}.png")
        over_f = os.path.join(run_dir, f"overlay_{key}.png")
        gradcam_table_data.append([
            Paragraph(f"<b>{escape(m['name'])}</b>", body_style),
            RLImage(prep_f, width=85, height=85) if os.path.exists(prep_f) else "N/A",
            RLImage(heat_f, width=85, height=85) if os.path.exists(heat_f) else "N/A",
            RLImage(over_f, width=85, height=85) if os.path.exists(over_f) else "N/A",
            Paragraph(f"<b>{escape(str(m['predicted_class']))}</b><br/>Uncalibrated Softmax: {m['confidence_pct']}%", body_style),
        ])

    gradcam_table = Table(gradcam_table_data, colWidths=[115, 95, 95, 95, 140])
    gradcam_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(gradcam_table)
    story.append(Spacer(1, 12))

    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0"), spaceAfter=8))
    disc_table = Table(
        [[Paragraph(
            "<b>RESEARCH DEMONSTRATOR & LIMITATIONS NOTICE:</b><br/>"
            "This report is generated by an experimental 2D research demonstrator (BrainScope-XAI, isolated Stage 20 ensemble branch). "
            "It is <b>NOT</b> a medical device, calibrated confidence score, or patient-level clinical diagnosis. "
            "Validation metric: 99.58% (956/960), Phase 1 validation, repeatedly used, exploratory. "
            "Stage 18 internal test metric: 99.06% (951/960), previously consulted internal test set on 2D Kaggle slices lacking patient IDs; "
            "this is not independent external clinical validation.",
            disclaimer_style,
        )]],
        colWidths=[540],
    )
    disc_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#f59e0b")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_table)

    doc.build(story)
