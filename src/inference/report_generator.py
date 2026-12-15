"""Compact single-page research PDF report generator for Stage 15 3-seed ensemble runs."""

import base64
import os
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SHORT_LABELS = {
    "Mild Demented": "Mild",
    "Moderate Demented": "Moderate",
    "Non Demented": "Non Dem.",
    "Very Mild Demented": "Very Mild",
}


def _active_model_entries(analysis_data: dict) -> list[tuple[str, dict]]:
    """Return primary ensemble + isolated non-voting references cleanly."""
    entries = []
    models = analysis_data.get("models", {})
    if "baseline" in models:
        entries.append(("baseline", models["baseline"]))
    elif "selected_model" in analysis_data:
        entries.append(("selected_model", analysis_data["selected_model"]))
    for key in ("he", "clahe"):
        if key in models:
            entries.append((key, models[key]))
    return entries


def _short_text(value: str, limit: int = 34) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(4, limit - 3)] + "..."


def _resolve_img_path(run_dir: str, disk_name: str, b64_uri: str | None, tmp_dir: str, tag: str) -> str | None:
    """Resolve image path on disk or decode base64 fallback into temporary folder."""
    if run_dir:
        candidate = Path(run_dir) / disk_name
        if candidate.is_file():
            return str(candidate)
    if isinstance(b64_uri, str) and b64_uri.startswith("data:image/") and "," in b64_uri:
        try:
            raw = base64.b64decode(b64_uri.split(",", 1)[1])
            out = Path(tmp_dir) / f"{tag}.jpg"
            out.write_bytes(raw)
            return str(out)
        except Exception:
            return None
    return None


def create_probability_chart(analysis_data, class_names, output_chart_path):
    """Render compact horizontal bar chart of Ensemble uncalibrated softmax probabilities."""
    models = analysis_data.get("models", {})
    primary = models.get("baseline") or analysis_data.get("selected_model") or {}
    probs_dict = primary.get("probabilities", {}) if isinstance(primary, dict) else {}
    pred_class = str(primary.get("predicted_class", ""))

    display_names = [SHORT_LABELS.get(c, c) for c in class_names]
    values = [float(probs_dict.get(c, 0.0)) * 100.0 for c in class_names]
    bar_colors = [
        "#1D4ED8" if c == pred_class else "#CBD5E1"
        for c in class_names
    ]

    fig, ax = plt.subplots(figsize=(4.2, 2.15), dpi=220)
    y_pos = np.arange(len(display_names))
    bars = ax.barh(y_pos, values, height=0.56, color=bar_colors, edgecolor="#64748B", linewidth=0.5)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Uncalibrated Softmax Mean (%)", fontsize=8, fontweight="bold", color="#334155")
    ax.set_title("Ensemble 4-Class Softmax Distribution", fontsize=9, fontweight="bold", color="#0F172A", pad=6)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="x", labelsize=7.5, colors="#475569")

    for bar, val, cls in zip(bars, values, class_names):
        is_top = cls == pred_class
        ax.text(
            min(101.5, val + 1.8),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if is_top else "normal",
            color="#1E3A8A" if is_top else "#334155",
        )

    plt.tight_layout(pad=0.45)
    plt.savefig(output_chart_path, dpi=220, facecolor="white")
    plt.close(fig)


def _create_jet_colorbar(output_path: str):
    """Render a crisp COLORMAP_JET intensity scale strip."""
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    fig, ax = plt.subplots(figsize=(5.5, 0.22), dpi=200)
    ax.imshow(grad, aspect="auto", cmap="jet")
    ax.set_axis_off()
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def generate_pdf_report(analysis_data: dict, output_pdf_path: str):
    """Build a crisp single-page BrainScope-XAI analysis report PDF with intact Grad-CAM visuals."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        rightMargin=26,
        leftMargin=26,
        topMargin=18,
        bottomMargin=16,
    )
    # Usable width on Letter (612pt): 612 - 52 = 560pt
    styles = getSampleStyleSheet()
    story = []

    hdr_title = ParagraphStyle(
        "BS_HdrTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.3,
        leading=13.5,
        textColor=colors.white,
    )
    hdr_sub = ParagraphStyle(
        "BS_HdrSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#CBD5E1"),
    )
    sec_title = ParagraphStyle(
        "BS_SecTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.2,
        leading=11.0,
        textColor=colors.HexColor("#0F172A"),
    )
    cell_style = ParagraphStyle(
        "BS_Cell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.4,
        textColor=colors.HexColor("#0F172A"),
    )
    cell_bold = ParagraphStyle(
        "BS_CellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )
    cell_muted = ParagraphStyle(
        "BS_CellMuted",
        parent=cell_style,
        fontSize=7.1,
        leading=9.0,
        textColor=colors.HexColor("#475569"),
    )
    caption_center = ParagraphStyle(
        "BS_CapCenter",
        parent=cell_style,
        fontName="Helvetica-Bold",
        fontSize=7.3,
        leading=8.8,
        alignment=1,
    )
    disc_style = ParagraphStyle(
        "BS_Disc",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.9,
        leading=8.8,
        textColor=colors.HexColor("#7F1D1D"),
    )

    models = analysis_data.get("models", {})
    primary = models.get("baseline") or analysis_data.get("selected_model") or {}
    agreement = analysis_data.get("agreement", {}) or {}
    class_names = list(analysis_data.get("class_names") or [
        "Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"
    ])
    run_dir = str(analysis_data.get("run_dir", "") or "")
    run_id = str(analysis_data.get("run_id", "N/A"))
    safe_fname = _short_text(analysis_data.get("filename", "uploaded_mri.png"), 32)
    safe_dims = str(analysis_data.get("image_dimensions", "N/A"))
    safe_device = str(analysis_data.get("device", "CPU")).upper()
    safe_ts = str(analysis_data.get("timestamp", "N/A"))
    safe_lat = str(analysis_data.get("latency_ms", "N/A"))

    pred_class = str(primary.get("predicted_class", "Unknown"))
    pred_pct = primary.get("confidence_pct", round(float(primary.get("confidence", 0.0)) * 100.0, 2))
    ref_he = models.get("he", {})
    ref_clahe = models.get("clahe", {})
    members = primary.get("ensemble_members", {}) if isinstance(primary, dict) else {}

    # 1. Dark Navy Top Banner
    banner_table = Table(
        [
            [
                Paragraph("BrainScope-XAI · One-Page MRI Ensemble &amp; Grad-CAM Report", hdr_title),
                Paragraph(f"<b>Run ID:</b> {escape(run_id)}<br/><b>UTC:</b> {escape(safe_ts)}", hdr_sub),
            ],
            [
                Paragraph(
                    "Stage 15 Verified 3-Seed ResNet-18 Softmax Ensemble (Seeds 17, 42, 2026) · Exploratory Layer-4 Attribution",
                    hdr_sub,
                ),
                Paragraph(f"<b>Device:</b> {escape(safe_device)} · {escape(safe_lat)} ms", hdr_sub),
            ],
        ],
        colWidths=[380, 180],
    )
    banner_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, 0), 7),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
            ("TOPPADDING", (0, 1), (-1, 1), 1),
            ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(banner_table)
    story.append(Spacer(1, 5))

    # 2. Compact Verdict & Input Contract Strip
    verdict_table = Table(
        [
            [
                Paragraph(f"<b>Slice:</b> {escape(safe_fname)} ({escape(safe_dims)})", cell_style),
                Paragraph(f"<b>Ensemble Prediction:</b> <font color='#1D4ED8'>{escape(pred_class)}</font>", cell_style),
                Paragraph(f"<b>Mean Softmax (Uncal.):</b> <font color='#1D4ED8'>{pred_pct:.2f}%</font>", cell_style),
            ],
            [
                Paragraph("<b>Input Transform:</b> Grayscale &rarr; 3&times;RGB PIL Bilinear 224&sup2; &rarr; ImageNet Norm", cell_muted),
                Paragraph("<b>Non-Voting Refs:</b> HE &amp; CLAHE isolated (voting=False)", cell_muted),
                Paragraph(f"<b>Mode:</b> {escape(str(analysis_data.get('ensemble_method', 'mean_softmax_probabilities')))}", cell_muted),
            ],
        ],
        colWidths=[195, 190, 175],
    )
    verdict_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#93C5FD")),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(verdict_table)
    story.append(Spacer(1, 6))

    with tempfile.TemporaryDirectory(prefix="bs_pdf_") as tmp_dir:
        chart_path = os.path.join(tmp_dir, "probs.png")
        cbar_path = os.path.join(tmp_dir, "jet_cbar.png")
        create_probability_chart(analysis_data, class_names, chart_path)
        _create_jet_colorbar(cbar_path)

        # 3. Side-by-Side Analytics Band: Left Probability Bar Chart + Right Seed/Ref Breakdown Table
        seed_rows = [
            [
                Paragraph("<font color='#FFFFFF'><b>Model / Seed</b></font>", cell_bold),
                Paragraph("<font color='#FFFFFF'><b>Top Class</b></font>", cell_bold),
                Paragraph("<font color='#FFFFFF'><b>Score</b></font>", cell_bold),
                Paragraph("<font color='#FFFFFF'><b>Role / SHA</b></font>", cell_bold),
            ],
            [
                Paragraph("<b>Ensemble Mean</b>", cell_bold),
                Paragraph(f"<b>{escape(SHORT_LABELS.get(pred_class, pred_class))}</b>", cell_bold),
                Paragraph(f"<b>{pred_pct:.2f}%</b>", cell_bold),
                Paragraph("Primary (mean p)", cell_style),
            ],
        ]
        for s_id in ("17", "42", "2026"):
            m_info = members.get(s_id, {})
            if m_info:
                s_cls = SHORT_LABELS.get(str(m_info.get("predicted_class", "")), str(m_info.get("predicted_class", "")))
                s_probs = m_info.get("softmax_probs", [0.0])
                s_max = max(s_probs) * 100.0 if s_probs else 0.0
                s_sha = str(m_info.get("checkpoint_sha256", ""))[:8]
                seed_rows.append([
                    Paragraph(f"ResNet-18 Seed {s_id}", cell_style),
                    Paragraph(escape(s_cls), cell_style),
                    Paragraph(f"{s_max:.2f}%", cell_style),
                    Paragraph(f"Vote · {escape(s_sha)}", cell_muted),
                ])

        for ref_key, ref_obj, lbl in (
            ("he", ref_he, "HE Ref (EquHist)"),
            ("clahe", ref_clahe, "CLAHE Ref (8x8)"),
        ):
            r_cls_raw = str(ref_obj.get("predicted_class", "Unavailable"))
            r_cls = SHORT_LABELS.get(r_cls_raw, r_cls_raw)
            r_pct = ref_obj.get("confidence_pct", 0.0)
            match_lbl = "Err" if "error" in ref_obj else ("Match" if r_cls_raw == pred_class else "Differs")
            seed_rows.append([
                Paragraph(lbl, cell_muted),
                Paragraph(escape(r_cls), cell_muted),
                Paragraph(f"{float(r_pct):.1f}%", cell_muted),
                Paragraph(f"Non-Voting ({match_lbl})", cell_muted),
            ])

        seed_table = Table(seed_rows, colWidths=[96, 68, 44, 80])
        seed_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#DBEAFE")),
                ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#E2E8F0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ])
        )

        mid_band = Table(
            [[RLImage(chart_path, width=262, height=134), seed_table]],
            colWidths=[268, 292],
        )
        mid_band.setStyle(
            TableStyle([
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])
        )
        story.append(mid_band)
        story.append(Spacer(1, 7))

        # 4. Primary Ensemble Grad-CAM Visuals (Normal Square Aspect Ratio, Full 4 Panels)
        story.append(Paragraph(
            f"Primary Ensemble Grad-CAM Visual Inspection (layer4[-1] 7x7 mean across Seeds 17, 42, 2026 &rarr; {escape(pred_class)})",
            sec_title,
        ))
        story.append(Spacer(1, 4))

        p_viz = primary.get("visualizations", {}) if isinstance(primary, dict) else {}
        orig_p = _resolve_img_path(run_dir, "original_raw.png", p_viz.get("original_b64"), tmp_dir, "orig")
        prep_p = _resolve_img_path(run_dir, "prep_baseline.png", p_viz.get("preprocessed_b64"), tmp_dir, "prep")
        heat_p = _resolve_img_path(run_dir, "heatmap_baseline.png", p_viz.get("heatmap_b64"), tmp_dir, "heat")
        over_p = _resolve_img_path(run_dir, "overlay_baseline.png", p_viz.get("overlay_b64"), tmp_dir, "over")

        panel_sz = 104
        gcam_grid = Table(
            [
                [
                    Paragraph("<font color='#FFFFFF'><b>1. Original Upload</b></font>", caption_center),
                    Paragraph("<font color='#FFFFFF'><b>2. Model Input (224&sup2;)</b></font>", caption_center),
                    Paragraph("<font color='#FFFFFF'><b>3. Layer-4 JET Heatmap</b></font>", caption_center),
                    Paragraph("<font color='#FFFFFF'><b>4. 60/40 Ensemble Overlay</b></font>", caption_center),
                ],
                [
                    RLImage(orig_p, width=panel_sz, height=panel_sz) if orig_p else Paragraph("N/A", caption_center),
                    RLImage(prep_p, width=panel_sz, height=panel_sz) if prep_p else Paragraph("N/A", caption_center),
                    RLImage(heat_p, width=panel_sz, height=panel_sz) if heat_p else Paragraph("N/A", caption_center),
                    RLImage(over_p, width=panel_sz, height=panel_sz) if over_p else Paragraph("N/A", caption_center),
                ],
            ],
            colWidths=[140, 140, 140, 140],
        )
        gcam_grid.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("TOPPADDING", (0, 1), (-1, 1), 5),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
            ])
        )
        story.append(gcam_grid)

        # Colorbar legend row directly beneath primary Grad-CAM panels
        cbar_table = Table(
            [[
                Paragraph("<b>0.00 (Low / Zero ReLU)</b>", cell_muted),
                RLImage(cbar_path, width=290, height=7),
                Paragraph("<b>1.00 (Peak Scan Sensitivity)</b>", cell_muted),
            ]],
            colWidths=[125, 305, 130],
        )
        cbar_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ])
        )
        story.append(cbar_table)
        story.append(Spacer(1, 6))

        # 5. Archived Non-Voting Preprocessing Reference Strip (HE & CLAHE)
        he_viz = ref_he.get("visualizations", {}) if isinstance(ref_he, dict) else {}
        cl_viz = ref_clahe.get("visualizations", {}) if isinstance(ref_clahe, dict) else {}
        he_prep = _resolve_img_path(run_dir, "prep_he.png", he_viz.get("preprocessed_b64"), tmp_dir, "he_p")
        he_over = _resolve_img_path(run_dir, "overlay_he.png", he_viz.get("overlay_b64"), tmp_dir, "he_o")
        cl_prep = _resolve_img_path(run_dir, "prep_clahe.png", cl_viz.get("preprocessed_b64"), tmp_dir, "cl_p")
        cl_over = _resolve_img_path(run_dir, "overlay_clahe.png", cl_viz.get("overlay_b64"), tmp_dir, "cl_o")

        ref_sz = 54
        mini_hdr = ParagraphStyle(
            "BS_MiniHdr",
            parent=cell_bold,
            fontSize=6.8,
            leading=8.2,
            alignment=1,
            textColor=colors.white,
        )
        he_lbl = f"{escape(str(ref_he.get('predicted_class', 'N/A')))} ({float(ref_he.get('confidence_pct', 0.0)):.1f}%)"
        cl_lbl = f"{escape(str(ref_clahe.get('predicted_class', 'N/A')))} ({float(ref_clahe.get('confidence_pct', 0.0)):.1f}%)"
        agree_note = (
            f"<b>HE vs CLAHE Context (Non-Voting):</b> Archived Phase 1 single models visualize histogram stretch impact.<br/>"
            f"&bull; <b>HE (EqualizeHist):</b> {he_lbl}<br/>"
            f"&bull; <b>CLAHE (clip 2.0, 8x8):</b> {cl_lbl}<br/>"
            f"Primary classification excludes HE/CLAHE votes."
        )

        ref_strip = Table(
            [
                [
                    Paragraph("<font color='#FFFFFF'><b>HE Prep</b></font>", mini_hdr),
                    Paragraph("<font color='#FFFFFF'><b>HE Overlay</b></font>", mini_hdr),
                    Paragraph("<font color='#FFFFFF'><b>CLAHE Prep</b></font>", mini_hdr),
                    Paragraph("<font color='#FFFFFF'><b>CLAHE Overlay</b></font>", mini_hdr),
                    Paragraph("<font color='#FFFFFF'><b>Non-Voting Reference Summary</b></font>", mini_hdr),
                ],
                [
                    RLImage(he_prep, width=ref_sz, height=ref_sz) if he_prep else Paragraph("HE Prep", cell_muted),
                    RLImage(he_over, width=ref_sz, height=ref_sz) if he_over else Paragraph("HE CAM", cell_muted),
                    RLImage(cl_prep, width=ref_sz, height=ref_sz) if cl_prep else Paragraph("CLAHE Prep", cell_muted),
                    RLImage(cl_over, width=ref_sz, height=ref_sz) if cl_over else Paragraph("CLAHE CAM", cell_muted),
                    Paragraph(agree_note, cell_style),
                ],
            ],
            colWidths=[68, 68, 68, 68, 288],
        )
        ref_strip.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("ALIGN", (0, 1), (3, 1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, 0), 3),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                ("TOPPADDING", (0, 1), (-1, 1), 4),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 4),
            ])
        )
        story.append(ref_strip)
        story.append(Spacer(1, 6))

        # 6. Provenance, Benchmark Scope & Clinical Boundaries Footer
        disc_text = (
            "<b>PROVENANCE &amp; SCIENTIFIC LIMITATIONS (RSNA CLAIM 2024):</b> "
            "Stage 15 validation <b>99.58% (956/960, repeatedly reused)</b> &middot; "
            "Stage 18 previously consulted internal test <b>99.06% (951/960; 95% Wilson CI 98.23%-99.51%; Moderate test n=9)</b>. "
            "Scores are <b>uncalibrated softmax</b> averages (calibrated=False; not clinical probability). "
            "Grad-CAM (7x7 upscaled to 224x224) is exploratory relative sensitivity verified by Stage 08 Adebayo checks, "
            "not validated radiologist ROI lesion localization (0 masks/Dice). Dataset lacks patient IDs (543 dHash pairs) "
            "and external hospital validation. Checkpoints: s17=acc928d2, s42=1d21e2a4, s2026=f1400738."
        )
        disc_box = Table([[Paragraph(disc_text, disc_style)]], colWidths=[560])
        disc_box.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FCA5A5")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(disc_box)

        doc.build(story)
