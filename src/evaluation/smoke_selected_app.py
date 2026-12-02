"""One validation-image smoke check for selected inference and PDF output."""

from pathlib import Path

import pandas as pd

from src.inference.pipeline import MRIAnalysisEngine
from src.inference.report_generator import generate_pdf_report

ROOT = Path(__file__).resolve().parents[2]


def main():
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    validation = manifest[manifest.split == "validation"]
    image_path = ROOT / validation.iloc[0].image_path
    result = MRIAnalysisEngine.get_instance().analyze(image_path.read_bytes(), filename=image_path.name)
    assert list(result["models"]) == ["selected"]
    model = result["models"]["selected"]
    assert abs(sum(model["probabilities"].values()) - 1) < 0.0001
    for key in ("heatmap_file", "overlay_file"):
        assert Path(model["visualizations"][key]).is_file()
    pdf_path = Path(result["run_dir"]) / "selected_model_report.pdf"
    generate_pdf_report(result, str(pdf_path))
    assert pdf_path.is_file() and pdf_path.stat().st_size > 10000
    print(f"run_dir={result['run_dir']}")
    print(f"predicted={model['predicted_class']} softmax={model['confidence_pct']}%")
    print(f"pdf={pdf_path}")


if __name__ == "__main__":
    main()
