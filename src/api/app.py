import os
import io
import hashlib
import re
import threading
from collections import deque
from PIL import Image, UnidentifiedImageError
import json
from pathlib import Path
import pandas as pd
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.inference.pipeline import MRIAnalysisEngine, CLASS_NAMES, CHECKPOINT_CONFIGS, RUNS_DIR, ROOT
from src.inference.report_generator import generate_pdf_report

app = FastAPI(
    title="BrainX MRI Analysis API",
    description="Validation-selected Brain MRI image classification and exploratory Grad-CAM",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global engine and history store
engine: Optional[MRIAnalysisEngine] = None
history_store = deque(maxlen=25)
report_lock = threading.Lock()
MAX_BYTES = 10 * 1024 * 1024


@app.on_event("startup")
def startup_event():
    global engine
    print("[API] Starting BrainX Inference Service...")
    engine = MRIAnalysisEngine.get_instance()
    print("[API] Engine loaded and ready.")


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "checkout_id": hashlib.sha256(os.path.normcase(str(ROOT)).encode()).hexdigest(),
        "pid": os.getpid(),
        "engine_ready": engine is not None,
        "device": str(engine.device) if engine else "uninitialized",
        "models_loaded": list(engine.models) if engine else [],
        "reference_models_loaded": list(engine.reference_cams) if engine else [],
    }


@app.get("/api/metrics")
def get_research_metrics():
    """Expose the loaded model's validation metrics and test-set provenance."""
    cfg = CHECKPOINT_CONFIGS["selected"]
    return {
        "dataset_size": 6400,
        "split_counts": {"train": 4480, "validation": 960, "test": 960},
        "test_set_status": "previously consulted internal test set",
        "subject_overlap": "unknown; subject IDs unavailable",
        "classes": CLASS_NAMES,
        "selected_model": {
            "name": cfg["name"],
            "checkpoint": cfg["checkpoint"],
            "preprocessing": cfg["preprocessing"],
            "imbalance_strategy": cfg["imbalance_strategy"],
            "validation_accuracy": cfg["validation_accuracy"],
            "validation_macro_f1": cfg["validation_macro_f1"],
            "validation_balanced_accuracy": cfg["validation_balanced_accuracy"],
            "score_type": "uncalibrated_softmax",
        },
    }


@app.get("/api/download-phase1-report")
def download_phase1_report():
    """Serves the master BrainScope-XAI Phase 1 Academic Report PDF."""
    pdf_path = ROOT / "BrainX-XAI_Phase1.pdf"
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="Master Phase 1 Academic Report PDF not found.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename="BrainX-XAI_Phase1_Academic_Report.pdf"
    )


@app.get("/api/sample-images")
def get_sample_images():
    """Provides validation samples without further consulting test images."""
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    validation = manifest[manifest["split"] == "validation"]
    class_folders = {
        "Mild Demented": "Mild_Demented",
        "Moderate Demented": "Moderate_Demented",
        "Non Demented": "Non_Demented",
        "Very Mild Demented": "Very_Mild_Demented"
    }

    samples = []
    for c_name, folder in class_folders.items():
        files = [str(ROOT / p) for p in validation[validation["class_name"] == folder]["image_path"].head(3)]
        if files:
            for idx, f in enumerate(files):
                fname = os.path.basename(f)
                b64_thumb = ""
                try:
                    with open(f, "rb") as img_f:
                        import base64
                        b64_thumb = "data:image/jpeg;base64," + base64.b64encode(img_f.read()).decode("utf-8")
                except Exception:
                    pass

                samples.append({
                    "id": f"{folder}_{idx}",
                    "filename": fname,
                    "class_name": c_name,
                    "path": f,
                    "thumbnail_b64": b64_thumb
                })
    return samples


class SampleAnalysisRequest(BaseModel):
    sample_path: str


@app.post("/api/analyze-sample")
def analyze_sample(req: SampleAnalysisRequest):
    """Analyzes a fixed validation gallery sample."""
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    allowed = {str((ROOT / p).resolve()) for p in manifest.loc[manifest["split"] == "validation", "image_path"]}
    requested = str(Path(req.sample_path).resolve())
    if requested not in allowed:
        raise HTTPException(status_code=403, detail="Only validation gallery samples may be analyzed by path. Upload other images directly.")
    if not os.path.exists(requested):
        raise HTTPException(status_code=404, detail="Sample image not found on disk.")

    with open(requested, "rb") as f:
        image_bytes = f.read()

    fname = os.path.basename(requested)
    result = engine.analyze(image_bytes, filename=fname)

    # Save to history
    history_store.appendleft({
        "run_id": result["run_id"],
        "timestamp": result["timestamp"],
        "filename": result["filename"],
        "agreement": result["agreement"]["status"],
        "consensus_class": result["agreement"]["consensus_class"],
        "run_dir": result["run_dir"]
    })

    return result


@app.post("/api/analyze")
async def analyze_uploaded_mri(file: UploadFile = File(...)):
    """Validate a JPEG or PNG before selected-model inference."""
    # 1. Validate file format
    allowed_exts = {".png", ".jpg", ".jpeg"}
    ext = os.path.splitext(file.filename or '')[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Please upload a PNG, JPG, or JPEG brain MRI image."
        )

    # 2. Read bytes
    try:
        contents = await file.read(MAX_BYTES + 1)
        if len(contents) > MAX_BYTES:
            raise HTTPException(413, 'Image exceeds the 10 MiB upload limit.')
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in ('PNG', 'JPEG'):
                raise HTTPException(400, 'Image content must be PNG or JPEG.')
            if image.width * image.height > 16000000:
                raise HTTPException(413, 'Image exceeds the 16 megapixel limit.')
            image.verify()
        with Image.open(io.BytesIO(contents)) as image:
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(400, 'Cannot read image: empty, unsupported or corrupted file.') from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, 'Image exceeds the 16 megapixel limit.') from exc
    finally:
        await file.close()

    # 3. Execute analysis
    try:
        from starlette.concurrency import run_in_threadpool
        result = await run_in_threadpool(engine.analyze, contents, filename=file.filename)
    except ValueError as exc:
        raise HTTPException(400, 'Cannot decode the uploaded image.') from exc

    # 4. Save to session history
    history_store.appendleft({
        "run_id": result["run_id"],
        "timestamp": result["timestamp"],
        "filename": result["filename"],
        "agreement": result["agreement"]["status"],
        "consensus_class": result["agreement"]["consensus_class"],
        "run_dir": result["run_dir"]
    })

    return result


@app.get("/api/report/{run_id}")
def download_pdf_report(run_id: str):
    """Generates and serves a comprehensive PDF analysis report."""
    if not re.fullmatch(r'run_\d+_[0-9a-f]+', run_id):
        raise HTTPException(404, 'Analysis run not found.')
    run_dir = os.path.join(RUNS_DIR, run_id)
    if not os.path.exists(run_dir):
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    pdf_path = os.path.join(run_dir, f"{run_id}_report.pdf")

    # If PDF already generated, serve it
    if os.path.exists(pdf_path):
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=f"BrainX_Analysis_{run_id}.pdf"
        )

    analysis_path = Path(run_dir) / "analysis.json"
    if not analysis_path.is_file():
        raise HTTPException(status_code=404, detail="Run analysis record not found.")
    analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))

    with report_lock:
        if not os.path.isfile(pdf_path):
            partial = Path(pdf_path + '.tmp')
            try:
                generate_pdf_report(analysis_data, str(partial))
                partial.replace(pdf_path)
            finally:
                partial.unlink(missing_ok=True)

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"BrainX_Analysis_{run_id}.pdf"
    )


@app.get("/api/history")
def get_analysis_history():
    """Returns recent analysis runs performed in this server session."""
    return list(history_store)


# Mount static assets for run results, evaluations, gradcam, and comparisons
RUNS_DIR.mkdir(parents=True, exist_ok=True)
if os.path.exists(RUNS_DIR):
    app.mount("/results/app_runs", StaticFiles(directory=RUNS_DIR), name="app_runs")

comparison_dir = ROOT / 'results/comparison'
if os.path.exists(comparison_dir):
    app.mount("/results/comparison", StaticFiles(directory=comparison_dir), name="comparison")

eval_dir = ROOT / 'results/evaluation'
if os.path.exists(eval_dir):
    app.mount("/results/evaluation", StaticFiles(directory=eval_dir), name="evaluation")

gradcam_dir = ROOT / 'results/gradcam'
if os.path.exists(gradcam_dir):
    app.mount("/results/gradcam", StaticFiles(directory=gradcam_dir), name="gradcam")

# Mount frontend directory
frontend_dir = ROOT / 'frontend'
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
