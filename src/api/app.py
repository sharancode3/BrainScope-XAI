import base64
import hashlib
import io
import json
import os
import re
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from src.inference.input_pipeline import CLASS_NAMES
from src.inference.pipeline import (
    CHECKPOINT_CONFIGS,
    ENSEMBLE_METHOD,
    ENSEMBLE_SEEDS,
    INTERNAL_TEST_LABEL,
    INTERNAL_TEST_RESULT,
    MRIAnalysisEngine,
    ROOT,
    RUNS_DIR,
    VALIDATION_RESULT_LABEL,
)
from src.inference.report_generator import generate_pdf_report

app = FastAPI(
    title="BrainScope-XAI Ensemble Research API (Isolated Stage 20 Candidate)",
    description="Verified 3-seed Stage 15 ResNet-18 probability-averaged ensemble with uncalibrated softmax scores and non-voting HE/CLAHE references.",
    version="2.1.0-stage20",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_stale_frontend_cache(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path or "/"
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

engine: Optional[MRIAnalysisEngine] = None
startup_error: Optional[str] = None
history_store = deque(maxlen=25)
report_lock = threading.Lock()
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000


@app.on_event("startup")
def startup_event():
    global engine, startup_error
    print("[API] Starting BrainScope-XAI Stage 20 Ensemble Service...")
    startup_error = None
    try:
        engine = MRIAnalysisEngine.get_instance()
        print("[API] Verified 3-seed ensemble engine loaded and ready.")
    except Exception as exc:
        engine = None
        startup_error = f"Ensemble startup verification failed: {exc}"
        raise


def _require_verified_ensemble_engine() -> MRIAnalysisEngine:
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "Stage 15 3-seed ensemble engine not initialized.",
        )
    if (
        not getattr(engine, "ensemble_loaded", False)
        or sorted(getattr(engine, "ensemble_models", {}).keys()) != list(ENSEMBLE_SEEDS)
    ):
        raise HTTPException(
            status_code=503,
            detail=getattr(engine, "ensemble_error", None)
            or "Stage 15 3-seed ensemble is incomplete or unverified; single-model fallback is prohibited.",
        )
    return engine


@app.get("/api/health")
def health_check():
    ens_ok = (
        engine is not None
        and getattr(engine, "ensemble_loaded", False)
        and sorted(getattr(engine, "ensemble_models", {}).keys()) == list(ENSEMBLE_SEEDS)
    )
    return {
        "status": "healthy" if ens_ok else "ensemble_unavailable",
        "checkout_id": hashlib.sha256(os.path.normcase(str(ROOT)).encode()).hexdigest(),
        "pid": os.getpid(),
        "engine_ready": ens_ok,
        "ensemble": True,
        "ensemble_loaded": bool(ens_ok),
        "ensemble_method": ENSEMBLE_METHOD,
        "ensemble_seeds": list(ENSEMBLE_SEEDS),
        "checkpoint_hashes": dict(engine.verified_checkpoint_hashes) if ens_ok else {},
        "ensemble_error": getattr(engine, "ensemble_error", startup_error) if not ens_ok else None,
        "device": str(engine.device) if engine else "uninitialized",
        "primary_model": "baseline" if ens_ok else None,
        "models_loaded": list(engine.models.keys()) if ens_ok else [],
        "reference_models_loaded": list(engine.reference_cams.keys()) if ens_ok else [],
        "reference_errors": dict(engine.reference_errors) if ens_ok else {},
        "calibrated": False,
        "score_type": "uncalibrated_softmax",
    }


@app.get("/api/metrics")
def get_research_metrics():
    """Return provenance-verified validation & previously consulted internal test metrics for the Stage 15 ensemble."""
    primary_cfg = CHECKPOINT_CONFIGS["baseline"]
    hashes = (
        dict(engine.verified_checkpoint_hashes)
        if engine and getattr(engine, "verified_checkpoint_hashes", None)
        else dict(primary_cfg["checkpoint_hashes"])
    )

    ensemble_summary = {
        "id": "baseline",
        "canonical_id": "ensemble",
        "role": "selected_primary_ensemble",
        "name": primary_cfg["name"],
        "ensemble": True,
        "ensemble_method": ENSEMBLE_METHOD,
        "ensemble_seeds": list(ENSEMBLE_SEEDS),
        "checkpoint_hashes": hashes,
        "checkpoint_sha256s": hashes,
        "preprocessing": primary_cfg["preprocessing"],
        "validation_result": VALIDATION_RESULT_LABEL,
        "internal_test_result": INTERNAL_TEST_RESULT,
        "internal_test_label": INTERNAL_TEST_LABEL,
        "evaluation_split": VALIDATION_RESULT_LABEL,
        "accuracy": round(primary_cfg["validation_accuracy"], 4),
        "macro_f1": round(primary_cfg["validation_macro_f1"], 4),
        "balanced_accuracy": round(primary_cfg["validation_balanced_accuracy"], 4),
        "validation_accuracy": primary_cfg["validation_accuracy"],
        "validation_macro_f1": primary_cfg["validation_macro_f1"],
        "validation_balanced_accuracy": primary_cfg["validation_balanced_accuracy"],
        "internal_test_accuracy": primary_cfg["internal_test_accuracy"],
        "internal_test_macro_f1": primary_cfg["internal_test_macro_f1"],
        "internal_test_balanced_accuracy": primary_cfg["internal_test_balanced_accuracy"],
        "external_clinical_validation": False,
        "independent_confirmation": False,
        "calibrated": False,
        "score_type": "uncalibrated_softmax",
        "score_label": "uncalibrated",
    }

    return {
        "dataset_size": 6400,
        "total_dataset_size": 6400,
        "validation_set_size": 960,
        "test_set_size": 960,
        "split_counts": {"train": 4480, "validation": 960, "test": 960},
        "ensemble": True,
        "ensemble_method": ENSEMBLE_METHOD,
        "ensemble_seeds": list(ENSEMBLE_SEEDS),
        "checkpoint_hashes": hashes,
        "validation_result": VALIDATION_RESULT_LABEL,
        "internal_test_result": INTERNAL_TEST_RESULT,
        "internal_test_label": INTERNAL_TEST_LABEL,
        "test_set_status": INTERNAL_TEST_LABEL,
        "subject_overlap": "unknown; patient/subject IDs unavailable in image manifest",
        "external_clinical_validation": False,
        "independent_confirmation": False,
        "calibrated": False,
        "score_type": "uncalibrated_softmax",
        "score_label": "uncalibrated",
        "classes": list(CLASS_NAMES),
        "selected_model": ensemble_summary,
        "models": [
            ensemble_summary,
            {
                "id": "he",
                "role": "reference_non_voting",
                "name": CHECKPOINT_CONFIGS["he"]["name"],
                "checkpoint": CHECKPOINT_CONFIGS["he"]["checkpoint"],
                "preprocessing": CHECKPOINT_CONFIGS["he"]["preprocessing"],
                "benchmark_status": "unlinked_provenance_no_hardcoded_metric",
                "evaluation_split": CHECKPOINT_CONFIGS["he"]["benchmark_scope"],
                "accuracy": None,
                "macro_f1": None,
                "score_type": "uncalibrated_softmax",
            },
            {
                "id": "clahe",
                "role": "reference_non_voting",
                "name": CHECKPOINT_CONFIGS["clahe"]["name"],
                "checkpoint": CHECKPOINT_CONFIGS["clahe"]["checkpoint"],
                "preprocessing": CHECKPOINT_CONFIGS["clahe"]["preprocessing"],
                "benchmark_status": "unlinked_provenance_no_hardcoded_metric",
                "evaluation_split": CHECKPOINT_CONFIGS["clahe"]["benchmark_scope"],
                "accuracy": None,
                "macro_f1": None,
                "score_type": "uncalibrated_softmax",
            },
        ],
    }


@app.get("/api/download-phase1-report")
def download_phase1_report():
    pdf_path = ROOT / "BrainX-XAI_Phase1.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Master Phase 1 Academic Report PDF not found.")
    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename="BrainX-XAI_Phase1_Academic_Report.pdf",
    )


@app.get("/api/sample-images")
def get_sample_images():
    """Return representative validation-split samples only (never exposing test-split paths)."""
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    validation = manifest[manifest["split"] == "validation"]
    class_folders = {
        "Mild Demented": "Mild_Demented",
        "Moderate Demented": "Moderate_Demented",
        "Non Demented": "Non_Demented",
        "Very Mild Demented": "Very_Mild_Demented",
    }

    samples = []
    for c_name, folder in class_folders.items():
        files = [str(ROOT / p) for p in validation[validation["class_name"] == folder]["image_path"].head(3)]
        for idx, f in enumerate(files):
            fname = os.path.basename(f)
            b64_thumb = ""
            try:
                with open(f, "rb") as img_f:
                    b64_thumb = "data:image/jpeg;base64," + base64.b64encode(img_f.read()).decode("utf-8")
            except OSError:
                pass
            samples.append({
                "id": f"{folder}_{idx}",
                "filename": fname,
                "class_name": c_name,
                "split": "validation",
                "path": f,
                "thumbnail_b64": b64_thumb,
            })
    return samples


class SampleAnalysisRequest(BaseModel):
    sample_path: str


def _record_history(result: dict):
    history_store.appendleft({
        "run_id": result["run_id"],
        "timestamp": result["timestamp"],
        "filename": result["filename"],
        "agreement": result["agreement"]["status"],
        "consensus_class": result["agreement"]["consensus_class"],
        "run_dir": result["run_dir"],
    })


@app.post("/api/analyze-sample")
def analyze_sample(req: SampleAnalysisRequest):
    """Analyze a fixed validation-gallery sample through the verified 3-seed ensemble."""
    active_engine = _require_verified_ensemble_engine()
    manifest = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
    allowed = {str((ROOT / p).resolve()) for p in manifest.loc[manifest["split"] == "validation", "image_path"]}
    requested = str(Path(req.sample_path).resolve())
    if requested not in allowed:
        raise HTTPException(
            status_code=403,
            detail="Only validation gallery samples may be analyzed by path. Upload other images directly.",
        )
    if not os.path.isfile(requested):
        raise HTTPException(status_code=404, detail="Sample image not found on disk.")

    with open(requested, "rb") as f:
        image_bytes = f.read()

    try:
        result = active_engine.analyze(image_bytes, filename=os.path.basename(requested))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _record_history(result)
    return result


@app.post("/api/analyze")
async def analyze_uploaded_mri(file: UploadFile = File(...)):
    """Validate uploaded PNG/JPEG (max 10 MiB / 16 MP) and execute verified 3-seed ensemble inference."""
    active_engine = _require_verified_ensemble_engine()
    allowed_exts = {".png", ".jpg", ".jpeg"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Please upload a PNG, JPG, or JPEG brain MRI image.",
        )

    try:
        contents = await file.read(MAX_BYTES + 1)
        if len(contents) < 100:
            raise ValueError("Uploaded file is empty or too small.")
        if len(contents) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB upload limit.")
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise HTTPException(status_code=400, detail="Image content must be PNG or JPEG.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Image exceeds the 16 megapixel limit.")
            image.verify()
        with Image.open(io.BytesIO(contents)) as image:
            image.load()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="Image exceeds the 16 megapixel limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Cannot read image: empty, unsupported or corrupted file.") from exc
    finally:
        await file.close()

    try:
        result = await run_in_threadpool(active_engine.analyze, contents, filename=file.filename or "uploaded_mri.jpg")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Cannot decode the uploaded image.") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _record_history(result)
    return result


@app.get("/api/report/{run_id}")
def download_pdf_report(run_id: str):
    """Generate (atomically under lock) and serve per-run PDF report."""
    if not re.fullmatch(r"run_\d+_[0-9a-f]+", run_id):
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    run_dir = (RUNS_DIR / run_id).resolve()
    if not str(run_dir).startswith(str(RUNS_DIR.resolve())) or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    pdf_path = run_dir / f"{run_id}_report.pdf"
    if pdf_path.is_file():
        return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"BrainX_Analysis_{run_id}.pdf")

    analysis_path = run_dir / "analysis.json"
    if analysis_path.is_file():
        analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
    else:
        raw_img = run_dir / "original_raw.png"
        if not raw_img.is_file():
            raise HTTPException(status_code=404, detail="Run analysis record not found.")
        active_engine = _require_verified_ensemble_engine()
        matched = next((item for item in history_store if item["run_id"] == run_id), None)
        fname = matched["filename"] if matched else "brain_mri.png"
        analysis_data = active_engine.analyze(raw_img.read_bytes(), filename=fname)
        analysis_data["run_dir"] = str(run_dir)

    with report_lock:
        if not pdf_path.is_file():
            partial = Path(str(pdf_path) + ".tmp")
            try:
                generate_pdf_report(analysis_data, str(partial))
                partial.replace(pdf_path)
            finally:
                partial.unlink(missing_ok=True)

    return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"BrainX_Analysis_{run_id}.pdf")


@app.get("/api/history")
def get_analysis_history():
    return list(history_store)


@app.post("/api/open-run-folder")
def open_run_folder(req: dict = Body(...)):
    """Safely open a run directory inside RUNS_DIR."""
    run_id = req.get("run_id")
    if run_id:
        if not re.fullmatch(r"run_\d+_[0-9a-f]+", str(run_id)):
            raise HTTPException(status_code=400, detail="Invalid run_id.")
        target = (RUNS_DIR / run_id).resolve()
    else:
        target = RUNS_DIR.resolve()
    if not str(target).startswith(str(RUNS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Run folder not found.")
    try:
        os.startfile(str(target))
        return {"status": "success", "opened": str(target)}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


@app.get("/api/literature/status")
def literature_assistant_status():
    """Verify optional local offline Ollama + allowlisted index readiness without touching scans."""
    try:
        from src.literature.assistant import LiteratureAssistant

        return LiteratureAssistant().get_status()
    except Exception as exc:
        return {
            "available": False,
            "runtime": "ollama_loopback",
            "reason": f"Literature assistant module unavailable ({type(exc).__name__}: {exc}).",
            "persistence": "none_in_memory_only",
        }


class LiteratureQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=3, max_length=500)


@app.post("/api/literature/ask")
async def literature_assistant_ask(req: LiteratureQuestionRequest):
    """Answer a text-only research question strictly from curated papers and committed records."""
    try:
        from src.literature.assistant import AssistantUnavailableError, LiteratureAssistant

        assistant = LiteratureAssistant()
        return await run_in_threadpool(assistant.ask, req.question)
    except AssistantUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Local literature assistant failed: {exc}") from exc


RUNS_DIR.mkdir(parents=True, exist_ok=True)
if RUNS_DIR.is_dir():
    app.mount("/results/app_runs", StaticFiles(directory=str(RUNS_DIR)), name="app_runs")

for mount_name, rel in [("comparison", "results/comparison"), ("evaluation", "results/evaluation"), ("gradcam", "results/gradcam")]:
    target_dir = ROOT / rel
    if target_dir.is_dir():
        app.mount(f"/{rel}", StaticFiles(directory=str(target_dir)), name=mount_name)

frontend_dir = ROOT / "frontend"
if frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
