import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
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
_gt_lock = threading.Lock()
_gt_static_cache: Optional[dict[str, dict]] = None
_gt_test2_cache: Optional[dict[str, dict]] = None
_gt_test2_mtime: float = -1.0
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000

_FOLDER_TO_CLASS = {
    "Mild_Demented": "Mild Demented",
    "Moderate_Demented": "Moderate Demented",
    "Non_Demented": "Non Demented",
    "Very_Mild_Demented": "Very Mild Demented",
}


def _load_test2_index() -> dict[str, dict]:
    key_csv = ROOT / "test_2" / "ANSWER_KEY.csv"
    if not key_csv.is_file():
        return {}
    global _gt_test2_cache, _gt_test2_mtime
    mtime = key_csv.stat().st_mtime
    with _gt_lock:
        if _gt_test2_cache is not None and _gt_test2_mtime == mtime:
            return _gt_test2_cache
        idx: dict[str, dict] = {}
        with key_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sha = str(row.get("sha256", "")).strip().lower()
                raw_cls = str(row.get("true_class", "")).strip()
                expected_cls = _FOLDER_TO_CLASS.get(raw_cls, raw_cls.replace("_", " "))
                rel_orig = str(row.get("original_labeled_path", "")).strip()
                orig_name = Path(rel_orig).name if rel_orig else str(row.get("oasis_id", ""))
                oasis_id = str(row.get("oasis_id", "")).strip()
                cdr = str(row.get("cdr", "")).strip()
                mmse = str(row.get("mmse", "")).strip()
                meta_bits = [b for b in [oasis_id, f"CDR {cdr}" if cdr else "", f"MMSE {mmse}" if mmse and mmse != "NA" else ""] if b]
                if sha and expected_cls:
                    idx[sha] = {
                        "expected_class": expected_cls,
                        "original_filename": orig_name,
                        "original_path": f"test_2/{rel_orig}" if rel_orig else "test_2/",
                        "source_dataset": f"test_2 (External OASIS-1 · {' · '.join(meta_bits)})" if meta_bits else "test_2 (External OASIS-1)",
                    }
        _gt_test2_cache = idx
        _gt_test2_mtime = mtime
        return _gt_test2_cache


def _load_static_gt_index() -> dict[str, dict]:
    global _gt_static_cache
    with _gt_lock:
        if _gt_static_cache is not None:
            return _gt_static_cache
        idx: dict[str, dict] = {}
        # 1. Index test_images/<Class> subfolders first so canonical sample names win over QuickTest aliases
        test_img_dir = ROOT / "test_images"
        if test_img_dir.is_dir():
            for folder_name, cls_name in _FOLDER_TO_CLASS.items():
                sub = test_img_dir / folder_name
                if not sub.is_dir():
                    continue
                for p in sorted(sub.iterdir()):
                    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        sha = hashlib.sha256(p.read_bytes()).hexdigest()
                        idx.setdefault(sha, {
                            "expected_class": cls_name,
                            "original_filename": p.name,
                            "original_path": f"test_images/{folder_name}/{p.name}",
                            "source_dataset": "test_images (Local Demo Folder)",
                        })
        # 2. Index Dataset/splits/splits.csv lazily by SHA-256
        splits_csv = ROOT / "Dataset" / "splits" / "splits.csv"
        if splits_csv.is_file():
            split_labels = {
                "validation": "Dataset (Validation Split)",
                "train": "Dataset (Training Split)",
                "test": "Dataset (Internal Test Split)",
            }
            with splits_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    rel_path = str(row.get("image_path", "")).strip()
                    raw_cls = str(row.get("class_name", "")).strip()
                    sp_name = str(row.get("split", "")).strip()
                    full_p = ROOT / rel_path
                    if not rel_path or not full_p.is_file():
                        continue
                    sha = hashlib.sha256(full_p.read_bytes()).hexdigest()
                    expected_cls = _FOLDER_TO_CLASS.get(raw_cls, raw_cls.replace("_", " "))
                    idx.setdefault(sha, {
                        "expected_class": expected_cls,
                        "original_filename": full_p.name,
                        "original_path": rel_path.replace("\\", "/"),
                        "source_dataset": split_labels.get(sp_name, f"Dataset ({sp_name})"),
                    })
        _gt_static_cache = idx
        return _gt_static_cache


def _resolve_ground_truth(image_bytes: bytes, uploaded_filename: str, predicted_class: str) -> dict:
    sha = hashlib.sha256(image_bytes).hexdigest()
    match = _load_test2_index().get(sha) or _load_static_gt_index().get(sha)
    if not match:
        return {
            "known": False,
            "is_correct": None,
            "status": "unlabeled",
            "status_label": "No Answer Key (Unlabeled)",
            "predicted_class": predicted_class,
            "expected_class": None,
            "uploaded_filename": uploaded_filename,
            "original_filename": "Not in local dataset",
            "original_path": "External / unlabeled upload",
            "source_dataset": "Unlabeled upload (no ground truth on file)",
            "match_method": "none",
        }
    expected_class = match["expected_class"]
    is_correct = expected_class == predicted_class
    return {
        "known": True,
        "is_correct": is_correct,
        "status": "correct" if is_correct else "incorrect",
        "status_label": "Correct" if is_correct else "Prediction Failure",
        "predicted_class": predicted_class,
        "expected_class": expected_class,
        "uploaded_filename": uploaded_filename,
        "original_filename": match["original_filename"],
        "original_path": match["original_path"],
        "source_dataset": match["source_dataset"],
        "match_method": "sha256_exact",
    }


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
    pred_cls = (result.get("models") or {}).get("baseline", {}).get("predicted_class", "")
    result["ground_truth_verification"] = _resolve_ground_truth(image_bytes, os.path.basename(requested), pred_cls)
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

    pred_cls = (result.get("models") or {}).get("baseline", {}).get("predicted_class", "")
    result["ground_truth_verification"] = _resolve_ground_truth(
        contents, file.filename or "uploaded_mri.jpg", pred_cls
    )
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

    pdf_path = run_dir / f"{run_id}_onepage_v2.pdf"
    if pdf_path.is_file():
        return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"BrainScope_Report_{run_id}.pdf")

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

    return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"BrainScope_Report_{run_id}.pdf")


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


STAGE08_DIR = ROOT / "results" / "continuation" / "stage08_gradcam_validation_2026-12-07"
STAGE08_ROW_BOUNDS = {
    "VAL_MOD_OK_1": (0, 40, 474),
    "VAL_MILD_OK_1": (1, 478, 918),
    "VAL_NON_OK_1": (2, 922, 1362),
    "VAL_VM_OK_1": (3, 1366, 1808),
    "VAL_MILD_DIFF": (4, 1810, 2249),
    "VAL_VM_DIFF": (5, 2252, 2695),
    "VAL_VM_ERR": (6, 2697, 3139),
    "VAL_NON_ERR": (7, 3141, 3580),
}
_stage08_strip_cache: dict[str, bytes] = {}


def _sanitize_json_numbers(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, list):
        return [_sanitize_json_numbers(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    return obj


STAGE08_HUMAN_META = {
    "VAL_MOD_OK_1": {
        "display_title": "Case 1 · Moderate Dementia Slice",
        "category_label": "Both Models Correct",
        "plain_summary": "High confidence (100% uncalibrated). Switching target from Moderate to Non-Demented flips the heatmap away (r = -0.467), proving class sensitivity.",
    },
    "VAL_MILD_OK_1": {
        "display_title": "Case 2 · Mild Dementia Slice",
        "category_label": "Both Models Correct",
        "plain_summary": "Predicted Mild Demented (99.7%). Randomizing all model weights makes Grad-CAM go blank (NaN), confirming dependence on learned parameters.",
    },
    "VAL_NON_OK_1": {
        "display_title": "Case 3 · Healthy / Non-Demented Slice",
        "category_label": "Both Models Correct",
        "plain_summary": "Predicted Non-Demented (93.9%). Breaking the final layer drops heatmap correlation near zero (r = -0.018).",
    },
    "VAL_VM_OK_1": {
        "display_title": "Case 4 · Very Mild Dementia Slice",
        "category_label": "Both Models Correct",
        "plain_summary": "Predicted Very Mild (93.3%). Partial overlap after final-layer randomization (r = 0.519) reflects coarse 7x7 early-edge anatomy.",
    },
    "VAL_MILD_DIFF": {
        "display_title": "Case 5 · Mild Dementia Fixed by ±5° Tilt",
        "category_label": "Augmentation Fixed Error",
        "plain_summary": "Unrotated baseline misclassified this Mild slice as Non-Demented, whereas the ±5° rotated model shifted attention (r = 0.257) and predicted Mild correctly.",
    },
    "VAL_VM_DIFF": {
        "display_title": "Case 6 · Very Mild Fixed by ±5° Tilt",
        "category_label": "Augmentation Fixed Error",
        "plain_summary": "Unrotated model predicted Non-Demented, whereas ±5° rotated model reversed its focus map (r = -0.215) to classify Very Mild accurately (99.98%).",
    },
    "VAL_VM_ERR": {
        "display_title": "Case 7 · Borderline Very Mild Error Case",
        "category_label": "Selected Model Misclassified",
        "plain_summary": "True Very Mild was mispredicted as Mild (72.5%). Asking Grad-CAM for Very Mild reverses the focus pattern (r = -0.541), showing competing class cues.",
    },
    "VAL_NON_ERR": {
        "display_title": "Case 8 · Borderline Non-Demented Error Case",
        "category_label": "Both Models Misclassified",
        "plain_summary": "Shared Stage 1 mistake where both unrotated and ±5° models predicted Very Mild (94.6%), illustrating Non-Demented vs. Very Mild stage overlap.",
    },
}


@app.get("/api/xai/stage08")
def get_xai_stage08_audit():
    """Return sanitized Stage 08 Grad-CAM sanity & Adebayo audit records (validation split only)."""
    results_file = STAGE08_DIR / "gradcam_sanity_results.json"
    if not results_file.is_file():
        raise HTTPException(status_code=404, detail="Stage 08 Grad-CAM audit JSON not found.")
    raw_text = results_file.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    clean = _sanitize_json_numbers(parsed)
    for rec in clean.get("records", []):
        sid = str(rec.get("sample_id", ""))
        meta = STAGE08_HUMAN_META.get(sid, {})
        rec["display_title"] = meta.get("display_title", sid)
        rec["category_label"] = meta.get("category_label", rec.get("category", ""))
        rec["plain_summary"] = meta.get("plain_summary", "")
        rec["has_visual_strip"] = sid in STAGE08_ROW_BOUNDS
        rec["strip_url"] = f"/api/xai/stage08-strip/{sid}" if sid in STAGE08_ROW_BOUNDS else None
    clean["panel_available"] = (STAGE08_DIR / "gradcam_sanity_panel.png").is_file()
    return clean


@app.get("/api/xai/stage08-strip/{sample_id}")
def get_xai_stage08_strip(sample_id: str):
    """Serve clean header+row visual crop from Stage 08 panel for interactive case explorer."""
    if sample_id not in STAGE08_ROW_BOUNDS:
        raise HTTPException(status_code=404, detail="Unknown Stage 08 case ID.")
    cached = _stage08_strip_cache.get(sample_id)
    if cached is not None:
        return Response(content=cached, media_type="image/jpeg")

    panel_path = STAGE08_DIR / "gradcam_sanity_panel.png"
    if not panel_path.is_file():
        raise HTTPException(status_code=404, detail="Stage 08 visualization panel missing.")

    _, y0, y1 = STAGE08_ROW_BOUNDS[sample_id]
    with Image.open(panel_path) as panel_img:
        w, h = panel_img.size
        hdr = panel_img.crop((0, 4, w, min(42, h)))
        row = panel_img.crop((0, max(0, y0), w, min(h, y1)))
        pad = 6
        stitched = Image.new("RGB", (w, hdr.height + pad + row.height), (255, 255, 255))
        stitched.paste(hdr.convert("RGB"), (0, 0))
        stitched.paste(row.convert("RGB"), (0, hdr.height + pad))
        buf = io.BytesIO()
        stitched.save(buf, format="JPEG", quality=91)
        data = buf.getvalue()

    _stage08_strip_cache[sample_id] = data
    return Response(content=data, media_type="image/jpeg")


@app.post("/api/xai/deep-inspect/{run_id}")
async def inspect_live_run_xai(run_id: str):
    """Run read-only per-seed, counterfactual 4-class, and HE/CLAHE XAI breakdown for a saved run."""
    if not re.fullmatch(r"run_\d+_[0-9a-f]+", run_id):
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    run_dir = (RUNS_DIR / run_id).resolve()
    if not str(run_dir).startswith(str(RUNS_DIR.resolve())) or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    raw_img = run_dir / "original_raw.png"
    if not raw_img.is_file():
        raise HTTPException(status_code=404, detail="Original scan artifact missing for this run.")

    active_engine = _require_verified_ensemble_engine()
    return await run_in_threadpool(active_engine.inspect_deep_xai, raw_img.read_bytes(), run_id)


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
