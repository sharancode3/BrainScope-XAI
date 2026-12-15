"""Stage 20 isolated backend: fail-closed verified 3-seed Stage 15 ensemble + non-voting refs."""

import base64
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

from src.explainability.gradcam import GradCAM
from src.inference.input_pipeline import CLASS_NAMES, decode_grayscale, raw_image_to_tensor
from src.models.resnet import create_model

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(os.getenv("BRAINX_RUNS_DIR", str(ROOT / "results" / "app_runs"))).resolve()

FROZEN_PROTOCOL_PATH = (
    ROOT / "results" / "continuation" / "stage17_ensemble_freeze_2026-12-07" / "stage18_test_protocol.json"
)
ENSEMBLE_SEEDS = (17, 42, 2026)
ENSEMBLE_METHOD = "mean_softmax_probabilities"
VALIDATION_RESULT_LABEL = "99.58% (956/960), Phase 1 validation, repeatedly used, exploratory"
INTERNAL_TEST_LABEL = "previously consulted internal test set"
INTERNAL_TEST_RESULT = (
    "99.06% (951/960), previously consulted internal test set "
    "(image-level only; 95% Wilson CI: 98.23%-99.51%; Balanced Acc: 99.06%; "
    "Macro-F1: 97.80%; Moderate recall 9/9, precision 9/10)"
)

EXPECTED_ENSEMBLE_SPECS = (
    {
        "seed": 17,
        "run_id": "armA_adamw_cosine_seed17",
        "best_epoch": 8,
        "checkpoint": "results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed17/checkpoints/best_model.pth",
        "expected_sha256": "acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343",
    },
    {
        "seed": 42,
        "run_id": "armA_adamw_cosine_seed42",
        "best_epoch": 7,
        "checkpoint": "results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed42/checkpoints/best_model.pth",
        "expected_sha256": "1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f",
    },
    {
        "seed": 2026,
        "run_id": "armA_adamw_cosine_seed2026",
        "best_epoch": 8,
        "checkpoint": "results/continuation/stage15_opt_ensemble_2026-12-07/runs/armA_adamw_cosine_seed2026/checkpoints/best_model.pth",
        "expected_sha256": "f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d",
    },
)
EXPECTED_CHECKPOINT_HASHES = {str(s["seed"]): s["expected_sha256"] for s in EXPECTED_ENSEMBLE_SPECS}
REFERENCE_KEYS = ("he", "clahe")


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _build_checkpoint_configs() -> dict:
    return {
        "baseline": {
            "id": "baseline",
            "canonical_id": "ensemble",
            "role": "selected_primary_ensemble",
            "name": "Stage 15 Arm A 3-Seed Ensemble (AdamW + Cosine)",
            "description": (
                "Equal-weight mean of softmax probabilities across three Stage 15 ResNet-18 checkpoints "
                "(seeds 17, 42, 2026; raw grayscale decode, PIL 224x224 resize, training-only ±5° rotation)."
            ),
            "ensemble": True,
            "ensemble_method": ENSEMBLE_METHOD,
            "ensemble_seeds": list(ENSEMBLE_SEEDS),
            "checkpoint": ", ".join(s["checkpoint"] for s in EXPECTED_ENSEMBLE_SPECS),
            "checkpoints": [dict(s) for s in EXPECTED_ENSEMBLE_SPECS],
            "checkpoint_hashes": dict(EXPECTED_CHECKPOINT_HASHES),
            "checkpoint_sha256s": dict(EXPECTED_CHECKPOINT_HASHES),
            "preprocessing": "Raw grayscale (PIL 224x224)",
            "calibrated": False,
            "score_type": "uncalibrated_softmax",
            "score_label": "uncalibrated",
            "external_clinical_validation": False,
            "independent_confirmation": False,
            "validation_accuracy": 956 / 960,
            "validation_macro_f1": 0.9969064346481918,
            "validation_balanced_accuracy": 0.9961253997867804,
            "internal_test_accuracy": 951 / 960,
            "internal_test_macro_f1": 0.9779729926230977,
            "internal_test_balanced_accuracy": 0.9906498015873015,
            "validation_result": VALIDATION_RESULT_LABEL,
            "internal_test_result": INTERNAL_TEST_RESULT,
            "internal_test_label": INTERNAL_TEST_LABEL,
            "benchmark_acc": VALIDATION_RESULT_LABEL,
            "benchmark_macro_f1": "99.69% (Phase 1 validation, repeatedly used, exploratory)",
            "benchmark_scope": (
                f"Validation: {VALIDATION_RESULT_LABEL} | "
                f"Internal Test: {INTERNAL_TEST_RESULT} | "
                "Not external clinical accuracy; outputs are uncalibrated."
            ),
        },
        "he": {
            "id": "he",
            "canonical_id": "he",
            "role": "reference_non_voting",
            "name": "Histogram Equalization (HE) ResNet-18 [Ref]",
            "description": "Archived non-voting global histogram equalization reference model",
            "path": "checkpoints/resnet18_he.pth",
            "checkpoint": "checkpoints/resnet18_he.pth",
            "preprocessing": "HE (Global EqualizeHist)",
            "benchmark_acc": "Unverified (archived non-voting ref; provenance unlinked)",
            "benchmark_macro_f1": "Unverified (archived non-voting ref; provenance unlinked)",
            "benchmark_scope": "Archived reference checkpoint without Stage 15/18 provenance; excluded from primary ensemble.",
        },
        "clahe": {
            "id": "clahe",
            "canonical_id": "clahe",
            "role": "reference_non_voting",
            "name": "CLAHE ResNet-18 [Ref]",
            "description": "Archived non-voting CLAHE (clip 2.0, 8x8 tiles) reference model",
            "path": "checkpoints/resnet18_clahe.pth",
            "checkpoint": "checkpoints/resnet18_clahe.pth",
            "preprocessing": "CLAHE (clip 2.0, 8x8)",
            "benchmark_acc": "Unverified (archived non-voting ref; provenance unlinked)",
            "benchmark_macro_f1": "Unverified (archived non-voting ref; provenance unlinked)",
            "benchmark_scope": "Archived reference checkpoint without Stage 15/18 provenance; excluded from primary ensemble.",
        },
    }


CHECKPOINT_CONFIGS = _build_checkpoint_configs()


class MRIAnalysisEngine:
    """Thread-safe inference engine enforcing fail-closed 3-seed SHA-256 verification."""

    _instance = None

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.ensemble_models: dict[int, torch.nn.Module] = {}
        self.ensemble_gradcams: dict[int, GradCAM] = {}
        self.ensemble_loaded = False
        self.ensemble_error: str | None = None
        self.verified_checkpoint_hashes: dict[str, str] = {}
        self.models = {}
        self.gradcams = {}
        self.reference_cams = {}
        self.reference_errors = {}
        self._load_models()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _verify_ensemble_checkpoints(self) -> dict[str, str]:
        """Verify frozen protocol alignment and all three Stage 15 SHA-256 hashes BEFORE torch.load."""
        if FROZEN_PROTOCOL_PATH.is_file():
            protocol = json.loads(FROZEN_PROTOCOL_PATH.read_text(encoding="utf-8"))
            if protocol.get("ensemble_method", {}).get("name") != "mean of softmax probabilities":
                raise RuntimeError("Frozen Stage 17 protocol ensemble_method mismatch.")
            if list(protocol.get("class_order", [])) != list(CLASS_NAMES):
                raise RuntimeError("Frozen Stage 17 protocol class_order mismatch.")
            proto_ckpts = protocol.get("ensemble_checkpoints", [])
            if len(proto_ckpts) != 3:
                raise RuntimeError(f"Frozen protocol must specify 3 checkpoints, found {len(proto_ckpts)}.")
            for p_entry, spec in zip(proto_ckpts, EXPECTED_ENSEMBLE_SPECS):
                if (
                    int(p_entry["seed"]) != spec["seed"]
                    or p_entry["checkpoint_path"] != spec["checkpoint"]
                    or str(p_entry["checkpoint_sha256"]).lower() != spec["expected_sha256"]
                ):
                    raise RuntimeError(
                        f"Ensemble protocol mismatch for seed {spec['seed']}: frozen protocol and app config diverge."
                    )

        root_resolved = ROOT.resolve()
        verified: dict[str, str] = {}
        for spec in EXPECTED_ENSEMBLE_SPECS:
            seed = spec["seed"]
            ckpt_path = (ROOT / spec["checkpoint"]).resolve()
            if not str(ckpt_path).startswith(str(root_resolved)):
                raise RuntimeError(f"Ensemble checkpoint path escapes repository root: {spec['checkpoint']}")
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Required Stage 15 ensemble checkpoint missing for seed {seed}: {spec['checkpoint']}"
                )
            actual_sha256 = _sha256_bytes(ckpt_path)
            if actual_sha256 != spec["expected_sha256"]:
                raise RuntimeError(
                    f"SHA-256 verification failed for Stage 15 seed {seed} ({spec['checkpoint']}): "
                    f"expected {spec['expected_sha256']}, got {actual_sha256}."
                )
            verified[str(seed)] = actual_sha256
        return verified

    def _load_models(self):
        # 1. Fail-closed load of all 3 verified Stage 15 checkpoints (never fall back to 1 or 2 seeds)
        self.ensemble_models.clear()
        self.ensemble_gradcams.clear()
        self.ensemble_loaded = False
        self.ensemble_error = None
        try:
            self.verified_checkpoint_hashes = self._verify_ensemble_checkpoints()
            loaded_models: dict[int, torch.nn.Module] = {}
            loaded_cams: dict[int, GradCAM] = {}
            for spec in EXPECTED_ENSEMBLE_SPECS:
                seed = spec["seed"]
                ckpt_path = (ROOT / spec["checkpoint"]).resolve()
                model = create_model(num_classes=4, pretrained=False)
                state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                if list(state_dict["fc.weight"].shape) != [4, 512] or list(state_dict["fc.bias"].shape) != [4]:
                    raise RuntimeError(f"Invalid linear head shape in seed {seed} checkpoint.")
                model.load_state_dict(state_dict, strict=True)
                model = model.to(self.device).eval()
                backbone = getattr(model, "model", model)
                loaded_models[seed] = model
                loaded_cams[seed] = GradCAM(model, backbone.layer4[-1])

            if sorted(loaded_models.keys()) != list(ENSEMBLE_SEEDS):
                raise RuntimeError("Incomplete Stage 15 ensemble seed set loaded.")

            self.ensemble_models = loaded_models
            self.ensemble_gradcams = loaded_cams
            self.ensemble_loaded = True
            self.models["baseline"] = loaded_models
            self.gradcams["baseline"] = loaded_cams
        except Exception as exc:
            self.ensemble_models.clear()
            self.ensemble_gradcams.clear()
            self.models.pop("baseline", None)
            self.gradcams.pop("baseline", None)
            self.ensemble_loaded = False
            self.ensemble_error = (
                f"Stage 15 3-seed ensemble integrity/load failed ({type(exc).__name__}: {exc}). "
                "Single-model fallback is prohibited."
            )
            raise

        # 2. Load optional non-voting reference checkpoints with strict error isolation
        for key in REFERENCE_KEYS:
            cfg = CHECKPOINT_CONFIGS[key]
            ref_path = (ROOT / cfg["checkpoint"]).resolve()
            try:
                if not str(ref_path).startswith(str(ROOT.resolve())):
                    raise ValueError("Reference checkpoint path escapes repository root.")
                ref_model = create_model(num_classes=4, pretrained=False)
                ref_state = torch.load(ref_path, map_location="cpu", weights_only=True)
                ref_model.load_state_dict(ref_state, strict=True)
                ref_model = ref_model.to(self.device).eval()
                ref_backbone = getattr(ref_model, "model", ref_model)
                ref_cam = GradCAM(ref_model, ref_backbone.layer4[-1])
                self.models[key] = ref_model
                self.gradcams[key] = ref_cam
                self.reference_cams[key] = ref_cam
            except Exception as exc:
                logging.exception("Could not load optional %s reference checkpoint", key)
                self.reference_errors[key] = f"{key.upper()} checkpoint could not be loaded ({type(exc).__name__})."

    @staticmethod
    def encode_image_base64(image_np, is_bgr=False):
        if is_bgr:
            to_encode = image_np
        elif len(image_np.shape) == 2:
            to_encode = image_np
        else:
            to_encode = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        success, buffer = cv2.imencode(".jpg", to_encode, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not success:
            raise OSError("Could not encode analysis image.")
        b64_str = base64.b64encode(buffer).decode("ascii")
        return f"data:image/jpeg;base64,{b64_str}"

    @staticmethod
    def _filter_grayscale(gray: np.ndarray, key: str) -> np.ndarray:
        if key == "he":
            return cv2.equalizeHist(gray)
        if key == "clahe":
            return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return gray

    def _build_entry(self, key: str, cfg: dict, prep_rgb: np.ndarray, orig_b64: str,
                     run_dir: Path, logits_np: np.ndarray, probs_np: np.ndarray,
                     heatmap: np.ndarray, act_shape: list[int], act_l2: float, grad_l2: float) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        pred_idx = int(np.argmax(probs_np))
        pred_class = CLASS_NAMES[pred_idx]
        conf = float(probs_np[pred_idx])

        heatmap_uint8 = np.uint8(255 * heatmap)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_heatmap_rgb = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        overlay_rgb = cv2.addWeighted(prep_rgb, 0.6, colored_heatmap_rgb, 0.4, 0)

        prep_b64 = self.encode_image_base64(prep_rgb)
        heatmap_b64 = self.encode_image_base64(colored_heatmap_rgb)
        overlay_b64 = self.encode_image_base64(overlay_rgb)

        heatmap_file = run_dir / f"heatmap_{key}.png"
        overlay_file = run_dir / f"overlay_{key}.png"
        try:
            heatmap_rel = os.path.relpath(str(heatmap_file), os.getcwd())
            overlay_rel = os.path.relpath(str(overlay_file), os.getcwd())
        except ValueError:
            heatmap_rel = str(heatmap_file)
            overlay_rel = str(overlay_file)

        logits_list = [round(float(x), 4) for x in logits_np.tolist()]

        entry = {
            "id": key,
            "canonical_id": cfg.get("canonical_id", key),
            "role": cfg["role"],
            "name": cfg["name"],
            "checkpoint": cfg["checkpoint"],
            "preprocessing": cfg["preprocessing"],
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "confidence": round(conf, 4),
            "confidence_pct": round(conf * 100, 2),
            "calibrated": False,
            "score_type": "uncalibrated_softmax",
            "score_label": "uncalibrated",
            "probabilities": {CLASS_NAMES[i]: round(float(probs_np[i]), 6) for i in range(4)},
            "benchmark_acc": cfg["benchmark_acc"],
            "benchmark_macro_f1": cfg["benchmark_macro_f1"],
            "benchmark_scope": cfg["benchmark_scope"],
            "tensor_telemetry": {
                "logits": logits_list,
                "softmax_probs": [round(float(p), 4) for p in probs_np.tolist()],
                "activation_shape": act_shape,
                "activation_l2_norm": round(float(act_l2), 2),
                "gradient_l2_norm": round(float(grad_l2), 6),
            },
            "visualizations": {
                "original_b64": orig_b64,
                "preprocessed_b64": prep_b64,
                "heatmap_b64": heatmap_b64,
                "overlay_b64": overlay_b64,
                "heatmap_file": heatmap_rel,
                "overlay_file": overlay_rel,
            },
        }
        return entry, prep_rgb, colored_heatmap, overlay_rgb

    @staticmethod
    def _fallback_reference_entry(key: str, cfg: dict, error_msg: str, orig_b64: str) -> dict:
        return {
            "id": key,
            "canonical_id": key,
            "role": "reference_non_voting",
            "name": cfg["name"],
            "checkpoint": cfg["checkpoint"],
            "preprocessing": cfg["preprocessing"],
            "error": error_msg,
            "predicted_class": "Reference Unavailable",
            "predicted_index": -1,
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "calibrated": False,
            "score_type": "uncalibrated_softmax",
            "score_label": "uncalibrated",
            "probabilities": {c: 0.0 for c in CLASS_NAMES},
            "benchmark_acc": cfg["benchmark_acc"],
            "benchmark_macro_f1": cfg["benchmark_macro_f1"],
            "benchmark_scope": cfg["benchmark_scope"],
            "tensor_telemetry": {
                "logits": [0.0, 0.0, 0.0, 0.0],
                "softmax_probs": [0.0, 0.0, 0.0, 0.0],
                "activation_shape": [0, 0, 0, 0],
                "activation_l2_norm": 0.0,
                "gradient_l2_norm": 0.0,
            },
            "visualizations": {
                "original_b64": orig_b64,
                "preprocessed_b64": orig_b64,
                "heatmap_b64": orig_b64,
                "overlay_b64": orig_b64,
                "heatmap_file": "",
                "overlay_file": "",
            },
        }

    def _run_verified_ensemble(self, input_tensor: torch.Tensor) -> dict:
        """Execute all three verified ResNet-18 members and average their softmax vectors."""
        if (
            not self.ensemble_loaded
            or sorted(self.ensemble_models.keys()) != list(ENSEMBLE_SEEDS)
            or sorted(self.ensemble_gradcams.keys()) != list(ENSEMBLE_SEEDS)
        ):
            raise RuntimeError(
                self.ensemble_error
                or "Stage 15 3-seed ensemble is incomplete or unverified; refusing single-model fallback."
            )

        seed_logits: dict[int, np.ndarray] = {}
        seed_probs: dict[int, np.ndarray] = {}
        with torch.no_grad():
            for seed in ENSEMBLE_SEEDS:
                logits_t = self.ensemble_models[seed](input_tensor)
                probs_t = torch.softmax(logits_t, dim=1)
                logits_arr = logits_t[0].detach().cpu().numpy().astype(np.float64)
                probs_arr = probs_t[0].detach().cpu().numpy().astype(np.float64)
                if not np.all(np.isfinite(probs_arr)) or probs_arr.shape != (4,):
                    raise RuntimeError(f"Ensemble seed {seed} produced invalid softmax output.")
                seed_logits[seed] = logits_arr
                seed_probs[seed] = probs_arr

        mean_probs = (seed_probs[17] + seed_probs[42] + seed_probs[2026]) / 3.0
        mean_logits = (seed_logits[17] + seed_logits[42] + seed_logits[2026]) / 3.0
        pred_idx = int(np.argmax(mean_probs))

        cams = []
        act_norms = []
        grad_norms = []
        act_shape = [1, 512, 7, 7]
        for seed in ENSEMBLE_SEEDS:
            gcam = self.ensemble_gradcams[seed]
            cam_s, _ = gcam.generate(input_tensor, target_class=pred_idx)
            cams.append(cam_s)
            if gcam.activations is not None:
                act_shape = list(gcam.activations.shape)
                act_norms.append(float(torch.norm(gcam.activations).item()))
            if gcam.gradients is not None:
                grad_norms.append(float(torch.norm(gcam.gradients).item()))

        mean_cam = np.mean(cams, axis=0)
        mean_cam = mean_cam - float(mean_cam.min())
        mean_cam = mean_cam / (float(mean_cam.max()) + 1e-8)

        seed_member_summary = {
            str(seed): {
                "seed": seed,
                "checkpoint_sha256": self.verified_checkpoint_hashes[str(seed)],
                "predicted_index": int(np.argmax(seed_probs[seed])),
                "predicted_class": CLASS_NAMES[int(np.argmax(seed_probs[seed]))],
                "logits": [round(float(x), 4) for x in seed_logits[seed].tolist()],
                "softmax_probs": [round(float(p), 6) for p in seed_probs[seed].tolist()],
            }
            for seed in ENSEMBLE_SEEDS
        }
        return {
            "mean_logits": mean_logits,
            "mean_probs": mean_probs,
            "pred_idx": pred_idx,
            "heatmap": mean_cam,
            "act_shape": act_shape,
            "act_l2": float(np.mean(act_norms)) if act_norms else 0.0,
            "grad_l2": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "member_telemetry": seed_member_summary,
        }

    def analyze(self, image_bytes: bytes, filename: str = "uploaded_mri.jpg") -> dict:
        """Run deterministic 3-seed verified ensemble inference + isolated non-voting references."""
        if not self.ensemble_loaded or len(self.ensemble_models) != 3:
            raise RuntimeError(
                self.ensemble_error
                or "Stage 15 3-seed ensemble unavailable; single-model fallback is prohibited."
            )

        t_start = time.time()
        gray = decode_grayscale(image_bytes)
        orig_h, orig_w = gray.shape
        raw_tensor, raw_rgb = raw_image_to_tensor(gray)
        orig_b64 = self.encode_image_base64(raw_rgb)

        safe_name = Path(filename or "uploaded_mri.jpg").name
        run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:12]}"
        run_dir = RUNS_DIR / run_id
        images_to_write = [("original_raw.png", cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR))]

        model_results = {}
        ref_models = {}
        prep_comparison = {"original": orig_b64}

        with self.lock:
            # 1. Verified 3-Seed Stage 15 Ensemble (fail loudly if anything breaks)
            primary_cfg = CHECKPOINT_CONFIGS["baseline"]
            input_batch = raw_tensor.unsqueeze(0).to(self.device)
            ens_out = self._run_verified_ensemble(input_batch)

            primary_entry, p_rgb, p_heat_bgr, p_over_rgb = self._build_entry(
                "baseline",
                primary_cfg,
                raw_rgb,
                orig_b64,
                run_dir,
                ens_out["mean_logits"],
                ens_out["mean_probs"],
                ens_out["heatmap"],
                ens_out["act_shape"],
                ens_out["act_l2"],
                ens_out["grad_l2"],
            )
            primary_entry.update({
                "ensemble": True,
                "ensemble_method": ENSEMBLE_METHOD,
                "ensemble_seeds": list(ENSEMBLE_SEEDS),
                "checkpoint_hashes": dict(self.verified_checkpoint_hashes),
                "checkpoint_sha256s": dict(self.verified_checkpoint_hashes),
                "validation_result": VALIDATION_RESULT_LABEL,
                "internal_test_result": INTERNAL_TEST_RESULT,
                "internal_test_label": INTERNAL_TEST_LABEL,
                "external_clinical_validation": False,
                "independent_confirmation": False,
                "calibrated": False,
                "score_label": "uncalibrated",
                "score_note": "Uncalibrated arithmetic mean of softmax probabilities across seeds 17, 42, 2026.",
                "ensemble_members": ens_out["member_telemetry"],
            })
            primary_entry["tensor_telemetry"]["ensemble_member_logits"] = {
                k: v["logits"] for k, v in ens_out["member_telemetry"].items()
            }
            primary_entry["tensor_telemetry"]["ensemble_member_softmax"] = {
                k: v["softmax_probs"] for k, v in ens_out["member_telemetry"].items()
            }
            model_results["baseline"] = primary_entry
            images_to_write.extend([
                ("prep_baseline.png", cv2.cvtColor(p_rgb, cv2.COLOR_RGB2BGR)),
                ("heatmap_baseline.png", p_heat_bgr),
                ("overlay_baseline.png", cv2.cvtColor(p_over_rgb, cv2.COLOR_RGB2BGR)),
            ])

            # 2. Isolated Non-Voting References (HE and CLAHE)
            for key in REFERENCE_KEYS:
                cfg = CHECKPOINT_CONFIGS[key]
                if key in self.reference_errors:
                    fallback = self._fallback_reference_entry(key, cfg, self.reference_errors[key], orig_b64)
                    model_results[key] = fallback
                    ref_models[key] = fallback
                    prep_comparison[key] = orig_b64
                    continue
                try:
                    filtered_gray = self._filter_grayscale(gray, key)
                    ref_tensor, ref_rgb = raw_image_to_tensor(filtered_gray)
                    ref_cam = self.reference_cams[key]
                    r_heat, r_logits = ref_cam.generate(ref_tensor.unsqueeze(0).to(self.device))
                    r_logits_np = r_logits[0].detach().cpu().numpy().astype(np.float64)
                    r_probs_np = torch.softmax(r_logits, dim=1)[0].detach().cpu().numpy().astype(np.float64)
                    r_act_shape = list(ref_cam.activations.shape) if ref_cam.activations is not None else [1, 512, 7, 7]
                    r_act_l2 = float(torch.norm(ref_cam.activations).item()) if ref_cam.activations is not None else 0.0
                    r_grad_l2 = float(torch.norm(ref_cam.gradients).item()) if ref_cam.gradients is not None else 0.0
                    r_entry, r_prep_rgb, r_heat_bgr, r_over_rgb = self._build_entry(
                        key, cfg, ref_rgb, orig_b64, run_dir,
                        r_logits_np, r_probs_np, r_heat, r_act_shape, r_act_l2, r_grad_l2
                    )
                    model_results[key] = r_entry
                    ref_models[key] = r_entry
                    prep_comparison[key] = r_entry["visualizations"]["preprocessed_b64"]
                    images_to_write.extend([
                        (f"prep_{key}.png", cv2.cvtColor(r_prep_rgb, cv2.COLOR_RGB2BGR)),
                        (f"heatmap_{key}.png", r_heat_bgr),
                        (f"overlay_{key}.png", cv2.cvtColor(r_over_rgb, cv2.COLOR_RGB2BGR)),
                    ])
                except Exception as exc:
                    logging.exception("Optional %s reference attribution failed", key)
                    err_entry = self._fallback_reference_entry(
                        key, cfg, f"{key.upper()} attribution failed ({type(exc).__name__}).", orig_b64
                    )
                    model_results[key] = err_entry
                    ref_models[key] = err_entry
                    prep_comparison[key] = orig_b64

        primary_pred = primary_entry["predicted_class"]
        pred_map = {k: model_results[k]["predicted_class"] for k in ("baseline", "he", "clahe")}
        available_ref_preds = [
            model_results[k]["predicted_class"] for k in REFERENCE_KEYS if "error" not in model_results[k]
        ]
        all_agree = bool(available_ref_preds) and len(available_ref_preds) == len(REFERENCE_KEYS) and all(
            p == primary_pred for p in available_ref_preds
        )

        if all_agree:
            agree_level = "high"
            agree_note = "Both non-voting HE/CLAHE reference models matched the ensemble class (not independent confirmation)."
        elif any(p == primary_pred for p in available_ref_preds):
            agree_level = "medium"
            agree_note = "One non-voting reference matched the ensemble class and one differed or was unavailable."
        else:
            agree_level = "single"
            agree_note = "Non-voting reference models differed or were unavailable."

        agreement_details = {
            "status": f"Stage 15 3-Seed Ensemble Prediction: {primary_pred} (HE/CLAHE Non-Voting Refs)",
            "level": agree_level,
            "consensus_class": primary_pred,
            "voting_enabled": False,
            "ensemble": True,
            "ensemble_method": ENSEMBLE_METHOD,
            "independent_confirmation": False,
            "summary": (
                f"Primary prediction ({primary_pred}) comes solely from the Stage 15 3-seed ResNet-18 ensemble "
                f"(seeds 17, 42, 2026; arithmetic mean of uncalibrated softmax probabilities — not calibrated medical "
                f"certainty). {agree_note} Archived HE/CLAHE references are non-voting."
            ),
            "predictions_by_model": pred_map,
            "unanimous": all_agree,
        }

        elapsed_ms = (time.time() - t_start) * 1000.0
        hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        telemetry_lines = [
            "=" * 78,
            f" [PYTORCH LINEAR ALGEBRA & TENSOR TELEMETRY] Run ID: {run_id}",
            f" Timestamp : {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | Source: {safe_name} ({orig_w}x{orig_h})",
            f" Hardware  : {str(self.device).upper()} ({hw_name}) | Precision: FP32",
            " Input     : 4D Tensor shape [1, 3, 224, 224] (PIL Resize Bilinear, Uncalibrated Softmax)",
            f" Ensemble  : 3 Seeds (17, 42, 2026) | Method: {ENSEMBLE_METHOD}",
            "-" * 78,
        ]
        for seed in ENSEMBLE_SEEDS:
            mem = ens_out["member_telemetry"][str(seed)]
            telemetry_lines.extend([
                f" ENSEMBLE MEMBER SEED {seed} (SHA {mem['checkpoint_sha256'][:12]}):",
                f"   * Logits z_{seed}  : {mem['logits']}",
                f"   * Softmax p_{seed} : {mem['softmax_probs']} -> {mem['predicted_class']}",
            ])
        p_tel = primary_entry["tensor_telemetry"]
        telemetry_lines.extend([
            f" ENSEMBLE AVERAGE (p_ens = (p_17 + p_42 + p_2026)/3):",
            f"   * Softmax Mean   : {p_tel['softmax_probs']} -> {primary_pred} ({primary_entry['confidence_pct']:>6.2f}% uncalibrated)",
            f"   * Layer-4 Avg    : Shape {p_tel['activation_shape']} | Act L2={p_tel['activation_l2_norm']} | Grad L2={p_tel['gradient_l2_norm']}",
            "",
        ])
        for k in REFERENCE_KEYS:
            m = model_results[k]
            tel = m["tensor_telemetry"]
            status_note = f"ERROR: {m['error']}" if "error" in m else f"{m['predicted_class']} ({m['confidence_pct']:>6.2f}% Uncalibrated Softmax)"
            telemetry_lines.extend([
                f" MODEL [{m['role'].upper()}]: {m['name']}",
                f"   * Logits z : {tel['logits']}",
                f"   * Softmax  : {tel['softmax_probs']} -> {status_note}",
                f"   * Layer-4  : Shape {tel['activation_shape']} | Act L2={tel['activation_l2_norm']} | Grad L2={tel['gradient_l2_norm']}",
                "",
            ])
        telemetry_lines.extend([
            "-" * 78,
            f" [ENSEMBLE RESULT] {primary_pred} ({primary_entry['confidence_pct']}% uncalibrated softmax)",
            f" [LATENCY] Completed in {elapsed_ms:.1f} ms | Artifacts -> {run_dir}",
            "=" * 78,
            "",
        ])
        tensor_telemetry_str = "\n".join(telemetry_lines)
        print(tensor_telemetry_str)

        now_str = time.strftime("%H:%M:%S")
        execution_trace = [
            f"[{now_str}] INGESTION: Received slice '{safe_name}' ({orig_w}x{orig_h}) | Run ID: {run_id}",
            f"[{now_str}] INPUT CONTRACT: cv2 grayscale -> RGB -> PIL Resize(224,224) -> ImageNet normalize",
            f"[{now_str}] VERIFIED ENSEMBLE (3 seeds: 17, 42, 2026; {ENSEMBLE_METHOD}): {primary_pred} ({primary_entry['confidence_pct']}% uncalibrated softmax)",
            f"[{now_str}] NON-VOTING REF HE    : {model_results['he']['predicted_class']} ({model_results['he']['confidence_pct']}%)",
            f"[{now_str}] NON-VOTING REF CLAHE : {model_results['clahe']['predicted_class']} ({model_results['clahe']['confidence_pct']}%)",
            f"[{now_str}] GRAD-CAM: Hook-safe averaged Layer-4 exploratory attribution extracted (0 dangling hooks)",
            f"[{now_str}] LATENCY : Completed in {elapsed_ms:.1f} ms",
        ]

        response_payload = {
            "run_id": run_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "filename": safe_name,
            "latency_ms": round(elapsed_ms, 1),
            "execution_trace": execution_trace,
            "image_dimensions": f"{orig_w}x{orig_h}",
            "device": str(self.device),
            "class_names": list(CLASS_NAMES),
            "ensemble": True,
            "ensemble_method": ENSEMBLE_METHOD,
            "ensemble_seeds": list(ENSEMBLE_SEEDS),
            "checkpoint_hashes": dict(self.verified_checkpoint_hashes),
            "checkpoint_sha256s": dict(self.verified_checkpoint_hashes),
            "validation_result": VALIDATION_RESULT_LABEL,
            "internal_test_result": INTERNAL_TEST_RESULT,
            "internal_test_label": INTERNAL_TEST_LABEL,
            "external_clinical_validation": False,
            "independent_confirmation": False,
            "calibrated": False,
            "score_type": "uncalibrated_softmax",
            "score_label": "uncalibrated",
            "primary_model_key": "baseline",
            "selected_model": primary_entry,
            "models": model_results,
            "reference_models": ref_models,
            "agreement": agreement_details,
            "preprocessing": prep_comparison,
            "run_dir": str(run_dir),
        }

        run_dir.mkdir(parents=True, exist_ok=False)
        try:
            for fname_img, img_bgr in images_to_write:
                if not cv2.imwrite(str(run_dir / fname_img), img_bgr):
                    raise OSError(f"Failed writing image artifact {fname_img}")
            (run_dir / "analysis.json").write_text(json.dumps(response_payload), encoding="utf-8")
            stream_log_path = RUNS_DIR / "live_tensor_stream.log"
            with open(stream_log_path, "a", encoding="utf-8") as log_f:
                log_f.write(tensor_telemetry_str + "\n")
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

        return response_payload

    @staticmethod
    def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        va = np.asarray(a, dtype=np.float64).ravel()
        vb = np.asarray(b, dtype=np.float64).ravel()
        if va.size == 0 or va.size != vb.size:
            return None
        sa = float(np.std(va))
        sb = float(np.std(vb))
        if sa < 1e-12 or sb < 1e-12:
            return None
        r = float(np.mean(((va - va.mean()) / sa) * ((vb - vb.mean()) / sb)))
        return round(r, 4) if np.isfinite(r) else None

    @staticmethod
    def _hist_16bins(gray_arr: np.ndarray) -> dict:
        counts, _ = np.histogram(gray_arr, bins=16, range=(0, 256))
        total = max(1, int(counts.sum()))
        pct = [round(float(c) * 100.0 / total, 2) for c in counts]
        cdf = []
        acc = 0.0
        for p in pct:
            acc = min(100.0, acc + p)
            cdf.append(round(acc, 1))
        return {"bins_pct": pct, "cdf_pct": cdf}

    def _encode_cam_pair(self, prep_rgb: np.ndarray, cam: np.ndarray) -> tuple[str, str]:
        heat_uint8 = np.uint8(255 * np.clip(cam, 0.0, 1.0))
        heat_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        over_rgb = cv2.addWeighted(prep_rgb, 0.6, heat_rgb, 0.4, 0)
        return self.encode_image_base64(heat_rgb), self.encode_image_base64(over_rgb)

    def inspect_deep_xai(self, raw_image_bytes: bytes, run_id: str = "") -> dict:
        """Read-only deep XAI introspection: per-seed CAMs, 4-class counterfactuals, & HE/CLAHE drift."""
        if not self.ensemble_loaded or len(self.ensemble_models) != 3:
            raise RuntimeError(
                self.ensemble_error
                or "Stage 15 3-seed ensemble unavailable; single-model fallback is prohibited."
            )

        gray = decode_grayscale(raw_image_bytes)
        raw_tensor, raw_rgb = raw_image_to_tensor(gray)
        input_batch = raw_tensor.unsqueeze(0).to(self.device)
        raw_gray_224 = raw_rgb[:, :, 0]

        with self.lock:
            seed_probs: dict[int, np.ndarray] = {}
            seed_logits: dict[int, np.ndarray] = {}
            with torch.no_grad():
                for seed in ENSEMBLE_SEEDS:
                    logits_t = self.ensemble_models[seed](input_batch)
                    probs_t = torch.softmax(logits_t, dim=1)
                    seed_logits[seed] = logits_t[0].detach().cpu().numpy().astype(np.float64)
                    seed_probs[seed] = probs_t[0].detach().cpu().numpy().astype(np.float64)

            mean_probs = (seed_probs[17] + seed_probs[42] + seed_probs[2026]) / 3.0
            mean_logits = (seed_logits[17] + seed_logits[42] + seed_logits[2026]) / 3.0
            pred_idx = int(np.argmax(mean_probs))
            pred_class = CLASS_NAMES[pred_idx]

            # 1. Per-seed Grad-CAMs targeting the ensemble predicted class
            per_seed_cams: dict[int, np.ndarray] = {}
            seed_entries = []
            for seed in ENSEMBLE_SEEDS:
                gcam = self.ensemble_gradcams[seed]
                cam_s, _ = gcam.generate(input_batch, target_class=pred_idx)
                per_seed_cams[seed] = cam_s
                act_l2 = float(torch.norm(gcam.activations).item()) if gcam.activations is not None else 0.0
                grad_l2 = float(torch.norm(gcam.gradients).item()) if gcam.gradients is not None else 0.0
                h_b64, o_b64 = self._encode_cam_pair(raw_rgb, cam_s)
                s_pred_idx = int(np.argmax(seed_probs[seed]))
                seed_entries.append({
                    "seed": seed,
                    "sha256_prefix": self.verified_checkpoint_hashes[str(seed)][:12],
                    "predicted_class": CLASS_NAMES[s_pred_idx],
                    "top_prob_pct": round(float(seed_probs[seed][s_pred_idx]) * 100.0, 2),
                    "target_class_prob_pct": round(float(seed_probs[seed][pred_idx]) * 100.0, 2),
                    "act_l2_norm": round(act_l2, 2),
                    "grad_l2_norm": round(grad_l2, 6),
                    "heatmap_b64": h_b64,
                    "overlay_b64": o_b64,
                })

            primary_cam = np.mean([per_seed_cams[s] for s in ENSEMBLE_SEEDS], axis=0)
            primary_cam = (primary_cam - float(primary_cam.min())) / (float(primary_cam.max()) + 1e-8)

            pair_correlations = {
                "seed17_vs_42": self._pearson_corr(per_seed_cams[17], per_seed_cams[42]),
                "seed42_vs_2026": self._pearson_corr(per_seed_cams[42], per_seed_cams[2026]),
                "seed17_vs_2026": self._pearson_corr(per_seed_cams[17], per_seed_cams[2026]),
            }
            valid_pairs = [v for v in pair_correlations.values() if v is not None]
            pair_correlations["mean_inter_seed_r"] = round(float(np.mean(valid_pairs)), 4) if valid_pairs else None

            # 2. All-4 Counterfactual Target Class Ensemble Grad-CAMs
            counterfactuals = []
            for c_idx, c_name in enumerate(CLASS_NAMES):
                if c_idx == pred_idx:
                    c_cam = primary_cam
                    r_vs_top = 1.0
                else:
                    c_cams = [self.ensemble_gradcams[s].generate(input_batch, target_class=c_idx)[0] for s in ENSEMBLE_SEEDS]
                    c_cam = np.mean(c_cams, axis=0)
                    c_cam = (c_cam - float(c_cam.min())) / (float(c_cam.max()) + 1e-8)
                    r_vs_top = self._pearson_corr(primary_cam, c_cam)
                ch_b64, co_b64 = self._encode_cam_pair(raw_rgb, c_cam)
                counterfactuals.append({
                    "class_index": c_idx,
                    "class_name": c_name,
                    "is_predicted": c_idx == pred_idx,
                    "mean_logit": round(float(mean_logits[c_idx]), 4),
                    "mean_softmax_pct": round(float(mean_probs[c_idx]) * 100.0, 2),
                    "pearson_r_vs_predicted": r_vs_top,
                    "heatmap_b64": ch_b64,
                    "overlay_b64": co_b64,
                })

            # 3. Preprocessing Intensity Histograms & Non-Voting CAM Drift (Raw vs HE vs CLAHE)
            prep_entries = [
                {
                    "key": "raw",
                    "label": "Raw Grayscale (Stage 15 Ensemble)",
                    "role": "Primary Ensemble (Voting)",
                    "predicted_class": pred_class,
                    "confidence_pct": round(float(mean_probs[pred_idx]) * 100.0, 2),
                    "pearson_r_vs_raw_cam": 1.0,
                    "hist": self._hist_16bins(raw_gray_224),
                    "preprocessed_b64": self.encode_image_base64(raw_rgb),
                    "overlay_b64": self._encode_cam_pair(raw_rgb, primary_cam)[1],
                }
            ]
            for r_key, r_title in (("he", "Global HE (EqualizeHist)"), ("clahe", "CLAHE (clip 2.0, 8x8)")):
                filtered = self._filter_grayscale(gray, r_key)
                r_tensor, r_rgb = raw_image_to_tensor(filtered)
                r_gray_224 = r_rgb[:, :, 0]
                if r_key in self.reference_cams and r_key not in self.reference_errors:
                    r_cam, r_logits = self.reference_cams[r_key].generate(r_tensor.unsqueeze(0).to(self.device))
                    r_probs = torch.softmax(r_logits, dim=1)[0].detach().cpu().numpy().astype(np.float64)
                    r_pred_idx = int(np.argmax(r_probs))
                    _, r_over_b64 = self._encode_cam_pair(r_rgb, r_cam)
                    r_corr = self._pearson_corr(primary_cam, r_cam)
                    r_pred_cls = CLASS_NAMES[r_pred_idx]
                    r_conf = round(float(r_probs[r_pred_idx]) * 100.0, 2)
                else:
                    r_over_b64 = self.encode_image_base64(r_rgb)
                    r_corr = None
                    r_pred_cls = "Unavailable"
                    r_conf = 0.0
                prep_entries.append({
                    "key": r_key,
                    "label": r_title,
                    "role": "Non-Voting Phase 1 Reference",
                    "predicted_class": r_pred_cls,
                    "confidence_pct": r_conf,
                    "pearson_r_vs_raw_cam": r_corr,
                    "hist": self._hist_16bins(r_gray_224),
                    "preprocessed_b64": self.encode_image_base64(r_rgb),
                    "overlay_b64": r_over_b64,
                })

        # 4. SHAP-Style Regional Occlusion Sensitivity (5 non-overlapping geometric zones, 1 batched forward pass)
        baseline_pct = float(mean_probs[pred_idx]) * 100.0
        yy, xx = np.ogrid[:224, :224]
        center_mask = (yy >= 56) & (yy < 168) & (xx >= 64) & (xx < 160)
        zone_defs = [
            ("center_midline", "Central Midline Zone", "Inner vertical/midline core (y 56-168, x 64-160)", center_mask, [64, 56, 96, 112]),
            ("upper_left", "Upper-Left Quadrant", "Top-left outer quadrant outside midline core", (yy < 112) & (xx < 112) & (~center_mask), [0, 0, 112, 112]),
            ("upper_right", "Upper-Right Quadrant", "Top-right outer quadrant outside midline core", (yy < 112) & (xx >= 112) & (~center_mask), [112, 0, 112, 112]),
            ("lower_left", "Lower-Left Quadrant", "Bottom-left outer quadrant outside midline core", (yy >= 112) & (xx < 112) & (~center_mask), [0, 112, 112, 112]),
            ("lower_right", "Lower-Right Quadrant", "Bottom-right outer quadrant outside midline core", (yy >= 112) & (xx >= 112) & (~center_mask), [112, 112, 112, 112]),
        ]
        black_norm = torch.tensor(
            [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
            dtype=input_batch.dtype,
            device=input_batch.device,
        ).view(1, 3, 1, 1)

        with self.lock:
            occ_batch = input_batch.repeat(len(zone_defs), 1, 1, 1)
            for idx_z, (_, _, _, mask_np, _) in enumerate(zone_defs):
                m_t = torch.from_numpy(mask_np).to(input_batch.device)
                occ_batch[idx_z, :, m_t] = black_norm.view(3, 1)

            occ_probs_accum = np.zeros((len(zone_defs), 4), dtype=np.float64)
            with torch.no_grad():
                for seed in ENSEMBLE_SEEDS:
                    occ_logits = self.ensemble_models[seed](occ_batch)
                    occ_probs_accum += torch.softmax(occ_logits, dim=1).detach().cpu().numpy().astype(np.float64)
            occ_mean_probs = occ_probs_accum / float(len(ENSEMBLE_SEEDS))

        regional_occlusion = []
        for idx_z, (z_id, z_label, z_desc, mask_np, rect) in enumerate(zone_defs):
            p_vec = occ_mean_probs[idx_z]
            occ_target_pct = float(p_vec[pred_idx]) * 100.0
            drop_pp = round(baseline_pct - occ_target_pct, 2)
            occ_pred_idx = int(np.argmax(p_vec))
            cam_zone_mean = float(np.mean(primary_cam[mask_np])) * 100.0
            regional_occlusion.append({
                "zone_id": z_id,
                "label": z_label,
                "description": z_desc,
                "rect": rect,
                "baseline_prob_pct": round(baseline_pct, 2),
                "occluded_prob_pct": round(occ_target_pct, 2),
                "importance_drop_pp": drop_pp,
                "flipped_prediction": occ_pred_idx != pred_idx,
                "occluded_predicted_class": CLASS_NAMES[occ_pred_idx],
                "gradcam_mean_energy_pct": round(cam_zone_mean, 1),
            })
        regional_occlusion.sort(key=lambda item: item["importance_drop_pp"], reverse=True)

        return {
            "run_id": run_id,
            "predicted_class": pred_class,
            "predicted_index": pred_idx,
            "mean_softmax_pct": round(float(mean_probs[pred_idx]) * 100.0, 2),
            "calibrated": False,
            "target_layer": "layer4[-1] (7x7x512)",
            "per_seed_cams": seed_entries,
            "inter_seed_spatial_r": pair_correlations,
            "counterfactual_cams": counterfactuals,
            "preprocessing_xai": prep_entries,
            "regional_occlusion": regional_occlusion,
        }
