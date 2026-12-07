"""Stage 20 ensemble contract, fail-closed integrity, telemetry, and FastAPI compatibility tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
TMP_RUNS = Path(tempfile.mkdtemp(prefix="brainx_stage20_runs_"))
os.environ["BRAINX_RUNS_DIR"] = str(TMP_RUNS)

import src.api.app as app_module  # noqa: E402
from src.inference.input_pipeline import CLASS_NAMES  # noqa: E402
from src.inference.pipeline import (  # noqa: E402
    ENSEMBLE_METHOD,
    ENSEMBLE_SEEDS,
    EXPECTED_CHECKPOINT_HASHES,
    INTERNAL_TEST_LABEL,
    MRIAnalysisEngine,
    VALIDATION_RESULT_LABEL,
    _sha256_bytes,
)
from src.inference.report_generator import generate_pdf_report  # noqa: E402


class Stage20EnsembleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = pd.read_csv(ROOT / "Dataset" / "splits" / "splits.csv")
        cls.ens_ref = pd.read_csv(
            ROOT / "results" / "continuation" / "stage15_opt_ensemble_2026-12-07"
            / "armA_adamw_cosine_seed_ensemble_val_predictions.csv"
        )
        cls.val_samples = []
        for idx in range(4):
            row = cls.ens_ref[cls.ens_ref["actual"] == idx].iloc[0]
            path = ROOT / row["image_path"]
            assert cls.splits.loc[cls.splits["image_path"] == row["image_path"], "split"].iloc[0] == "validation"
            cls.val_samples.append((row, path.read_bytes(), path.name))

        cls.engine = MRIAnalysisEngine()
        _, cls.sample_bytes, cls.sample_name = cls.val_samples[0]
        cls.baseline_res = cls.engine.analyze(cls.sample_bytes, filename=cls.sample_name)

    def test_01_ensemble_parity_provenance_and_uncalibrated_labels(self):
        self.assertTrue(self.engine.ensemble_loaded)
        self.assertEqual(sorted(self.engine.ensemble_models.keys()), list(ENSEMBLE_SEEDS))
        self.assertEqual(self.engine.verified_checkpoint_hashes, EXPECTED_CHECKPOINT_HASHES)

        for ref_row, img_bytes, fname in self.val_samples:
            res = self.engine.analyze(img_bytes, filename=fname)
            self.assertEqual(res["class_names"], list(CLASS_NAMES))
            self.assertTrue(res["ensemble"])
            self.assertEqual(res["ensemble_method"], ENSEMBLE_METHOD)
            self.assertEqual(res["checkpoint_hashes"], EXPECTED_CHECKPOINT_HASHES)
            self.assertEqual(res["validation_result"], VALIDATION_RESULT_LABEL)
            self.assertEqual(res["internal_test_label"], INTERNAL_TEST_LABEL)
            self.assertIn(INTERNAL_TEST_LABEL, res["internal_test_result"])
            self.assertFalse(res["calibrated"])
            self.assertFalse(res["external_clinical_validation"])
            self.assertEqual(res["score_type"], "uncalibrated_softmax")
            self.assertEqual(res["score_label"], "uncalibrated")

            serialized = json.dumps(res).lower()
            self.assertNotIn("diagnostic confidence", serialized)

            primary = res["models"]["baseline"]
            self.assertTrue(primary["ensemble"])
            self.assertEqual(primary["ensemble_method"], ENSEMBLE_METHOD)
            self.assertEqual(primary["checkpoint_hashes"], EXPECTED_CHECKPOINT_HASHES)
            self.assertEqual(primary["predicted_index"], int(ref_row["predicted"]))
            archived = [
                float(ref_row["prob_mild"]),
                float(ref_row["prob_moderate"]),
                float(ref_row["prob_non"]),
                float(ref_row["prob_verymild"]),
            ]
            live = [primary["probabilities"][c] for c in CLASS_NAMES]
            np.testing.assert_allclose(live, archived, rtol=0, atol=0.005)

            # Confirm exact arithmetic mean of member softmax vectors
            m_probs = [primary["ensemble_members"][str(s)]["softmax_probs"] for s in ENSEMBLE_SEEDS]
            expected_mean = np.mean(m_probs, axis=0)
            np.testing.assert_allclose(live, expected_mean, rtol=0, atol=1e-4)

        for ref_key in ("he", "clahe"):
            self.assertIn("Unverified", self.baseline_res["models"][ref_key]["benchmark_acc"])

    def test_02_fail_closed_sha256_mismatch_no_fallback(self):
        orig_sha = _sha256_bytes

        def bad_seed42_sha(p: Path) -> str:
            if "seed42" in str(p):
                return "0" * 64
            return orig_sha(p)

        with patch("src.inference.pipeline._sha256_bytes", side_effect=bad_seed42_sha), \
             patch("src.inference.pipeline.torch.load") as mock_load:
            with self.assertRaises(RuntimeError) as ctx:
                MRIAnalysisEngine()
            self.assertIn("seed 42", str(ctx.exception))
            mock_load.assert_not_called()

    def test_03_fail_closed_missing_checkpoint_or_load_failure(self):
        orig_is_file = Path.is_file

        def missing_seed2026(self_path: Path) -> bool:
            if "seed2026" in str(self_path) and self_path.name == "best_model.pth":
                return False
            return orig_is_file(self_path)

        with patch.object(Path, "is_file", missing_seed2026):
            with self.assertRaises(FileNotFoundError):
                MRIAnalysisEngine()

        orig_load = torch.load
        call_count = {"n": 0}

        def fail_third_load(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 3:
                raise RuntimeError("corrupted state_dict on seed 2026")
            return orig_load(*args, **kwargs)

        with patch("src.inference.pipeline.torch.load", side_effect=fail_third_load):
            with self.assertRaises(RuntimeError):
                MRIAnalysisEngine()

    def test_04_telemetry_log_and_hook_cleanup(self):
        res = self.engine.analyze(self.sample_bytes, filename=self.sample_name)
        for cam in self.engine.ensemble_gradcams.values():
            self.assertEqual(len(cam.target_layer._forward_hooks), 0)
        for cam in self.engine.reference_cams.values():
            self.assertEqual(len(cam.target_layer._forward_hooks), 0)

        stream_log = TMP_RUNS / "live_tensor_stream.log"
        self.assertTrue(stream_log.is_file())
        log_text = stream_log.read_text(encoding="utf-8")
        self.assertIn("ENSEMBLE AVERAGE", log_text)
        self.assertIn(ENSEMBLE_METHOD, log_text)

        tel = res["models"]["baseline"]["tensor_telemetry"]
        self.assertEqual(tel["activation_shape"], [1, 512, 7, 7])
        self.assertGreater(tel["activation_l2_norm"], 0.0)
        self.assertGreater(tel["gradient_l2_norm"], 0.0)

        pdf_out = Path(res["run_dir"]) / "stage20_report.pdf"
        generate_pdf_report({**res, "filename": "<bad&scan>.jpg"}, str(pdf_out))
        self.assertTrue(pdf_out.is_file() and pdf_out.stat().st_size > 10000)

    def test_05_references_non_voting_and_isolated(self):
        orig_he = self.engine.reference_cams["he"].generate
        orig_clahe = self.engine.reference_cams["clahe"].generate
        primary_idx = self.baseline_res["models"]["baseline"]["predicted_index"]
        other_idx = (primary_idx + 1) % 4
        fake_logits = torch.full((1, 4), -10.0, device=self.engine.device)
        fake_logits[0, other_idx] = 10.0
        fake_cam = np.zeros((224, 224), dtype=np.float32)

        self.engine.reference_cams["he"].generate = lambda *a, **kw: (fake_cam, fake_logits)
        self.engine.reference_cams["clahe"].generate = lambda *a, **kw: (fake_cam, fake_logits)
        try:
            res = self.engine.analyze(self.sample_bytes, filename=self.sample_name)
        finally:
            self.engine.reference_cams["he"].generate = orig_he
            self.engine.reference_cams["clahe"].generate = orig_clahe

        self.assertFalse(res["agreement"]["voting_enabled"])
        self.assertFalse(res["agreement"]["independent_confirmation"])
        self.assertEqual(res["agreement"]["consensus_class"], self.baseline_res["models"]["baseline"]["predicted_class"])

    def test_06_fastapi_endpoints_ui_fields_and_runtime_fail_closed(self):
        with TestClient(app_module.app) as client:
            h = client.get("/api/health").json()
            self.assertTrue(h["engine_ready"])
            self.assertTrue(h["ensemble"])
            self.assertTrue(h["ensemble_loaded"])
            self.assertEqual(h["ensemble_method"], ENSEMBLE_METHOD)
            self.assertEqual(h["checkpoint_hashes"], EXPECTED_CHECKPOINT_HASHES)

            m = client.get("/api/metrics").json()
            self.assertTrue(m["ensemble"])
            self.assertEqual(m["ensemble_method"], ENSEMBLE_METHOD)
            self.assertEqual(m["checkpoint_hashes"], EXPECTED_CHECKPOINT_HASHES)
            self.assertEqual(m["validation_result"], VALIDATION_RESULT_LABEL)
            self.assertIn(INTERNAL_TEST_LABEL, m["internal_test_result"])
            self.assertFalse(m["calibrated"])
            self.assertFalse(m["external_clinical_validation"])
            self.assertIsNone(m["models"][1]["accuracy"])
            self.assertIsNone(m["models"][2]["accuracy"])

            test_rel = self.splits.loc[self.splits["split"] == "test", "image_path"].iloc[0]
            self.assertEqual(
                client.post("/api/analyze-sample", json={"sample_path": str(ROOT / test_rel)}).status_code,
                403,
            )

            r200 = client.post("/api/analyze", files={"file": (self.sample_name, self.sample_bytes, "image/jpeg")})
            self.assertEqual(r200.status_code, 200)
            data = r200.json()
            # UI compatibility checks (frontend/app.js contract)
            for k in ("baseline", "he", "clahe"):
                self.assertIn(k, data["models"])
                self.assertIn("probabilities", data["models"][k])
                self.assertIn("visualizations", data["models"][k])
            self.assertEqual(client.get(f"/api/report/{data['run_id']}").status_code, 200)

            # Runtime corruption must fail with HTTP 503 rather than falling back to single seed
            active_eng = app_module.engine
            removed = active_eng.ensemble_models.pop(2026)
            try:
                h_bad = client.get("/api/health").json()
                self.assertFalse(h_bad["engine_ready"])
                self.assertEqual(h_bad["status"], "ensemble_unavailable")
                r503 = client.post("/api/analyze", files={"file": (self.sample_name, self.sample_bytes, "image/jpeg")})
                self.assertEqual(r503.status_code, 503)
            finally:
                active_eng.ensemble_models[2026] = removed


if __name__ == "__main__":
    unittest.main(verbosity=2)
