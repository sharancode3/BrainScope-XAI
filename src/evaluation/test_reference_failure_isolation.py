"""Verify optional archived-reference failures do not change the selected result."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "BRAINX_RUNS_DIR",
    str(ROOT / "results/continuation/phase2_4_website_xai_20261127/runs"),
)

from src.inference.pipeline import MRIAnalysisEngine


class ReferenceFailureIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        split = pd.read_csv(ROOT / "Dataset/splits/splits.csv")
        sample_path = ROOT / split.loc[split["split"] == "validation", "image_path"].iloc[0]
        cls.sample_bytes = sample_path.read_bytes()
        cls.sample_name = sample_path.name
        cls.engine = MRIAnalysisEngine()
        cls.baseline = cls.engine.analyze(cls.sample_bytes, filename=cls.sample_name)

    def assert_selected_matches_baseline(self, result):
        self.assertEqual(list(result["models"]), ["selected"])
        expected = self.baseline["models"]["selected"]
        actual = result["models"]["selected"]
        self.assertEqual(actual["predicted_class"], expected["predicted_class"])
        np.testing.assert_allclose(
            [actual["probabilities"][name] for name in self.baseline["class_names"]],
            [expected["probabilities"][name] for name in self.baseline["class_names"]],
            rtol=0,
            atol=1e-6,
        )

    def test_reference_inference_error_is_contained(self):
        heatmap = self.engine.reference_cams["he"].generate

        def fail_reference(*args, **kwargs):
            raise RuntimeError("synthetic reference inference failure")

        self.engine.reference_cams["he"].generate = fail_reference
        try:
            with patch("src.inference.pipeline.logging.exception"):
                result = self.engine.analyze(self.sample_bytes, filename=self.sample_name)
        finally:
            self.engine.reference_cams["he"].generate = heatmap

        self.assert_selected_matches_baseline(result)
        self.assertIn("attribution failed (RuntimeError)", result["reference_models"]["he"]["error"])
        self.assertIn("predicted_class", result["reference_models"]["clahe"])

    def test_repeated_gradcam_runs_do_not_accumulate_hooks(self):
        selected_layer = self.engine.gradcams["selected"].target_layer
        reference_layers = [cam.target_layer for cam in self.engine.reference_cams.values()]
        for _ in range(2):
            result = self.engine.analyze(self.sample_bytes, filename=self.sample_name)
            self.assert_selected_matches_baseline(result)
            self.assertEqual(len(selected_layer._forward_hooks), 0)
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in reference_layers))

    def test_missing_reference_checkpoint_is_contained(self):
        original_load = torch.load

        def fail_he_checkpoint(path, *args, **kwargs):
            if Path(path).name == "resnet18_he.pth":
                raise FileNotFoundError("synthetic missing-reference checkpoint")
            return original_load(path, *args, **kwargs)

        with patch("src.inference.pipeline.torch.load", side_effect=fail_he_checkpoint), patch(
            "src.inference.pipeline.logging.exception"
        ):
            engine = MRIAnalysisEngine()
        result = engine.analyze(self.sample_bytes, filename=self.sample_name)

        self.assert_selected_matches_baseline(result)
        self.assertIn("checkpoint could not be loaded (FileNotFoundError)", result["reference_models"]["he"]["error"])
        self.assertIn("predicted_class", result["reference_models"]["clahe"])
        del engine


if __name__ == "__main__":
    unittest.main()