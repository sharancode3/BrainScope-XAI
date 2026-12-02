"""Synthetic software checks for reliability and selective-risk metrics only."""

import unittest

import numpy as np

from src.evaluation.reliability import (
    aggregate_by_group,
    evaluate_reliability,
    selective_risk_coverage,
)


class ReliabilityMetricTests(unittest.TestCase):
    def test_perfectly_calibrated_deterministic_predictions(self):
        result = evaluate_reliability([[1, 0], [0, 1]], [0, 1], n_bins=5)
        self.assertAlmostEqual(result["nll"], 0.0)
        self.assertAlmostEqual(result["brier_multiclass"], 0.0)
        self.assertAlmostEqual(result["top_label_ece"], 0.0)
        self.assertAlmostEqual(result["accuracy"], 1.0)

    def test_incorrect_high_softmax_scores_remain_visible(self):
        result = evaluate_reliability([[0.99, 0.01], [0.98, 0.02]], [1, 1], n_bins=10)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertGreater(result["nll"], 3.0)
        self.assertGreater(result["top_label_ece"], 0.9)

    def test_empty_equal_width_bins_are_explicit(self):
        result = evaluate_reliability([[0.91, 0.09], [0.92, 0.08]], [0, 0], n_bins=10)
        empty = [item for item in result["top_label_reliability_bins"] if item["count"] == 0]
        self.assertTrue(empty)
        self.assertTrue(all(item["mean_score"] is None and item["absolute_gap"] is None for item in empty))

    def test_missing_class_is_not_estimable_for_macro_or_balanced_accuracy(self):
        result = evaluate_reliability([[0.8, 0.2, 0], [0.2, 0.8, 0]], [0, 1], n_bins=4)
        self.assertEqual(result["missing_classes"], ["2"])
        self.assertIsNone(result["macro_f1"])
        self.assertIsNone(result["balanced_accuracy"])
        self.assertFalse(result["per_class"][2]["estimable"])
        self.assertIsNone(result["classwise"][2]["ece"])

    def test_invalid_probabilities_are_rejected(self):
        for values in ([[0.2, 0.2]], [[-0.1, 1.1]], [[float("nan"), 1.0]], [[0.5, 0.5]]):
            with self.subTest(values=values):
                try:
                    labels = [2] if values == [[0.5, 0.5]] else [0]
                    evaluate_reliability(values, labels)
                except ValueError:
                    continue
                self.fail("invalid scores or out-of-range label accepted")

    def test_zero_true_probability_has_finite_nll(self):
        result = evaluate_reliability([[1.0, 0.0], [0.0, 1.0]], [1, 1])
        self.assertEqual(result["zero_true_probability_count"], 1)
        self.assertTrue(np.isfinite(result["nll"]))

    def test_class_prevalence_is_reported_with_macro_metrics(self):
        scores = [[0.8, 0.2]] * 90 + [[0.8, 0.2]] * 10
        labels = [0] * 90 + [1] * 10
        result = evaluate_reliability(scores, labels, class_names=["common", "rare"])
        self.assertEqual(result["class_support"], {"common": 90, "rare": 10})
        self.assertAlmostEqual(result["accuracy"], 0.9)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)
        self.assertLess(result["macro_f1"], 0.5)

    def test_patient_groups_collapse_multiple_images_to_one_unit(self):
        grouped_scores, grouped_labels, groups = aggregate_by_group(
            [[0.9, 0.1], [0.1, 0.9], [0.2, 0.8]], [0, 0, 1], ["p1", "p1", "p2"]
        )
        self.assertEqual(groups, ["p1", "p2"])
        self.assertEqual(grouped_labels.tolist(), [0, 1])
        self.assertEqual(grouped_scores.shape, (2, 2))
        result = evaluate_reliability(
            [[0.9, 0.1], [0.1, 0.9], [0.2, 0.8]], [0, 0, 1], groups=["p1", "p1", "p2"]
        )
        self.assertEqual(result["unit"], "group")
        self.assertEqual(result["n_observations"], 2)
        with self.assertRaises(ValueError):
            aggregate_by_group([[0.9, 0.1], [0.1, 0.9]], [0, 1], ["same", "same"])

    def test_selective_curve_reports_errors_and_coverage_without_selection(self):
        result = selective_risk_coverage(
            [[0.99, 0.01], [0.75, 0.25], [0.2, 0.8]], [1, 0, 1], thresholds=[0.0, 0.8, 0.95]
        )
        curve = result["curve"]
        self.assertEqual([item["coverage"] for item in curve], [1.0, 2 / 3, 1 / 3])
        self.assertEqual(curve[-1]["retained_error_count"], 1)
        self.assertEqual(curve[1]["deferred_count"], 1)
        self.assertEqual(curve[1]["deferred_class_counts"], {"0": 1, "1": 0})

    def test_invalid_threshold_grid_is_rejected(self):
        for thresholds in ([], [0.5, 0.5], [-0.1], [float("nan")]):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                selective_risk_coverage([[0.6, 0.4]], [0], thresholds=thresholds)


if __name__ == "__main__":
    unittest.main()