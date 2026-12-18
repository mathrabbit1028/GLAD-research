"""The test split uses a previously saved composite threshold, including ties."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.evaluate_prefix_conditional import (
    baseline_comparison, final_threshold, fixed_threshold_metrics,
)


class PrefixEvaluationTests(unittest.TestCase):
    model = SimpleNamespace(layers=5, trained_depth=5)

    def test_threshold_after_last_head_is_required(self):
        state = {"version": 2, "prefix_gates": [
            {"depth": 5, "mode": "composite", "threshold": .64},
            {"depth": 6, "mode": "composite", "threshold": .85},
        ]}
        self.assertEqual(final_threshold(self.model, state)[0], .85)
        state["prefix_gates"].pop()
        with self.assertRaisesRegex(ValueError, "depth 6"):
            final_threshold(self.model, state)
        self.assertEqual(final_threshold(self.model, {"version": 1})[0], .5)

    def test_confusion_at_saved_boundary_and_ties(self):
        metrics = fixed_threshold_metrics([.8, .9, .7, .8, .95], [0, 0, 0, 1, 1], .8)
        self.assertEqual(metrics["confusion"], {
            "true_negative": 2, "false_positive": 1, "false_negative": 1, "true_positive": 1,
        })
        self.assertEqual(metrics["false_positive_rate"], 1 / 3)
        self.assertEqual(metrics["true_positive_rate"], 1 / 2)
        self.assertFalse(metrics["threshold_fitted_on_test"])

    def test_matched_baseline_uses_its_own_frozen_threshold(self):
        result = dict(dataset="example", seed=0, data_sha256="same", score_formula="same",
                      score_dtype="same", auroc=1., average_precision=1.,
                      false_positive_rate=0., true_positive_rate=1.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            path.write_text("graph_index,is_anomaly,anomaly_score\n0,0,0.7\n1,1,0.8\n")
            old = dict(result, predictions_csv=str(path), fixed_threshold_metrics={"threshold": .75})
            comparison = baseline_comparison(result, [0, 1], [0, 1], {"runs": [old]}, Path(tmp) / "results.json")
            self.assertEqual(comparison["false_positive_rate_delta"], 0.)
            self.assertEqual(comparison["true_positive_rate_delta"], 0.)


if __name__ == "__main__":
    unittest.main()
