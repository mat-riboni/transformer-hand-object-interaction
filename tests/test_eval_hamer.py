"""Tests for evaluating saved HaMeR inference results."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eval_hamer import evaluate_results


class EvaluateResultsTest(unittest.TestCase):
    def test_metrics_use_millimeters_and_wrist_root(self):
        rng = np.random.default_rng(0)
        gt_joints = rng.normal(size=(2, 21, 3)).astype(np.float32) * 0.02
        gt_verts = rng.normal(size=(2, 778, 3)).astype(np.float32) * 0.02
        translation = np.array([0.01, -0.02, 0.03], dtype=np.float32)
        pred_joints = gt_joints + translation
        pred_verts = gt_verts + translation

        with tempfile.TemporaryDirectory() as tmp:
            results_path = Path(tmp) / "results.npz"
            np.savez(
                results_path,
                pred_verts=pred_verts,
                pred_joints=pred_joints,
                gt_verts=gt_verts,
                gt_joints=gt_joints,
            )
            metrics = evaluate_results(results_path)

        expected_error_mm = np.linalg.norm(translation) * 1000
        self.assertAlmostEqual(metrics["MPJPE"], expected_error_mm, places=4)
        self.assertAlmostEqual(metrics["MPVPE"], expected_error_mm, places=4)
        self.assertAlmostEqual(metrics["RRJ"], 0, places=4)
        self.assertAlmostEqual(metrics["RRV"], 0, places=4)
        self.assertAlmostEqual(metrics["PAJ"], 0, places=4)
        self.assertAlmostEqual(metrics["PAV"], 0, places=4)
        self.assertEqual(metrics["n_samples"], 2)

    def test_rejects_missing_metric_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_path = Path(tmp) / "incomplete.npz"
            np.savez(results_path, pred_joints=np.zeros((1, 21, 3)))
            with self.assertRaisesRegex(ValueError, "missing required arrays"):
                evaluate_results(results_path)


if __name__ == "__main__":
    unittest.main()
