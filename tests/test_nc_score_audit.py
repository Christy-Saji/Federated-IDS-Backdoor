"""Verify that the score audit keeps threshold calibration out of evaluation."""

from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.baselines.audit_nc_scores import audit


RESULTS = Path(__file__).resolve().parents[1] / "results"


class TestNCScoreAudit(unittest.TestCase):
    def test_archived_inbounds_free_operating_point(self):
        report = audit(RESULTS / "calibration/nc_null.csv",
                       RESULTS / "baselines/nc_roc_inbounds_free.csv")

        self.assertEqual(report["evaluation_seeds"], list(range(100, 110)))
        self.assertAlmostEqual(report["auc"], 0.85)
        self.assertEqual(report["correctly_ranked_pairs"], 9)
        self.assertEqual(report["true_positives"], 0)
        self.assertEqual(report["false_positives"], 0)

    def test_rejects_reused_calibration_seed(self):
        calibration = ([{"clean_model_seed": "0"}], {"threshold_p95": "3.5"})
        evaluation = ([{"seed": "0", "model": "clean", "max_anomaly_index": "3.5"}],
                      {"trigger": "inbounds_free"})
        with patch("scripts.baselines.audit_nc_scores.read_archive",
                   side_effect=[calibration, evaluation]):
            with self.assertRaisesRegex(ValueError, "also used for calibration"):
                audit(None, None)
