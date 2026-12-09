"""Checks for held-out, offline FLTrust alert evaluation."""

from pathlib import Path
import unittest

import numpy as np

from scripts.baselines.audit_client_alerts import audit, summarize_held_out


RESULTS = Path(__file__).resolve().parents[1] / "results"


class TestClientAlertAudit(unittest.TestCase):
    def test_shadow_alerts_are_distinct_from_recorded_exclusions(self):
        scores = np.array([[0.8, 0.5, 0.9]])
        labels = np.array([True, False, False])
        removed = np.array([[False, False, True]])
        summary = {"run_id": "fixture", "final": {"macro_f1": 0.6}}

        result = summarize_held_out((scores, labels, removed, summary), 0.5)

        self.assertEqual(result["shadow_alerts"], {"malicious": 1, "honest": 1})
        self.assertEqual(result["recorded_exclusions"], {"malicious": 0, "honest": 1})

    def test_archived_alerts_use_disjoint_seeds_and_keep_score_orientation(self):
        report = audit(RESULTS)
        self.assertEqual(report["calibration_seeds"], [0, 1, 2])
        self.assertEqual(report["evaluation_seeds"], [3, 4])
        self.assertEqual(report["calibration_client_rounds"], 600)

        cohorts = report["cohorts"]
        self.assertEqual(sum(row["shadow_alerts"]["honest"] for row in cohorts["clean"]), 37)
        self.assertEqual(sum(row["shadow_alerts"]["malicious"] for row in cohorts["inbounds_free"]), 88)
        self.assertEqual(sum(row["shadow_alerts"]["malicious"] for row in cohorts["oob_999"]), 15)
        self.assertLess(cohorts["oob_999"][0]["mean_round_auc"], 0.5)
