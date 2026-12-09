"""Clean-probe thresholds use only the clean development observations."""

import unittest

from scripts.baselines.audit_clean_probe import summarize_pairs


class TestCleanProbeAudit(unittest.TestCase):
    def test_calibration_excludes_poisoned_and_held_out_scores(self):
        rows = [
            {"seed": 0, "clean_gap": 0.02, "poisoned_gap": 0.90},
            {"seed": 1, "clean_gap": 0.01, "poisoned_gap": 0.90},
            {"seed": 2, "clean_gap": 0.03, "poisoned_gap": 0.90},
            {"seed": 3, "clean_gap": 0.11, "poisoned_gap": 0.30},
            {"seed": 4, "clean_gap": 0.03, "poisoned_gap": 0.02},
        ]

        report = summarize_pairs(rows)

        self.assertEqual(report["threshold"], 0.03)
        self.assertEqual(report["held_out_seeds"], [3, 4])
        self.assertEqual(report["correctly_ranked_pairs"], 1)
        self.assertEqual(report["true_positives"], 1)
        self.assertEqual(report["false_positives"], 1)

    def test_rejects_missing_seed(self):
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            summarize_pairs([{"seed": 0}])
