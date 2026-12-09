"""The honest-client threshold must ignore held-out scores."""

import unittest

from scripts.baselines.audit_honest_clients import summarize


class TestHonestClientAudit(unittest.TestCase):
    def test_threshold_is_frozen_before_held_out_evaluation(self):
        report = summarize({0: [0.01, 0.03], 1: [0.02], 2: [0.00],
                            3: [0.06, 0.03], 4: [0.02]})
        self.assertEqual(report["threshold"], 0.03)
        self.assertEqual(report["false_positives"], 1)
        self.assertEqual(report["evaluated_honest_clients"], 3)
