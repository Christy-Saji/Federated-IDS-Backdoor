"""Check Phase 3 intake against matched controls and held-out seed requirements."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.baselines.audit_client_alerts import read_csv
from scripts.gates.phase3_evidence import archived_comparison, review_detector, review_robustness


ARCHIVE = Path(__file__).resolve().parents[1] / "results/phase3-fltrust-evidence.csv"


class TestPhase3Evidence(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "scores.csv"
        self.archived, self.comparison = archived_comparison(read_csv(ARCHIVE))

    def write_rows(self, rows):
        with self.file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_static_comparison_keeps_seed_as_the_unit(self):
        self.assertEqual(self.comparison["seeds"], list(range(5)))
        self.assertAlmostEqual(self.comparison["fltrust_minus_fedavg_raw_asr"], -0.18164893617)
        self.assertAlmostEqual(self.comparison["exact_two_sided_wilcoxon_p"], 0.0625)

    def test_robustness_requires_matching_baseline_and_clean_control(self):
        rows = [{"seed": seed, "baseline_run_id": self.archived[seed]["run_id"],
                 "artifact_id": f"test-fixture-{seed}", "raw_asr": self.archived[seed]["raw_asr"],
                 "delta_asr": self.archived[seed]["delta_asr"], "detection_auc": "0.75", "macro_f1": "0.5",
                 "honest_exclusions": 4, "honest_client_rounds": 120} for seed in (3, 4)]
        self.write_rows(rows)
        report = review_robustness(self.file, self.archived)
        self.assertEqual(report["status"], "ready_for_provenance_review")
        self.assertEqual(report["held_out_results"][0]["raw_asr_change"], 0.0)

        rows[0]["delta_asr"] = "0.0"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "matched clean control"):
            review_robustness(self.file, self.archived)

        rows[0]["baseline_run_id"] = self.archived[4]["run_id"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "matched baseline run"):
            review_robustness(self.file, self.archived)

    def test_detector_gate_requires_each_held_out_seed(self):
        rows = [{"seed": seed, "artifact_id": f"test-fixture-{seed}", "attack_auc": auc,
                 "control_auc": "0.60", "poisoned_alerts": 50, "poisoned_client_rounds": 80,
                 "honest_alerts": 4, "honest_client_rounds": 120,
                 "clean_alerts": 5, "clean_client_rounds": 200} for seed, auc in ((3, "0.75"), (4, "0.74"))]
        self.write_rows(rows)
        report = review_detector(self.file)
        self.assertFalse(report["auc_gate_met"])
        self.assertTrue(report["held_out_results"][0]["auc_gate_met"])
        self.assertFalse(report["held_out_results"][1]["auc_gate_met"])

        rows[1]["seed"] = 2
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "one held-out evidence row"):
            review_detector(self.file)

    def test_detector_rejects_duplicate_evidence_column(self):
        header = ("seed,artifact_id,attack_auc,control_auc,poisoned_alerts,poisoned_client_rounds,"
                  "honest_alerts,honest_client_rounds,clean_alerts,clean_client_rounds,attack_auc\n")
        self.file.write_text(header + "3,fixture-3,0.40,0.50,50,80,4,120,5,200,0.85\n"
                             "4,fixture-4,0.40,0.50,50,80,4,120,5,200,0.85\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "each evidence column exactly once"):
            review_detector(self.file)
