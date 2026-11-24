"""Synthetic checks for oracle-score diagnostics and hypothetical filtering."""
import unittest

from scripts.analyze_best_mode_probabilities import diagnose, summarize


class ProbabilityDiagnosticsTest(unittest.TestCase):
    def test_low_score_mode_is_only_miss_recovery(self):
        row = diagnose([.7, .2, .07, .02, .009, .001], [5, 4, 3, 2.5, 2.2, .5])
        self.assertEqual(row["best_probability_rank"], 6)
        self.assertAlmostEqual(row["top1_regret_m"], 4.5)
        result = summarize([row])
        self.assertEqual(result["thresholds"]["0.01"]["best_below_count"], 1)
        self.assertEqual(result["thresholds"]["0.15"]["recoveries_lost_by_score_filter"], 1)

    def test_filter_can_keep_a_success_without_keeping_oracle(self):
        row = diagnose([.7, .2, .07, .02, .009, .001], [5, 1.5, 3, 2.5, 2.2, .5])
        result = summarize([row])
        self.assertEqual(result["thresholds"]["0.15"]["best_below_count"], 1)
        self.assertEqual(result["thresholds"]["0.15"]["recoveries_lost_by_score_filter"], 0)

    def test_equal_paths_do_not_imply_ranking_regret(self):
        row = diagnose([.7, .2, .07, .02, .009, .001], [1]*6)
        self.assertEqual(row["best_tie_count"], 6)
        self.assertEqual(row["best_probability_rank"], 1)
        self.assertEqual(row["top1_regret_m"], 0)

    def test_logits_rejected(self):
        with self.assertRaises(ValueError):
            diagnose([6, 5, 4, 3, 2, 1], [1]*6)


if __name__ == "__main__":
    unittest.main()
