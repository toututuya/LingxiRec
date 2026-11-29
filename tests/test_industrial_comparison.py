import unittest

from lingxirec.evaluation.comparison import paired_statistics


class PairedMetricsTest(unittest.TestCase):
    def test_identical_predictions_have_zero_uncertainty(self):
        result = paired_statistics([1, 0, 4], [1, 0, 4], ["a", "a", "b"], replicates=123)
        self.assertEqual(result["ndcg_at_10"]["user_cluster_ci95"], [0, 0])
        self.assertEqual((result["shared_hits"], result["lost_hits"], result["gained_hits"]), (2, 0, 0))

    def test_resampling_includes_all_requests_for_each_user(self):
        result = paired_statistics([0, 0, 1], [1, 1, 0], ["a", "a", "b"])
        self.assertAlmostEqual(result["hr_at_10"]["delta"], 1 / 3)
        self.assertEqual(result["ndcg_at_10"]["user_cluster_ci95"], [-1, 1])
        self.assertEqual((result["gained_hits"], result["lost_hits"]), (2, 1))
