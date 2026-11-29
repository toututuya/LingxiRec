import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from lingxirec.evaluation.hybrid import choose, history_results, ranks_to_positions, target_arrays
from lingxirec.models.neighborhood import (
    PurchaseNeighborhood,
    ease_coefficients,
    fuse,
    history_weights,
    weight_grid,
)


class IndustrialNeighborhoodTests(unittest.TestCase):
    def test_repeat_slice_uses_actual_item_and_keeps_misses(self):
        rows = [{"item_id": i, "history_item_id": "[1, 2]"} for i in (1, 4, 2)]
        result = history_results(rows, {"m": {"actual_item": [0, 1, 2]}})
        self.assertEqual(result["item_in_visible_history"]["requests"], 2)
        self.assertEqual(result["item_in_visible_history"]["actual_item_at_10"]["m"]["hr"], 0.5)
        self.assertEqual(result["item_outside_visible_history"]["actual_item_at_10"]["m"]["hits"], 1)

    def test_ease_equals_ridge_per_item_with_zero_diagonal(self):
        users = [{0, 1}, {0, 1, 2}, {1, 2}, {2, 3}, {1, 3}]
        x = np.array([[int(i in items) for i in range(4)] for items in users])
        b = ease_coefficients(users, 4, 2.0)
        for target in range(4):
            keep = np.arange(4) != target
            design = x[:, keep]
            expected = np.linalg.solve(design.T @ design + 2 * np.eye(3), design.T @ x[:, target])
            np.testing.assert_allclose(b[keep, target], expected, rtol=1e-6, atol=1e-7)
            self.assertEqual(b[target, target], 0)

    def test_train_only_history_counts_and_recency(self):
        cfg = {"history_decay": 0.5, "transition_prior_count": 2.0, "ease_l2": 5.0}
        rows = [
            {"user_id": "a", "history_sids": ["A", "B", "A"], "item_sid": "C"},
            {"user_id": "b", "history_sids": ["D"], "item_sid": "D"},
        ]
        m = PurchaseNeighborhood.fit(rows, "ABCD", cfg)
        self.assertEqual(history_weights([0, 1, 0], 0.5), {0: 1.0, 1: 0.5})
        np.testing.assert_allclose(m.transitions.sum(axis=1), np.ones(4))
        self.assertEqual(m.rank_history(["A"], 4)[0][0], m.indices["C"])
        self.assertEqual(m.rank_history(["D"], 4)[0][0], m.indices["D"])
        for ranked in m.rank_history([], 4):
            self.assertEqual(len(set(ranked)), 4)

    def test_fusion_expands_candidates_and_validation_selection_is_separate(self):
        a = np.array([[0, 1, 2]])
        b = np.array([[3, 0, 4]])
        c = np.array([[3, 1, 0]])
        np.testing.assert_array_equal(fuse((a, b, c), (4, 0, 0), np.arange(5), 10, 3), a)
        hybrid = fuse((a, b, c), (1, 1, 2), np.arange(5), 10, 3)
        self.assertIn(3, hybrid[0])
        self.assertEqual(len(set(hybrid[0])), 3)
        self.assertEqual(len(weight_grid(4)), 15)
        grid = [{"weights": list(w), "actual_item": {"ndcg": 1.0, "hr": 1.0}} for w in weight_grid(4)]
        pick = choose(grid)
        self.assertEqual(pick["overall"], [4, 0, 0])
        self.assertEqual(pick["hybrid"], [3, 1, 0])
        self.assertEqual(pick["behavior"], [0, 4, 0])

    def test_same_sid_is_not_automatically_the_right_product(self):
        rows = [{"item_sid": "A", "item_id": "0"}, {"item_sid": "A", "item_id": "1"}]
        targets, matches = target_arrays(
            rows, {0: "A", 1: "A", 2: "B"}, Counter({1: 3}), SimpleNamespace(indices={"A": 0, "B": 1})
        )
        self.assertEqual(
            ranks_to_positions(np.array([[0, 1], [1, 0]]), targets, matches),
            {"author_sid": [1, 2], "actual_item": [0, 2]},
        )
