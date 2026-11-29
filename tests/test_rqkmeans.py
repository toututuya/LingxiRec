import unittest

import numpy as np
import torch

from lingxirec.rqkmeans.quantize import fit_level, nearest, row_ids, sid_summary


class RqKmeansTests(unittest.TestCase):
    def test_numeric_export_order_and_catalog_agreement(self):
        self.assertEqual(row_ids({"20": {}, "3": {}}, {"3": [], "20": []}), [3, 20])
        with self.assertRaises(ValueError):
            row_ids({"03": {}, "3": {}}, {"3": [], "4": []})
        with self.assertRaises(ValueError):
            row_ids({"3": {}, "4": {}}, {"3": [], "5": []})

    def test_multilevel_residuals_reencode_and_objective_converges(self):
        x = torch.tensor(np.random.default_rng(7).normal(size=(36, 5)), dtype=torch.float64)
        cfg = {"seed": 42, "n_init": 2, "max_iter": 300, "tol": 1e-4, "restart_spread_threshold": 1}
        residual = x.clone()
        reconstruction = torch.zeros_like(x)
        previous = residual.square().sum().item()
        codes = []
        for level in range(3):
            centers, labels, record = fit_level(residual, 4, level, cfg)
            torch.testing.assert_close(labels, nearest(residual, centers))
            reconstruction += centers[labels]
            residual -= centers[labels]
            trace = record["initializations"][record["winning_restart"]]["trace"]
            self.assertTrue(all(b["inertia"] <= a["inertia"] + 1e-9 for a, b in zip(trace, trace[1:])))
            self.assertEqual(trace[-1]["empty"], 0)
            self.assertLessEqual(trace[-1]["max_centroid_shift"], cfg["tol"])
            self.assertLess(trace[-1]["inertia"], previous)
            previous = trace[-1]["inertia"]
            codes.append(labels.numpy())
        torch.testing.assert_close(x, reconstruction + residual)
        stats = sid_summary(np.stack(codes, axis=1), 4)
        self.assertEqual(stats["items"], 36)
        known = sid_summary(np.array([[0, 1], [0, 1], [1, 1]]), 2)
        self.assertEqual((known["collision_groups"], known["colliding_items"]), (1, 2))
