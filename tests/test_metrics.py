import unittest

import numpy as np

from c3pdar.evaluation.metrics import matching_scores


class MatchingTests(unittest.TestCase):
    def test_candidates_are_matched_once(self):
        gt = np.array([[0., 0., 1., 1.]])
        points = np.array([[0., 0., 1., 1.], [.1, 0., 1., 1.]])
        scores = matching_scores(points, gt)
        self.assertEqual(scores["distance_attr_recall"], 1.)
        self.assertEqual(scores["distance_attr_precision"], .5)
        self.assertAlmostEqual(scores["distance_attr_f1"], 2 / 3)
