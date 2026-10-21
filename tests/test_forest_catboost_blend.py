"""Check fixed blend weights, preserved forest control and input alignment."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from scripts.blend_forest_catboost import combine


class ForestCatBoostBlendTests(unittest.TestCase):
    def test_fixed_weights_and_forest_control(self):
        forest, cat = np.array([.1, .9, 1.0]), np.array([.8, .2, 0])
        for rule, weight in [('forest_only', 1), ('forest_25', .25), ('forest_50', .5), ('forest_75', .75)]:
            np.testing.assert_array_equal(combine(forest, cat, rule), weight * forest + (1 - weight) * cat)
        np.testing.assert_array_equal(combine(forest, cat, 'forest_only'), forest)

    def test_invalid_alignment_scores_and_rules_are_rejected(self):
        for left, right, rule in [([1], [1, 0], 'forest_50'), ([float('nan')], [0], 'forest_50'),
                ([1.1], [0], 'forest_50'), ([], [], 'forest_50'), ([.5], [.5], 'other')]:
            with self.assertRaises(ValueError):
                combine(left, right, rule)
