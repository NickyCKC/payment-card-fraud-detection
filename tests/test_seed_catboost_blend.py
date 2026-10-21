"""Check fixed aggregation semantics, seed symmetry and alignment boundaries."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from scripts.blend_seed_catboost import combine


class SeedCatBoostBlendTests(unittest.TestCase):
    def test_seed_aggregates_use_pointwise_values_and_preserve_control(self):
        a, b, c, cat = [np.array(v) for v in [[.2, .9], [.6, .7], [.8, .1], [.4, .8]]]
        np.testing.assert_array_equal(combine(a, b, c, cat, 'forest_only'), a)
        np.testing.assert_array_equal(combine(a, b, c, cat, 'single_blend'), .75 * a + .25 * cat)
        for rule, expected in [('minimum', np.array([.2, .1])), ('median', np.array([.6, .7])),
                ('mean', np.mean([a, b, c], axis=0))]:
            np.testing.assert_array_equal(combine(a, b, c, cat, rule), .75 * expected + .25 * cat)
            np.testing.assert_allclose(combine(c, a, b, cat, rule), combine(a, b, c, cat, rule), rtol=0, atol=1e-15)

    def test_bad_probabilities_shapes_and_rule_are_rejected(self):
        for vectors, rule in [(([.1], [.2], [.3, .4], [.5]), 'mean'),
                (([float('nan')], [.2], [.3], [.5]), 'median'),
                (([.1], [.2], [.3], [1.1]), 'minimum'),
                (([], [], [], []), 'mean'), (([.1], [.2], [.3], [.5]), 'other')]:
            with self.assertRaises(ValueError):
                combine(*vectors, rule)
