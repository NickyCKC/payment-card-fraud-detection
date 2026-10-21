"""Check protected gate optimality against exhaustive threshold pairs and policy invariants."""
# SPDX-License-Identifier: GPL-3.0-only
import itertools
import unittest
import numpy as np
from scripts.protected_confirmation_rule import calibrate, counts, flags


class ProtectedConfirmationTests(unittest.TestCase):
    def test_compressed_search_matches_exhaustive_with_ties_and_empty_branches(self):
        rng = np.random.default_rng(143)
        y = np.r_[np.ones(4, dtype=int), np.zeros(8, dtype=int)]
        for _ in range(30):
            forest = rng.choice([0, .2, .6, .8, 1], size=len(y))
            cat = rng.choice([0, .2, .5, .9, 1], size=len(y))
            for target in [0, .125, .25, .5]:
                actual = calibrate(y, forest, cat, .5, target)
                candidates = []
                for confirm, rescue in itertools.product([None, *set(cat)], repeat=2):
                    if (float('inf') if confirm is None else confirm) > (float('inf') if rescue is None else rescue):
                        continue
                    rule = {**actual, 'confirm_threshold': confirm, 'rescue_threshold': rescue}
                    tp, fp = counts(y, flags(forest, cat, rule))
                    if fp <= int(target * 8):
                        candidates.append((tp, fp))
                self.assertEqual((actual['validation_tp'], actual['validation_fp']), min(candidates, key=lambda p: (-p[0], p[1])))
                self.assertEqual(actual['protected_validation_fp'], 0)

    def test_strong_forest_alert_survives_low_cat_score(self):
        y = np.array([1, 1, 0, 0])
        forest, cat = np.array([.95, .7, .8, .1]), np.array([0, .9, .2, .1])
        rule = calibrate(y, forest, cat, .5, 0)
        self.assertEqual(rule['protected_threshold'], .95)
        np.testing.assert_array_equal(flags(forest, cat, rule), [1, 1, 0, 0])

    def test_empty_original_alerts_and_dominance_fallback(self):
        y = np.array([1, 1, 0, 0])
        rule = calibrate(y, [1, 1, 0, 0], [0, 0, 1, 1], .5, .5, True)
        self.assertEqual(rule['kind'], 'baseline')
        rule = calibrate(y, [.1, .2, .3, .4], [.9, .8, .2, .1], None, 0)
        self.assertIsNone(rule['protected_threshold'])
        self.assertEqual(counts(y, flags([.1, .2, .3, .4], [.9, .8, .2, .1], rule)), (2, 0))

    def test_protection_and_threshold_order_are_enforced(self):
        with self.assertRaises(ValueError):
            flags([.4], [.9], {'kind': 'protected_gated', 'forest_threshold': .5,
                'protected_threshold': .3, 'confirm_threshold': .5, 'rescue_threshold': .8})
