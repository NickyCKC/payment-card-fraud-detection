"""Exhaustive checks for monotone gates, indivisible score ties and validation-only fallback."""
# SPDX-License-Identifier: GPL-3.0-only
import itertools
import unittest
import numpy as np
from scripts.confirmation_rule import calibrate, counts, flags


class ConfirmationRuleTests(unittest.TestCase):
    def test_frontier_matches_exhaustive_two_threshold_search(self):
        rng = np.random.default_rng(42)
        y = np.r_[np.ones(4, dtype=int), np.zeros(8, dtype=int)]
        for _ in range(20):
            forest = rng.choice([.1, .9], size=len(y))
            cat = rng.choice([0, .2, .4, .8, 1.0], size=len(y))
            cutoffs = [None, *sorted(set(cat))]
            for target in [0, .125, .25, .5]:
                candidates = []
                for confirm, rescue in itertools.product(cutoffs, repeat=2):
                    if (float('inf') if confirm is None else confirm) > (float('inf') if rescue is None else rescue):
                        continue
                    rule = {'kind': 'gated', 'forest_threshold': .5,
                        'confirm_threshold': confirm, 'rescue_threshold': rescue}
                    tp, fp = counts(y, flags(forest, cat, rule))
                    if fp / 8 <= target:
                        candidates.append((tp, fp))
                expected = min(candidates, key=lambda c: (-c[0], c[1]))
                actual = calibrate(y, forest, cat, .5, target)
                self.assertEqual((actual['validation_tp'], actual['validation_fp']), expected)

    def test_shared_score_ties_cannot_be_split_and_empty_forest_branch_is_supported(self):
        y = np.array([1, 1, 0, 0, 0, 0])
        forest, cat = np.zeros(6), np.full(6, .5)
        rule = calibrate(y, forest, cat, .9, .25)
        self.assertEqual(counts(y, flags(forest, cat, rule)), (0, 0))

    def test_no_validation_dominance_keeps_the_original_rule_exactly(self):
        y = np.array([1, 1, 0, 0])
        forest, cat = np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1])
        rule = calibrate(y, forest, cat, .5, .5, dominance=True)
        self.assertEqual(rule['kind'], 'baseline')
        np.testing.assert_array_equal(flags(forest, cat, rule), forest >= .5)

    def test_confirmation_and_rescue_apply_to_the_intended_strata(self):
        rule = {'kind': 'gated', 'forest_threshold': .5, 'confirm_threshold': .3, 'rescue_threshold': .8}
        np.testing.assert_array_equal(flags([1, 1, 0, 0], [.3, .7, .8, .5], rule), [1, 1, 1, 0])
        with self.assertRaises(ValueError):
            flags([1], [.8], {**rule, 'confirm_threshold': .9})
