"""Independent exhaustive checks of inclusive thresholds and score ties."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np

try:
    from scripts.audit_ranking_headroom import empirical_ceiling
except ModuleNotFoundError:
    empirical_ceiling = None


@unittest.skipIf(empirical_ceiling is None, 'Optional experiment dependencies not installed')
class RankingHeadroomTests(unittest.TestCase):
    def test_mixed_ties_cannot_be_split_to_claim_extra_recall(self):
        y = [1, 0, 0, 1, 0, 0]
        s = [.9, .8, .8, .8, .2, 0]
        result = empirical_ceiling(y, s, .25)
        self.assertEqual((result['tp'], result['fp'], result['threshold']), (1, 0, .9))

    def test_matches_exhaustive_unique_threshold_search(self):
        rng = np.random.default_rng(42)
        for _ in range(30):
            y = np.r_[np.ones(7, dtype=int), np.zeros(93, dtype=int)]
            s = rng.integers(0, 15, len(y)) / 14
            for target in [0, .001, .1, .5, 1]:
                choices = [(0, 0)]
                for threshold in np.unique(s):
                    flags = s >= threshold
                    tp, fp = int(np.sum(flags & (y == 1))), int(np.sum(flags & (y == 0)))
                    if fp / 93 <= target:
                        choices.append((tp, fp))
                best = min(choices, key=lambda c: (-c[0], c[1]))
                measured = empirical_ceiling(y, s, target)
                self.assertEqual((measured['tp'], measured['fp']), best)

    def test_rank_preserving_transform_and_input_order_do_not_change_counts(self):
        y, s = np.array([1, 0, 1, 0]), np.array([.9, .7, .6, .1])
        a = empirical_ceiling(y, s, .5)
        b = empirical_ceiling(y[::-1], 2 * s[::-1] + 3, .5)
        self.assertEqual([a[k] for k in ['tp', 'fp']], [b[k] for k in ['tp', 'fp']])

    def test_rejects_nonfinite_misaligned_and_single_class_input(self):
        for y, s, target in [([0, 1], [0, np.nan], .1), ([0, 0], [0, 1], .1),
                              ([0, 1], [0], .1), ([0, 2], [0, 1], .1),
                              ([0, 1], [0, 1], -.1)]:
            with self.assertRaises(ValueError):
                empirical_ceiling(y, s, target)
