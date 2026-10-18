"""Combination behavior, frozen-threshold transfer, and period eligibility."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import unittest
import numpy as np

try:
    from scripts import combine_saved_scores as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class ScoreCombinationTests(unittest.TestCase):
    def test_rules_differ_on_disagreeing_models_without_mutating_inputs(self):
        a, b = np.array([.8, .1, .4]), np.array([.2, .9, .4])
        np.testing.assert_allclose(subject.combine(a, b, 'mean'), [.5, .5, .4])
        np.testing.assert_allclose(subject.combine(a, b, 'maximum'), [.8, .9, .4])
        np.testing.assert_array_equal(a, [.8, .1, .4])
        np.testing.assert_array_equal(b, [.2, .9, .4])

    def test_validation_threshold_transfers_unchanged_despite_later_drift(self):
        y = np.array([1, 1, 0, 0])
        validation = subject.combine([.9, .8, .1, .2], [.7, .8, .2, .2], 'mean')
        frozen = subject.base.validation_points(y, validation, [0])[0]
        frozen = json.loads(json.dumps(frozen))
        evaluation = subject.combine([.9, .1, .9, .8], [.9, .1, .9, .8], 'mean')
        result = subject.base.apply_frozen_points(y, evaluation, [frozen])[0]
        self.assertEqual(result['threshold'], frozen['threshold'])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 2, 1))

    def test_low_pooled_fpr_cannot_hide_a_period_breach(self):
        points = [{'tp': 8, 'fp': 2, 'fn': 2, 'tn': 998, 'false_positive_rate': .002},
                  {'tp': 8, 'fp': 0, 'fn': 2, 'tn': 9000, 'false_positive_rate': 0}]
        result = subject.pooled(points, .001)
        self.assertLess(result['false_positive_rate'], .001)
        self.assertEqual(result['period_fpr_breaches'], 1)

    def test_invalid_vectors_and_unknown_rule_are_rejected(self):
        for a, b, rule in [([.1], [.1, .2], 'mean'), ([np.nan], [.2], 'mean'),
                           ([1.1], [.2], 'maximum'), ([-.1], [.2], 'mean'),
                           ([[.1]], [[.2]], 'mean'), ([], [], 'mean'), ([.1], [.2], 'other')]:
            with self.assertRaises(ValueError):
                subject.combine(a, b, rule)
