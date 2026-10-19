"""Verify the requested recall-under-per-period-FPR selection rule."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest

try:
    from scripts import select_original_card_solution as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class SolutionSelectionTests(unittest.TestCase):
    def test_period_breach_rejects_an_attractive_pooled_policy(self):
        points = [{'tp': 8, 'fp': 2, 'fn': 2, 'tn': 998, 'false_positive_rate': .002},
                  {'tp': 8, 'fp': 0, 'fn': 2, 'tn': 9000, 'false_positive_rate': 0},
                  {'tp': 8, 'fp': 0, 'fn': 2, 'tn': 9000, 'false_positive_rate': 0}]
        candidate = subject.summarize(points)
        self.assertLess(candidate['false_positive_rate'], .001)
        self.assertEqual(candidate['period_fpr_breaches'], 1)
        with self.assertRaises(ValueError):
            subject.rank_candidates({'breach': candidate})

    def test_more_fraud_caught_wins_then_fewer_false_alarms_break_ties(self):
        candidates = {'low_recall': {'counts': {'tp': 10, 'fp': 1}, 'period_fpr_breaches': 0},
            'winner': {'counts': {'tp': 11, 'fp': 3}, 'period_fpr_breaches': 0},
            'more_alarms': {'counts': {'tp': 11, 'fp': 4}, 'period_fpr_breaches': 0},
            'ineligible': {'counts': {'tp': 20, 'fp': 5}, 'period_fpr_breaches': 1}}
        self.assertEqual(subject.rank_candidates(candidates), ['winner', 'more_alarms', 'low_recall'])

    def test_rejects_inconsistent_denominators_and_missing_periods(self):
        point = {'tp': 1, 'fn': 1, 'fp': 1, 'tn': 999, 'false_positive_rate': .01}
        with self.assertRaises(ValueError):
            subject.summarize([point] * 3)
        with self.assertRaises(ValueError):
            subject.summarize([point])
