"""Guard against interpreting equal capture counts as identical fraud cases."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np

try:
    from scripts.audit_seed_overlap import overlap
except ModuleNotFoundError:
    overlap = None


@unittest.skipIf(overlap is None, 'Optional experiment dependencies not installed')
class SeedOverlapTests(unittest.TestCase):
    def test_equal_caught_counts_can_hide_different_fraud_cases(self):
        result = overlap([1, 1, 1, 0, 0], np.array([[1, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=bool))
        self.assertEqual(result, {'frauds': 3, 'genuine': 2, 'frauds_caught_by_all': 1,
            'frauds_caught_by_any': 3, 'frauds_missed_by_all': 0,
            'genuine_flagged_by_all': 0, 'genuine_flagged_by_any': 2})

    def test_rejects_scores_misalignment_and_single_class_labels(self):
        for y, flags in [([0, 1], np.ones((2, 3), dtype=bool)), ([0, 1], np.ones((2, 2))),
                         ([0, 0], np.ones((2, 2), dtype=bool))]:
            with self.assertRaises(ValueError):
                overlap(y, flags)
