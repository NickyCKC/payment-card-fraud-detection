"""Order-statistic indexing, exact boundary handling, and nominal-binomial margin."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import math
import unittest

import numpy as np

try:
    from scripts import calibrate_genuine_scores as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class GenuineScoreCalibrationTests(unittest.TestCase):
    def test_empirical_budget_chooses_largest_permitted_alert_set(self):
        negatives = np.linspace(0, 1, 1000)
        result = subject.calibrate(negatives, .01, 'empirical_budget', .05)
        self.assertEqual(result['allowed_genuine_exceedances'], 10)
        self.assertEqual(result['actual_genuine_exceedances'], 10)
        self.assertEqual(result['negative_boundary_score'], np.sort(negatives)[::-1][10])
        self.assertGreater(result['threshold'], result['negative_boundary_score'])

    def test_quantized_ties_do_not_exceed_budget(self):
        negatives = np.array([.9, .5, .5, .5, .1, .1, 0, 0, 0, 0])
        result = subject.calibrate(negatives, .2, 'empirical_budget', .05)
        self.assertEqual(result['allowed_genuine_exceedances'], 2)
        self.assertEqual(result['actual_genuine_exceedances'], 1)

    def test_guarded_rank_matches_independent_binomial_tail_sum(self):
        n, alpha, delta = 200, .1, .05
        k = subject.guarded_allowance(n, alpha, delta)
        def direct_cdf(last):
            return sum(math.comb(n, j) * alpha ** j * (1 - alpha) ** (n - j) for j in range(last + 1))
        self.assertLessEqual(direct_cdf(k), delta)
        self.assertGreater(direct_cdf(k + 1), delta)
        result = subject.calibrate(np.linspace(0, 1, n), alpha, 'np_guarded', delta)
        self.assertEqual(result['actual_genuine_exceedances'], k)
        self.assertAlmostEqual(result['nominal_iid_violation_bound'], direct_cdf(k), places=12)

    def test_guard_rejects_insufficient_calibration_size(self):
        with self.assertRaises(ValueError):
            subject.guarded_allowance(10, .001, .05)

    def test_float32_zero_boundary_successor_survives_serialization(self):
        result = subject.calibrate(np.zeros(10, dtype=np.float32), .1, 'empirical_budget', .05)
        restored = json.loads(json.dumps(result))
        self.assertGreater(restored['threshold'], 0)
        self.assertFalse((np.zeros(10, dtype=np.float64) >= restored['threshold']).any())
        self.assertTrue((np.array([.1], dtype=np.float32).astype(np.float64) >= restored['threshold'])[0])


if __name__ == '__main__':
    unittest.main()
