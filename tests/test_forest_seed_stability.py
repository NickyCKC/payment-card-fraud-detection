"""Fixed averaging, copied parameters, and binding the mean to its individual freeze."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from scripts import run_forest_seed_stability as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class ForestSeedStabilityTests(unittest.TestCase):
    def test_three_equal_members_preserve_float64_mean_and_do_not_mutate_inputs(self):
        vectors = [np.array([.1, .8], dtype=np.float32), np.array([.4, .2]), np.array([.7, .5])]
        before = [v.copy() for v in vectors]
        expected = np.stack([v.astype(np.float64) for v in vectors]).mean(axis=0)
        np.testing.assert_array_equal(subject.equal_mean(vectors), expected)
        for a, b in zip(vectors, before):
            np.testing.assert_array_equal(a, b)

    def test_rejects_missing_misaligned_or_invalid_members(self):
        for vectors in [[[.1], [.2]], [[.1], [.2, .3], [.4]], [[np.nan], [.1], [.2]],
                        [[1.1], [.1], [.2]], [[], [], []]]:
            with self.assertRaises(ValueError):
                subject.equal_mean(vectors)

    def test_seed_changes_do_not_modify_other_reference_parameters(self):
        original = {'name': 'forest_time_cycle', 'kind': 'random_forest', 'smote': False, 'time_view': 'cycle',
            'period_seconds': 86400, 'params': {'random_state': 42, 'min_samples_leaf': 5, 'n_estimators': 300,
                'class_weight': 'balanced', 'n_jobs': 4}}
        before = copy.deepcopy(original)
        config = {'reference_seed': 42, 'additional_seeds': [7, 19], 'reference_model': original['name'],
            'mean_member_order': ['forest_time_cycle', 'forest_seed_7', 'forest_seed_19'], 'mean_name': 'forest_seed_mean'}
        candidates = subject.candidates(config, {'identity': {'candidate_settings': [original]}})
        for candidate, seed in zip(candidates, [7, 19]):
            expected = copy.deepcopy(original)
            expected['name'] = f'forest_seed_{seed}'
            expected['params']['random_state'] = seed
            self.assertEqual(candidate, expected)
        self.assertEqual(original, before)

    def test_mean_freeze_detects_a_changed_individual_freeze(self):
        identity = {'test': 'identity'}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / 'freeze.json'
            path.write_text(json.dumps({'identity': identity}), encoding='utf-8')
            (output / 'mean-freeze.json').write_text(json.dumps({'identity': identity,
                'individual_freeze_sha256': subject.base.digest(path)}), encoding='utf-8')
            subject.checked_freezes(output, identity)
            path.write_text(json.dumps({'identity': identity, 'changed': True}), encoding='utf-8')
            with self.assertRaises(ValueError):
                subject.checked_freezes(output, identity)
