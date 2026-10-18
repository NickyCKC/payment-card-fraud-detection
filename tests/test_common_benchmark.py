"""Boundary, leakage, frozen-threshold, and checkpoint checks on toy fixtures."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from scripts import run_common_benchmark as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class CommonBenchmarkTests(unittest.TestCase):
    def test_stable_disjoint_time_groups(self):
        times = np.array([5, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9])
        first = subject.chronological_indices(times, [0.5, 0.8])
        second = subject.chronological_indices(times, [0.5, 0.8])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(len(times)))
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertLess(times[first['train']].max(), times[first['validation']].min())
        self.assertLess(times[first['validation']].max(), times[first['evaluation']].min())
        ordered = np.concatenate(list(first.values()))
        self.assertLess(np.where(ordered == 2)[0][0], np.where(ordered == 3)[0][0])

    def test_reject_empty_timestamp_partition(self):
        with self.assertRaises(ValueError):
            subject.chronological_indices(np.ones(20), [0.6, 0.8])

    def test_feature_allowlist(self):
        frame = pd.DataFrame(np.zeros((2, 31)), columns=[*subject.FEATURES, 'Class'])
        frame['Class'] = [0, 1]
        self.assertEqual(subject.feature_matrix(frame).shape, (2, 30))
        frame['row_id'] = [1, 2]
        with self.assertRaises(ValueError):
            subject.feature_matrix(frame)

    def test_evaluation_uses_threshold_without_retuning(self):
        points = subject.validation_points(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.9]), [0.0])
        with patch.object(subject, 'select_threshold', side_effect=AssertionError('Must not retune')):
            result = subject.apply_frozen_points(np.array([0, 0, 1, 1]), np.array([0.7, 0.8, 0.6, 0.9]), points)
        self.assertEqual(result[0]['threshold'], points[0]['threshold'])
        self.assertEqual(result[0]['fp'], 2)
        self.assertEqual(result[0]['false_positive_rate'], 1.0)

    def test_sampler_receives_training_arrays_only(self):
        x = np.arange(60, dtype=float).reshape(20, 3)
        y = np.array([0] * 14 + [1] * 6)
        candidate = {'kind': 'random_forest', 'smote': True,
                     'params': {'n_estimators': 2, 'random_state': 42, 'n_jobs': 1}}
        config = {'smote': {'random_state': 42, 'k_neighbors': 2}}
        with patch.object(subject.SMOTE, 'fit_resample', return_value=(x, y)) as sampler:
            model, report = subject.fit_candidate(candidate, x, y, config)
        np.testing.assert_array_equal(sampler.call_args.args[0], x)
        np.testing.assert_array_equal(sampler.call_args.args[1], y)
        self.assertEqual(report['rows_after'], 20)
        self.assertEqual(model.n_jobs, 1)

    def test_checkpoint_rejects_changed_inputs_and_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            artifact = output / 'toy.joblib'
            artifact.write_bytes(b'toy artifact')
            current = {'config': {'seed': 42}}
            record = {'identity': current, 'artifact_hashes': {'.joblib': subject.digest(artifact)}}
            subject.write_json(output / 'toy.json', record)
            self.assertEqual(subject.checked_checkpoint(output, 'toy', current), record)
            with self.assertRaises(ValueError):
                subject.checked_checkpoint(output, 'toy', {'config': {'seed': 43}})
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                subject.checked_checkpoint(output, 'toy', current)

    def test_fit_resume_freeze_and_one_time_evaluation(self):
        frame = pd.DataFrame(np.zeros((60, 31)), columns=[*subject.FEATURES, 'Class'])
        frame['Time'] = np.arange(60)
        frame['Class'] = np.arange(60) % 2
        matrix = subject.feature_matrix(frame)
        splits = subject.chronological_indices(frame['Time'].to_numpy(), [0.6, 0.8])
        config = {'seed': 42, 'smote': {}, 'false_positive_targets': [0.1],
                  'primary_false_positive_target': 0.1,
                  'candidates': [{'name': 'toy', 'kind': 'random_forest', 'smote': False,
                                  'params': {'n_estimators': 2, 'random_state': 42}}],
                  'latency': {'batch_sizes': [1], 'rounds': 1, 'warmup_calls': 1,
                              'single_calls_per_round': 1, 'threads': 1}}
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            output = base / 'run'
            config_path = base / 'config.json'
            subject.write_json(config_path, config)
            with patch.object(subject, 'CONFIG', config_path), patch.object(subject, 'read_data',
                    return_value=(frame, matrix, splits, {'toy': 'stable split'})):
                subject.fit(output)
                first_hash = subject.digest(output / 'toy.joblib')
                (output / 'freeze.json').unlink()  # Simulate interruption just before freeze writing.
                with patch.object(subject, 'fit_candidate', side_effect=AssertionError('Must skip completed fit')):
                    subject.fit(output)
                self.assertEqual(subject.digest(output / 'toy.joblib'), first_hash)
                subject.evaluate(output)
                result = json.loads((output / 'results.json').read_text())
                self.assertTrue(result['complete'])
                self.assertEqual(result['models']['toy']['evaluation']['rows'], 12)
                with self.assertRaises(ValueError):
                    subject.evaluate(output)


if __name__ == '__main__':
    unittest.main()
