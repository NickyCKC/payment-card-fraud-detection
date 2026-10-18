"""Expanding-window boundaries, pooled metrics, and all-fits freeze checks."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from scripts import run_temporal_common_benchmark as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class TemporalCommonBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.config = {'base_config': 'configs/common_benchmark.json', 'fit_budget': 3, 'label_delay_days': 0,
            'primary_false_positive_target': 0.001, 'false_positive_targets': [0.001],
            'windows': [
                {'name': 'window_1', 'train_end': .3, 'validation_end': .4, 'evaluation_end': .6},
                {'name': 'window_2', 'train_end': .5, 'validation_end': .6, 'evaluation_end': .8},
                {'name': 'window_3', 'train_end': .7, 'validation_end': .8, 'evaluation_end': 1.0}]}
        self.settings = {'label_delay_days': 0, 'primary_false_positive_target': 0.001,
            'false_positive_targets': [0.001], 'smote': {},
            'candidates': [{'name': 'toy', 'kind': 'random_forest', 'smote': False,
                            'params': {'n_estimators': 2, 'random_state': 42}}]}

    def test_boundary_groups_and_unique_evaluation_rows(self):
        times = np.repeat(np.arange(50), 3)[::-1]
        windows = subject.window_indices(times, self.config['windows'])
        all_evaluation = []
        previous_train = set()
        for parts in windows.values():
            self.assertTrue(previous_train <= set(parts['train']))
            previous_train = set(parts['train'])
            self.assertLess(times[parts['train']].max(), times[parts['validation']].min())
            self.assertLess(times[parts['validation']].max(), times[parts['evaluation']].min())
            for a, b in [('train', 'validation'), ('validation', 'evaluation'), ('train', 'evaluation')]:
                self.assertFalse(set(parts[a]) & set(parts[b]))
            all_evaluation.extend(parts['evaluation'])
        self.assertEqual(len(all_evaluation), len(set(all_evaluation)))
        again = subject.window_indices(times, self.config['windows'])
        for name in windows:
            for part in windows[name]:
                np.testing.assert_array_equal(windows[name][part], again[name][part])

    def test_protocol_rejects_overlap_delay_and_budget_changes(self):
        subject.validate_protocol(self.config, self.settings)
        for mutation in ['overlap', 'delay', 'budget', 'duplicate']:
            config = copy.deepcopy(self.config)
            if mutation == 'overlap':
                config['windows'][1]['validation_end'] = .59
            elif mutation == 'delay':
                config['label_delay_days'] = 7
            elif mutation == 'budget':
                config['fit_budget'] = 4
            else:
                config['windows'][1]['name'] = 'window_1'
            with self.assertRaises(ValueError):
                subject.validate_protocol(config, self.settings)

    def test_reject_empty_timestamp_partitions(self):
        with self.assertRaises(ValueError):
            subject.window_indices(np.ones(100), self.config['windows'])

    def test_summary_pools_counts_and_does_not_average_precision(self):
        records = {}
        for i, (tp, fp, fn, tn) in enumerate([(1, 0, 9, 90), (9, 9, 1, 81), (2, 18, 8, 72)]):
            point = {'target_false_positive_rate': .001, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                     'recall': tp / (tp + fn), 'f1': 2 * tp / (2 * tp + fp + fn),
                     'false_positive_rate': fp / (fp + tn)}
            records[str(i)] = {'validation_recommendation': 'toy', 'models': {'toy': {
                'evaluation': {'average_precision': .5, 'operating_points': [point]}}}}
        result = subject.summarize(records, .001)['models']['toy']
        self.assertEqual(result['counts'], {'tp': 12, 'fp': 27, 'fn': 18, 'tn': 243})
        self.assertAlmostEqual(result['pooled_precision'], 12 / 39)
        self.assertAlmostEqual(result['pooled_recall'], .4)
        self.assertEqual(result['primary_fpr_breaches'], 2)
        self.assertEqual(result['validation_selections'], 3)

    def fixture(self):
        frame = pd.DataFrame(np.zeros((100, 31)), columns=[*subject.base.FEATURES, 'Class'])
        frame['Time'] = np.arange(100)
        frame['Class'] = np.arange(100) % 2
        matrix = subject.base.feature_matrix(frame)
        windows = subject.window_indices(frame['Time'].to_numpy(), self.config['windows'])
        return self.config, self.settings, frame, matrix, windows, {'toy_identity': 'fixed'}

    def test_all_fits_freeze_resume_and_evaluate_without_retuning(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(subject, 'load_inputs', return_value=self.fixture()):
            output = Path(directory)
            with patch.object(subject.base, 'fit_candidate', wraps=subject.base.fit_candidate) as fitter:
                subject.fit(output)
                self.assertEqual(fitter.call_count, 3)
            self.assertFalse(list(output.rglob('*-evaluation.npz')))
            freeze = json.loads((output / 'freeze.json').read_text())
            self.assertEqual(len(freeze['windows']), 3)
            (output / 'freeze.json').unlink()
            with patch.object(subject.base, 'fit_candidate', side_effect=AssertionError('Must skip finished fits')):
                subject.fit(output)
            with patch.object(subject.base, 'validation_points', side_effect=AssertionError('No retuning on evaluation')):
                subject.evaluate(output)
            result = json.loads((output / 'results.json').read_text())
            self.assertTrue(result['complete'])
            self.assertEqual(result['summary']['evaluation_windows'], 3)
            self.assertEqual(sum(w['models']['toy']['evaluation']['rows'] for w in result['windows'].values()), 60)
            with self.assertRaises(ValueError):
                subject.evaluate(output)

    def test_tampered_checkpoint_blocks_evaluation_before_start_marker(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(subject, 'load_inputs', return_value=self.fixture()):
            output = Path(directory)
            subject.fit(output)
            path = output / 'window_2/toy.json'
            saved = json.loads(path.read_text())
            saved['validation']['frauds'] += 1
            subject.base.write_json(path, saved)
            with self.assertRaises(ValueError):
                subject.evaluate(output)
            self.assertFalse((output / 'evaluation-started.json').exists())

    def test_checkpoint_identity_distinguishes_windows(self):
        current = {'data_sha256': 'toy'}
        with self.assertRaises(ValueError):
            subject.base.require_identity(subject.checkpoint_identity(current, 'window_1'),
                                          subject.checkpoint_identity(current, 'window_2'))


if __name__ == '__main__':
    unittest.main()
