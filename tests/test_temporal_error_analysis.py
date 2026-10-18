"""Diagnostic boundary semantics, cohort accounting, and no-refitting integration."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from scripts import analyze_temporal_errors as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class TemporalErrorAnalysisTests(unittest.TestCase):
    def test_frozen_threshold_is_inclusive_and_no_alert_is_supported(self):
        scores = np.array([0.0, np.nextafter(.5, 0), .5, .75])
        np.testing.assert_array_equal(subject.checked_flags(scores, .5), [False, False, True, True])
        np.testing.assert_array_equal(subject.checked_flags(scores, None), np.zeros(4, dtype=bool))
        labels = np.array([0, 1, 0, 0])
        report = subject.boundary_diagnostics(labels, scores, .5, np.ones(4))
        self.assertEqual(report['equal_threshold_genuine'], 1)
        self.assertEqual(report['genuine_above_threshold'], 1)
        self.assertEqual(report['fp'], 2)

    def test_amount_boundaries_are_exhaustive_and_left_inclusive(self):
        amounts = np.array([0, .99, 1, 9.99, 10, 99.99, 100, 999.99, 1000])
        np.testing.assert_array_equal(subject.amount_bands(amounts, [1, 10, 100, 1000]), [0, 0, 1, 1, 2, 2, 3, 3, 4])
        for invalid in [np.array([-1]), np.array([np.nan])]:
            with self.assertRaises(ValueError):
                subject.amount_bands(invalid, [1, 10])

    def test_time_segments_use_equal_clock_duration(self):
        groups, edges = subject.time_segments(np.arange(8), 4)
        np.testing.assert_array_equal(groups, [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(edges, [0., 2., 4., 6., 8.])
        groups, _ = subject.time_segments(np.array([0, 0, 0, 7]), 4)
        np.testing.assert_array_equal(groups, [0, 0, 0, 3])

    def test_group_counts_reconcile_and_empty_groups_are_defined(self):
        y = np.array([1, 1, 0, 0])
        flagged = np.array([True, False, True, False])
        amount = np.array([10., 30., 5., 8.])
        groups = np.array([0, 1, 0, 1])
        report = subject.grouped(y, flagged, amount, groups, ['first', 'second', 'empty'])
        total = subject.describe(y, flagged, amount)
        for key in ['rows', 'tp', 'fp', 'fn', 'tn', 'frauds', 'genuine', 'fraud_amount', 'missed_fraud_amount']:
            self.assertEqual(sum(row[key] for row in report), total[key])
        subject.verify_groups(total, report)
        corrupted = [dict(row) for row in report]
        corrupted[0]['fp'] += 1
        with self.assertRaises(ValueError):
            subject.verify_groups(total, corrupted)
        self.assertIsNone(report[2]['recall'])
        self.assertIsNone(report[2]['false_positive_rate'])
        self.assertAlmostEqual(total['fraud_amount_coverage'], .25)

    def test_paired_overlap_and_detection_patterns_count_each_row_once(self):
        y = np.array([1, 1, 1, 1, 0, 0])
        focus = np.array([True, True, False, False, True, False])
        other = np.array([True, False, True, False, False, True])
        self.assertEqual(subject.paired_fraud(y, focus, other),
                         {'both_catch': 1, 'focus_only': 1, 'other_only': 1, 'neither_catches': 1})
        patterns = subject.detection_patterns(y, {'focus': focus, 'other': other})
        self.assertEqual(sum(p['fraud'] for p in patterns), 4)
        self.assertEqual(sum(p['genuine'] for p in patterns), 2)

    def test_score_bands_respect_zero_half_and_exact_threshold(self):
        scores = np.array([0, .01, np.nextafter(.2, 0), .2, .39, .4, 1])
        np.testing.assert_array_equal(subject.score_bands(scores, .4), [0, 1, 1, 2, 2, 3, 3])
        with self.assertRaises(ValueError):
            subject.score_bands(scores, 0)

    def test_analysis_reads_saved_scores_without_fitting_or_predicting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'benchmark', root / 'diagnostic'
            source.mkdir()
            (root / 'docs').mkdir()
            (root / 'configs').mkdir()
            (root / 'scripts').mkdir()
            config = json.loads(subject.CONFIG.read_text())
            config_path = root / 'configs/temporal_error_analysis.json'
            subject.base.write_json(config_path, config)
            for name in ['analyze_temporal_errors.py', 'report_temporal_common_benchmark.py']:
                (root / 'scripts' / name).write_text('# toy source\n')
            subject.base.write_json(source / 'results.json', {'original': True})
            subject.base.write_json(source / 'freeze.json', {'original_freeze': True})
            original_hash = subject.base.digest(source / 'results.json')
            frame = pd.DataFrame({'Time': np.arange(100), 'Amount': np.arange(100, dtype=float), 'Class': np.arange(100) % 2})
            windows = subject.runner.window_indices(frame['Time'].to_numpy(), [
                {'name': 'window_1', 'train_end': .3, 'validation_end': .4, 'evaluation_end': .6},
                {'name': 'window_2', 'train_end': .5, 'validation_end': .6, 'evaluation_end': .8},
                {'name': 'window_3', 'train_end': .7, 'validation_end': .8, 'evaluation_end': 1.0}])
            names = [config['focus_model'], *config['comparison_models']]
            current = {'window_protocol': {'primary_false_positive_target': .001}}
            reviewed = {'identity': current, 'freeze_sha256': subject.base.digest(source / 'freeze.json'),
                        'verification': {'score_vectors_reconciled': 18}, 'summary': {'models': dict.fromkeys(names)}, 'windows': {}}
            for window, parts in windows.items():
                (source / window).mkdir()
                reviewed['windows'][window] = {'models': {}}
                for name in names:
                    model = {}
                    for part, suffix in [('validation', '.npz'), ('evaluation', '-evaluation.npz')]:
                        indices = parts[part]
                        y = frame['Class'].to_numpy()[indices]
                        scores = (indices % 7) / 10
                        np.savez_compressed(source / window / f'{name}{suffix}', indices=indices, labels=y, scores=scores)
                        points = subject.base.apply_frozen_points(y, scores, [
                            {'threshold': .5, 'target_false_positive_rate': target} for target in [.001, .01]])
                        model[part] = {**subject.base.quality(y, scores), 'operating_points': points}
                    reviewed['windows'][window]['models'][name] = model
            with patch.object(subject, 'ROOT', root), patch.object(subject, 'CONFIG', config_path), \
                    patch.object(subject.audit, 'reconcile', return_value=reviewed), \
                    patch.object(subject.runner, 'load_inputs', return_value=(None, None, frame, None, windows, current)), \
                    patch.object(subject.base, 'fit_candidate', side_effect=AssertionError('Must not fit')), \
                    patch.object(subject.base.RandomForestClassifier, 'predict_proba', side_effect=AssertionError('Must not predict')), \
                    patch.object(subject, 'plot'):
                subject.analyze(source, output)
            result = json.loads((output / 'results.json').read_text())
            self.assertEqual(subject.base.digest(source / 'results.json'), original_hash)
            self.assertEqual(result['pooled']['summary']['rows'], 60)
            cases = pd.read_csv(output / 'error_cases.csv')
            self.assertEqual(len(cases), result['pooled']['summary']['fp'] + result['pooled']['summary']['fn'])
            self.assertTrue((root / 'docs/temporal-error-analysis-results.json').exists())

    def test_output_cannot_overwrite_source_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                subject.analyze(Path(directory), Path(directory))


if __name__ == '__main__':
    unittest.main()
