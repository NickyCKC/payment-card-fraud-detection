"""Recall targets, isolated leaf intervention, checkpoint resumption, and frozen scoring."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

try:
    from scripts import development_experiment as engine
    from scripts import run_forest_leaf_experiment as leaf
except ModuleNotFoundError:
    engine = leaf = None


@unittest.skipIf(engine is None, 'Optional experiment dependencies not installed')
class DevelopmentExperimentTests(unittest.TestCase):
    def test_highest_threshold_meeting_recall_includes_ties(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        scores = np.array([.9, .8, .8, .2, .8, .6, .1, 0])
        point = engine.recall_point(y, scores, .5)
        self.assertEqual(point['threshold'], .8)
        self.assertEqual((point['tp'], point['fp']), (3, 1))
        higher = engine.base.measurements(y, scores, np.nextafter(.8, np.inf))
        self.assertLess(higher['recall'], .5)

    def test_full_recall_can_require_flagging_every_genuine_payment(self):
        point = engine.recall_point(np.array([1, 1, 0, 0]), np.array([.9, 0, .5, 0]), 1)
        self.assertEqual(point['threshold'], 0)
        self.assertEqual(point['recall'], 1)
        self.assertEqual(point['false_positive_rate'], 1)

    def test_validation_recall_target_is_not_reselected_on_evaluation(self):
        y = np.array([0, 0, 1, 1])
        points = [engine.recall_point(y, np.array([.1, .2, .8, .9]), 1)]
        with patch.object(engine, 'recall_point', side_effect=AssertionError('No retuning')):
            result = engine.apply_recall_points(y, np.array([.85, .1, .3, .9]), points)
        self.assertEqual(result[0]['threshold'], .8)
        self.assertEqual(result[0]['recall'], .5)
        self.assertEqual(result[0]['fp'], 1)

    def test_leaf_intervention_changes_only_leaf_size_and_name(self):
        protocol = {'reference_model': 'reference', 'minimum_leaf_sizes': [5, 20], 'label_delay_days': 0}
        settings = {'candidates': [{'name': 'reference', 'kind': 'random_forest', 'smote': False,
            'params': {'n_estimators': 300, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 4}}]}
        original = copy.deepcopy(settings)
        result = leaf.candidates(protocol, settings)
        self.assertEqual(settings, original)
        for candidate, expected in zip(result, [5, 20]):
            params = dict(candidate['params'])
            self.assertEqual(params.pop('min_samples_leaf'), expected)
            self.assertEqual(params, original['candidates'][0]['params'])

    def test_recall_target_rejects_invalid_input(self):
        for target in [0, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                engine.recall_point(np.array([0, 1]), np.array([.1, .9]), target)
        with self.assertRaises(ValueError):
            engine.recall_point(np.array([1, 1]), np.array([.1, .9]), 1)

    def test_fit_resume_and_one_evaluation_on_toy_windows(self):
        frame = pd.DataFrame(np.zeros((100, 31)), columns=[*engine.base.FEATURES, 'Class'])
        frame['Time'] = np.arange(100)
        frame['Class'] = np.arange(100) % 2
        matrix = engine.base.feature_matrix(frame)
        windows = engine.temporal.window_indices(frame['Time'].to_numpy(), [
            {'name': 'window_1', 'train_end': .3, 'validation_end': .4, 'evaluation_end': .6},
            {'name': 'window_2', 'train_end': .5, 'validation_end': .6, 'evaluation_end': .8},
            {'name': 'window_3', 'train_end': .7, 'validation_end': .8, 'evaluation_end': 1.0}])
        protocol = {'fit_budget': 3, 'primary_false_positive_target': .001,
                    'false_positive_targets': [.001], 'recall_targets': [.9, 1.]}
        settings = {'candidates': [{'name': 'toy', 'kind': 'random_forest', 'smote': False,
                     'params': {'n_estimators': 2, 'min_samples_leaf': 5, 'random_state': 42}}]}
        load = lambda: (protocol, settings, frame, matrix, windows, {'source': 'fixed toy'})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            fitter = Mock(wraps=engine.base.fit_candidate)
            engine.fit(load, output, fit_candidate=fitter)
            self.assertEqual(fitter.call_count, 3)
            self.assertFalse(list(output.rglob('*-evaluation.npz')))
            (output / 'freeze.json').unlink()
            engine.fit(load, output, fit_candidate=Mock(side_effect=AssertionError('Must skip completed fit')))
            engine.evaluate(load, output)
            report = json.loads((output / 'results.json').read_text())
            self.assertTrue(report['complete'])
            self.assertEqual(len(report['windows']), 3)
            for record in report['windows'].values():
                self.assertEqual(len(record['models']['toy']['evaluation']['recall_operating_points']), 2)
                self.assertEqual(record['models']['toy']['evaluation']['hindsight_full_recall_diagnostic']['recall'], 1)
            with self.assertRaises(ValueError):
                engine.evaluate(load, output)


if __name__ == '__main__':
    unittest.main()
