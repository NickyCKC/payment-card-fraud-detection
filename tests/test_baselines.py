# SPDX-License-Identifier: GPL-3.0-only
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_baselines import (features, fit_logistic, measurements,
                                   select_threshold, read_development_data)


class BaselineTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({'TX_DATETIME':['2026-01-01T00:00:00', '2026-01-01T06:00:00',
                                          '2026-01-01T12:00:00', '2026-01-01T18:00:00'],
                             'TX_AMOUNT':[1., 2., 10., 20.], 'TX_FRAUD':[0,0,1,1]})

    def test_features_ignore_labels_scenarios_and_ids(self):
        frame = self.sample()
        expected = features(frame)
        frame['TX_FRAUD'] = 1-frame['TX_FRAUD']
        for col in ['CUSTOMER_ID','TERMINAL_ID','TRANSACTION_ID','TX_FRAUD_SCENARIO','LABEL_AVAILABLE_AT']:
            frame[col] = 'unusable'
        pd.testing.assert_frame_equal(features(frame), expected)

    def test_time_encoding_wraps_around_midnight(self):
        frame = pd.DataFrame({'TX_DATETIME':['2026-01-01T23:59:59','2026-01-02T00:00:01'],
                              'TX_AMOUNT':[1.,1.]})
        self.assertLess(np.linalg.norm(features(frame).iloc[0]-features(frame).iloc[1]), .001)

    def test_invalid_feature_inputs_rejected(self):
        for bad in [-1., np.inf, np.nan]:
            frame = self.sample()
            frame.loc[0,'TX_AMOUNT'] = bad
            with self.assertRaises(ValueError): features(frame)

    def test_training_only_scaler_and_prediction_does_not_refit(self):
        train = self.sample()
        model = fit_logistic(train, {'C':1., 'class_weight':'balanced', 'solver':'lbfgs', 'max_iter':1000})
        np.testing.assert_allclose(model[0].mean_, features(train).mean().to_numpy(), atol=1e-14)
        before = model[0].mean_.copy()
        validation = train.copy()
        validation['TX_AMOUNT'] += 1000000
        model.decision_function(features(validation))
        np.testing.assert_array_equal(model[0].mean_, before)

    def test_confusion_counts_and_rates(self):
        row = measurements([0,0,0,1,1], [.1,.2,.8,.9,.3], .5)
        self.assertEqual((row['tp'],row['fp'],row['fn'],row['tn']), (1,1,1,2))
        self.assertEqual(row['recall'], .5)
        self.assertEqual(row['precision'], .5)
        self.assertAlmostEqual(row['false_positive_rate'], 1/3)

    def test_no_flags_has_undefined_precision(self):
        row = measurements([0,1], [1.,2.], None)
        self.assertEqual(row['flagged'], 0)
        self.assertIsNone(row['precision'])
        self.assertIsNone(row['precision_wilson95'])

    def test_threshold_matches_brute_force_and_never_breaks_ties(self):
        y = np.array([0,1,0,1,0,1])
        scores = np.array([.2,.9,.8,.8,.1,.4])
        for target in [0., 1/3, 2/3, 1.]:
            result = select_threshold(y, scores, target)
            options = [measurements(y,scores,t) for t in [None] + sorted(set(scores), reverse=True)]
            valid = [r for r in options if r['false_positive_rate'] <= target]
            best = min(valid, key=lambda r:(-r['recall'],r['fp'], -(np.inf if r['threshold'] is None else r['threshold'])))
            self.assertEqual(result['threshold'], best['threshold'])
            self.assertLessEqual(result['false_positive_rate'],target)

    def test_all_equal_scores_choose_no_alerts_under_budget(self):
        row = select_threshold([0,1], [1.,1.], .01)
        self.assertIsNone(row['threshold'])
        self.assertEqual(row['recall'], 0.)

    def test_invalid_metrics_rejected(self):
        for y,s in [([0,0],[1.,2.]), ([0,1],[1.,np.nan]), ([0,2],[1.,2.]), ([0,1],[1.])]:
            with self.assertRaises(ValueError): select_threshold(y,s,.01)

    def test_loader_requires_only_train_and_validation_and_checks_hashes(self):
        # There is deliberately no test.csv in this temporary directory.
        protocol = {'start':'2026-01-01','fit_at':'2026-01-31','validation_end':'2026-02-15',
                    'test_start':'2026-02-22','label_delay_days':7, 'dataset_sha256':'example'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {'protocol':protocol,'dataset_sha256':'example','partitions':{}}
            for name,day in [('train','2026-01-01'),('validation','2026-02-01')]:
                frame = pd.DataFrame({'TRANSACTION_ID':[0,1] if name=='train' else [2,3],
                                      'TX_DATETIME':[day,day], 'TX_AMOUNT':[1.,2.], 'TX_FRAUD':[0,1],
                                      'LABEL_AVAILABLE_AT':[str(pd.Timestamp(day)+pd.Timedelta(days=7))]*2})
                path = root/f'{name}.csv'
                frame.to_csv(path,index=False)
                manifest['partitions'][name] = {'rows':2,'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            (root/'manifest.json').write_text(json.dumps(manifest))
            train, validation, _ = read_development_data(root,protocol)
            self.assertEqual(len(train), 2)
            self.assertEqual(len(validation), 2)
            with (root/'train.csv').open('a') as output: output.write('\n')
            with self.assertRaises(ValueError): read_development_data(root,protocol)

            # Even a rehashed file must obey the label-availability rule.
            damaged = pd.read_csv(root/'train.csv')
            damaged['LABEL_AVAILABLE_AT'] = '2026-02-01'
            damaged.to_csv(root/'train.csv', index=False)
            manifest['partitions']['train']['csv_sha256'] = hashlib.sha256((root/'train.csv').read_bytes()).hexdigest()
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): read_development_data(root,protocol)


if __name__ == '__main__':
    unittest.main()
