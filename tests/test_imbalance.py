# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.compare_imbalance import (COLUMNS, constraint_audit, load_development,
                                      operating_points, prepare_training)
from scripts.run_baselines import ROOT


def training_fixture():
    x = np.zeros((40,len(COLUMNS)))
    col = {name:i for i,name in enumerate(COLUMNS)}
    x[:,col['amount']] = np.arange(40)+1
    angle = np.arange(40)/10
    x[:,col['time_sin']], x[:,col['time_cos']] = np.sin(angle),np.cos(angle)
    x[:,col['customer_gap_hours']] = 168
    x[:,col['customer_no_history_7d']] = 1
    x[:,col['terminal_no_label_history_14d']] = 1
    return x, np.array([0]*32+[1]*8)


class ImbalanceTests(unittest.TestCase):
    config = {'sampling_strategy':1.0,'smote_k_neighbors':5}

    @unittest.skipUnless(importlib.util.find_spec('imblearn'), 'Install requirements-experiments.txt')
    def test_sampling_counts_preservation_and_repeatability(self):
        x,y = training_fixture()
        original = x.copy()
        with threadpool_limits(limits=1):
            for method in ['unweighted','class_weight','random_undersampling','smote']:
                a,b,meta = prepare_training(x,y,method,42,self.config)
                again,labels,_ = prepare_training(x,y,method,42,self.config)
                np.testing.assert_array_equal(a,again)
                np.testing.assert_array_equal(b,labels)
                np.testing.assert_array_equal(x,original)
                if method in ['unweighted','class_weight']:
                    np.testing.assert_array_equal(a,x)
                    np.testing.assert_array_equal(b,y)
                elif method=='random_undersampling':
                    self.assertEqual(meta['training_counts'],{'0':8,'1':8})
                    self.assertEqual(set(map(tuple,a[b==1])),set(map(tuple,x[y==1])))
                    self.assertTrue(set(map(tuple,a)).issubset(set(map(tuple,x))))
                else:
                    self.assertEqual(meta['training_counts'],{'0':32,'1':32})
                    self.assertEqual(meta['synthetic_rows'],24)
                    np.testing.assert_array_equal(a[:len(x)],x)
                    np.testing.assert_array_equal(b[:len(y)],y)
                    self.assertTrue((b[len(y):]==1).all())

    @unittest.skipUnless(importlib.util.find_spec('imblearn'), 'Install requirements-experiments.txt')
    def test_smote_scaler_uses_original_training_and_audits_generated_points(self):
        x,y = training_fixture()
        with threadpool_limits(limits=1):
            resampled,_,meta = prepare_training(x,y,'smote',42,self.config)
        np.testing.assert_allclose(meta['scaler']['mean'],x.mean(axis=0))
        self.assertEqual(meta['scaler']['rows_fitted'],40)
        self.assertEqual(meta['synthetic_constraints']['rows'],24)
        self.assertGreater(meta['synthetic_constraints']['violations']['time_not_on_unit_circle'],0)
        # A separate extreme evaluation array cannot enter the sampler's training-only API.
        evaluation = np.full((2,len(COLUMNS)),1e9)
        before = evaluation.copy()
        constraint_audit(resampled)
        np.testing.assert_array_equal(evaluation,before)

    def test_constraint_audit_detects_fractional_and_inconsistent_histories(self):
        x,_ = training_fixture()
        self.assertEqual(constraint_audit(x)['rows_with_any_violation'],0)
        x[0,COLUMNS.index('customer_count_1d')] = .5
        x[0,COLUMNS.index('customer_no_history_7d')] = .3
        x[1,COLUMNS.index('terminal_known_count_14d')] = 2
        x[1,COLUMNS.index('terminal_known_fraud_rate_14d')] = .3
        audit = constraint_audit(x)
        self.assertEqual(audit['rows_with_any_violation'],2)
        for field in ['fractional_counts','nonbinary_flags','customer_count_order',
                      'terminal_absence_mismatch','fractional_known_fraud_count']:
            self.assertEqual(audit['violations'][field],1)
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            constraint_audit(x)

    def test_development_loader_works_without_final_or_wait_partitions(self):
        protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {'protocol':protocol,'dataset_sha256':protocol['dataset_sha256'],'partitions':{}}
            for offset,(name,day) in enumerate([('train','2026-01-02'),
                    ('pending_before_fit','2026-01-27'),('validation','2026-02-02')]):
                frame = pd.DataFrame({'TRANSACTION_ID':[offset*2,offset*2+1],
                    'TX_DATETIME':[day+' 01:00:00',day+' 02:00:00'],
                    'TX_AMOUNT':[1.,2.],'TX_FRAUD':[0,1],'CUSTOMER_ID':[1,1],'TERMINAL_ID':[2,2]})
                frame['LABEL_AVAILABLE_AT'] = pd.to_datetime(frame.TX_DATETIME)+pd.Timedelta(days=7)
                path = root/f'{name}.csv'
                frame.to_csv(path,index=False)
                manifest['partitions'][name] = {'rows':2,'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            (root/'manifest.json').write_text(json.dumps(manifest))
            opened = []
            read_csv = pd.read_csv
            def recording_read(path,*args,**kwargs):
                opened.append(Path(path).name)
                return read_csv(path,*args,**kwargs)
            with patch('pandas.read_csv',side_effect=recording_read):
                train,val,matrix,_,got_protocol = load_development(root)
            self.assertEqual(set(opened),{'train.csv','pending_before_fit.csv','validation.csv'})
            self.assertEqual(got_protocol['label_delay_days'],7)
            self.assertEqual((len(train),len(val),len(matrix)),(2,2,6))
            self.assertEqual(list(matrix),COLUMNS)
            with (root/'validation.csv').open('a') as file:
                file.write('\n')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                load_development(root)

    def test_operating_points_report_fraud_f1_and_respect_budget(self):
        point = operating_points([0,0,0,1,1],[.1,.2,.8,.9,.3],[1/3])[0]
        self.assertEqual((point['tp'],point['fp'],point['fn']),(2,1,0))
        self.assertEqual(point['f1'],.8)
        self.assertLessEqual(point['false_positive_rate'],1/3)
        point = operating_points([0,1],[.5,.5],[.01])[0]
        self.assertEqual(point['f1'],0)
        self.assertIsNone(point['precision'])


if __name__ == '__main__':
    unittest.main()
