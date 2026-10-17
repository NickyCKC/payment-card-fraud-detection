# SPDX-License-Identifier: GPL-3.0-only
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.compare_temporal_weighting import (COLUMNS, ROOT, evaluate_window,
    load_timeline, summarize, validate_windows, window_rows)


class TemporalWeightingTests(unittest.TestCase):
    def test_windows_reject_overlap_future_boundaries_and_delay_changes(self):
        config = json.loads((ROOT/'configs/temporal_weighting.json').read_text())
        protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
        validate_windows(config,protocol)
        for change in ['overlap','future','delay','fit_budget','duplicate']:
            bad = copy.deepcopy(config)
            if change=='overlap': bad['windows'][1]['fit_at'] = '2026-01-30'
            elif change=='future': bad['windows'][-1]['validation_end'] = '2026-02-23'
            elif change=='delay': bad['label_delay_days'] = 0
            elif change=='fit_budget': bad['fit_budget'] = 8
            else: bad['windows'][1]['name'] = bad['windows'][0]['name']
            with self.assertRaises(ValueError): validate_windows(bad,protocol)

    def fixture(self):
        times = pd.to_datetime(['2026-01-01','2026-01-02','2026-01-03',
                                '2026-01-03 00:00:01','2026-01-10','2026-01-11'],format='mixed')
        frame = pd.DataFrame({'TRANSACTION_ID':range(6),'TX_DATETIME':times,
            'LABEL_AVAILABLE_AT':times+pd.Timedelta(days=7),'TX_FRAUD':[0,1,1,0,0,1]})
        return frame,{'name':'example','fit_at':'2026-01-10','validation_end':'2026-01-12'}

    def test_fit_cutoff_includes_mature_boundary_excludes_pending_and_current(self):
        frame,window = self.fixture()
        train,val = window_rows(frame,window)
        self.assertEqual(train.TRANSACTION_ID.tolist(),[0,1,2])
        self.assertEqual(val.TRANSACTION_ID.tolist(),[4,5])
        # ID 3 is already observable, but its outcome arrives one second too late.
        self.assertNotIn(3,train.TRANSACTION_ID.tolist())
        self.assertLess(pd.to_datetime(train.TX_DATETIME).max(),pd.Timestamp(window['fit_at']))

    def test_model_pair_receives_identical_eligible_training_and_differs_only_in_weighting(self):
        frame,window = self.fixture()
        matrix = pd.DataFrame(np.arange(6*len(COLUMNS)).reshape(6,-1),columns=COLUMNS,
                              index=frame.TRANSACTION_ID)
        params = {'max_iter':100,'random_state':42,'class_weight':'balanced'}
        settings, fits = [],[]
        class FakeModel:
            def __init__(self,**kwargs): settings.append(kwargs)
            def fit(self,x,y): fits.append((x.copy(),y.copy())); return self
            def predict_proba(self,x): return np.column_stack([np.array([.8,.1]),np.array([.2,.9])])
        with patch('scripts.compare_temporal_weighting.HistGradientBoostingClassifier',FakeModel):
            result,predictions = evaluate_window(frame,matrix,window,params,[.01])
        np.testing.assert_array_equal(fits[0][0],matrix.iloc[[0,1,2]].to_numpy())
        np.testing.assert_array_equal(fits[0][1],[0,1,1])
        np.testing.assert_array_equal(fits[0][0],fits[1][0])
        np.testing.assert_array_equal(fits[0][1],fits[1][1])
        self.assertEqual({k:v for k,v in settings[0].items() if k!='class_weight'},
                         {k:v for k,v in settings[1].items() if k!='class_weight'})
        self.assertIsNone(settings[0]['class_weight'])
        self.assertEqual(settings[1]['class_weight'],'balanced')
        self.assertEqual(params['class_weight'],'balanced')
        self.assertEqual(predictions.TRANSACTION_ID.tolist(),[4,5])
        self.assertEqual(result['train']['rows'],3)

    def test_loader_rejects_timeline_extending_beyond_development(self):
        frame,_ = self.fixture()
        frame.loc[5,'TX_DATETIME'] = pd.Timestamp('2026-02-22')
        protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
        with patch('scripts.compare_temporal_weighting.read_development_data',return_value=(None,None,{})), \
             patch('scripts.compare_temporal_weighting.development_replay',return_value=frame):
            with self.assertRaisesRegex(ValueError,'development boundary'):
                load_timeline(ROOT/'unused',protocol)

    def test_summary_uses_confusion_totals_not_mean_precision(self):
        def result(tp,fp,fn,tn,ap):
            return {'average_precision':ap,'operating_points':[{'target_false_positive_rate':.01,
                'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn)}]}
        windows = [{'methods':{'unweighted':result(1,1,1,99,.4),'class_weight':result(2,1,0,99,.3)}},
                   {'methods':{'unweighted':result(8,1,0,99,.7),'class_weight':result(7,1,1,99,.8)}}]
        summary = summarize(windows,.01)
        self.assertEqual(summary['recall_wins'],{'unweighted':1,'class_weight':1,'tie':0})
        self.assertEqual(summary['average_precision_wins'],{'unweighted':1,'class_weight':1,'tie':0})
        self.assertAlmostEqual(summary['methods']['unweighted']['pooled_precision'],9/11)
        self.assertAlmostEqual(summary['methods']['unweighted']['pooled_recall'],.9)


if __name__ == '__main__':
    unittest.main()
