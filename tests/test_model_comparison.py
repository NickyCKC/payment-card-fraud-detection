# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.compare_models import (benchmark, build_model, error_summary,
                                    score_model, select_candidate)

ROOT = Path(__file__).resolve().parents[1]


class ModelComparisonTests(unittest.TestCase):
    def test_models_score_positive_class_and_respect_fixed_training(self):
        config = json.loads((ROOT/'configs/model_comparison.json').read_text())
        logistic = json.loads((ROOT/'configs/baselines.json').read_text())['logistic_regression']
        x = np.column_stack([np.repeat([0.,100.],100),np.zeros(200)])
        y = np.repeat([0,1],100)
        with threadpool_limits(limits=1):
            for candidate in config['candidates']:
                model = build_model(candidate,logistic)
                if model is not None:
                    model.fit(x,y)
                score = score_model(model,candidate['kind'],x)
                self.assertTrue(np.isfinite(score).all())
                self.assertGreater(score[y==1].mean(),score[y==0].mean())
                self.assertEqual(score.shape,(200,))

    def test_selection_uses_primary_recall_then_false_positives_then_order(self):
        def outcome(recall,fp,ap):
            return {'average_precision':ap,'operating_points':[{
                'target_false_positive_rate':.01,'recall':recall,'fp':fp}]}
        outcomes = {'simple':outcome(.5,20,.9),'complex':outcome(.6,21,.5)}
        self.assertEqual(select_candidate(outcomes,.01),'complex')
        outcomes['simple'] = outcome(.6,20,.9)
        self.assertEqual(select_candidate(outcomes,.01),'simple')
        outcomes['complex'] = outcome(.6,20,.99)
        self.assertEqual(select_candidate(outcomes,.01),'simple')

    def test_error_groups_reconcile_to_total_and_keep_zero_denominators(self):
        validation = pd.DataFrame({'TRANSACTION_ID':[10,11,12,13],
            'TX_DATETIME':['2026-02-01','2026-02-01','2026-02-02','2026-02-02'],
            'TX_AMOUNT':[10.,60.,160.,20.],'TX_FRAUD':[0,1,0,1]})
        matrix = pd.DataFrame({'terminal_known_count_14d':[0,1,5,6],
            'terminal_known_fraud_rate_14d':[0.,0.,.2,.3],
            'customer_no_history_7d':[1,0,0,0],'customer_amount_ratio_7d':[0.,1.,2.,1.]},
            index=pd.Index([10,11,12,13],name='TRANSACTION_ID'))
        summary,examples = error_summary(validation,matrix,np.array([.1,.8,.9,.2]),.5)
        for groups in summary.values():
            self.assertEqual(sum(g['rows'] for g in groups),4)
            for field,total in [('tp',1),('fp',1),('fn',1),('tn',1)]:
                self.assertEqual(sum(g[field] for g in groups),total)
        self.assertEqual(set(examples['TRANSACTION_ID']),{12,13})
        no_history = next(g for g in summary['terminal_history'] if g['group']=='none')
        self.assertIsNone(no_history['recall'])
        with self.assertRaises(ValueError):
            error_summary(validation,matrix.iloc[::-1],np.ones(4),.5)

    def test_benchmark_call_counts_and_shared_row_sampling(self):
        config = {'batch_sizes':[1,4],'rounds':2,'warmup_calls':1,
                  'single_calls_per_round':3,'batch_calls_per_round':2}
        calls = {'a':[],'b':[]}
        def fake_score(model,kind,matrix):
            calls[kind].append(matrix.copy())
            return matrix[:,0]
        x = np.arange(40,dtype=float).reshape(20,2)
        with patch('scripts.compare_models.score_model',side_effect=fake_score):
            result = benchmark({'a':None,'b':None},{'a':'a','b':'b'},{'a':x,'b':x},config,42)
        self.assertEqual(result['a']['1']['calls'],6)
        self.assertEqual(result['a']['4']['calls'],4)
        self.assertEqual(len(calls['a']),14)  # Timed calls plus per-round/batch warmups.
        for a,b in zip(calls['a'],calls['b']):
            np.testing.assert_array_equal(a,b)


if __name__ == '__main__':
    unittest.main()
