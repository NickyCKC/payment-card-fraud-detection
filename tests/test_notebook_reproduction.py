# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.reproduce_kaggle_notebook import adapt_source, matched_controls, metrics


class NotebookReproductionTests(unittest.TestCase):
    def test_compatibility_changes_keep_original_evaluation_statements(self):
        source = """sm = SMOTE(ratio='minority', random_state=42)
Xsm_train, ysm_train = sm.fit_sample(original_Xtrain, original_ytrain)
undersample_precision.append(precision_score(original_ytrain[test], undersample_prediction))
undersample_fraud_predictions = undersample_model.predict_classes(original_Xtest, batch_size=200, verbose=0)
"""
        adapted,changes = adapt_source(source,Path('example.csv'))
        self.assertIn("SMOTE(sampling_strategy='minority', random_state=42)",adapted)
        self.assertIn('sm.fit_resample(original_Xtrain, original_ytrain)',adapted)
        self.assertIn('precision_score(original_ytrain[test], undersample_prediction)',adapted)
        self.assertIn('np.argmax(undersample_model.predict(',adapted)
        self.assertEqual(len(changes),3)
        self.assertNotIn('set_seed',adapted)

    def test_metrics_reconcile_counts_and_separate_score_auc_from_prediction_auc(self):
        result = metrics([0,0,1,1],[0,1,1,0],[.1,.8,.9,.7])
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['tn']),(1,1,1,1))
        self.assertEqual(result['accuracy'],.5)
        self.assertEqual(result['f1'],.5)
        self.assertEqual(result['roc_auc_hard_predictions'],.5)
        self.assertEqual(result['roc_auc_scores'],.75)
        with self.assertRaises(ValueError): metrics([0,1],[0,1],[float('nan'),1.])

    def test_controls_use_exact_provided_training_matrices_without_history_or_delays(self):
        seen = []
        class FakeBoosting:
            def __init__(self,**params): self.params = params
            def fit(self,x,y): seen.append((x.copy(),y.copy())); return self
            def predict_proba(self,x):
                return np.column_stack([1-x[:,0],x[:,0]])
            def predict(self,x): return (x[:,0]>=.5).astype(int)
        class FakeLogistic:
            def decision_function(self,x): return x[:,0]-.5
        x = np.zeros((4,30)); x[:,0] = [.1,.3,.7,.9]
        state = {'original_Xtrain':x,'original_ytrain':np.array([0,0,1,1]),
            'Xsm_train':np.concatenate([x,x]),'ysm_train':np.array([0,0,1,1]*2),
            'X_train':x[[0,2]],'y_train':np.array([0,1]),
            'X_test':x[[1,3]],'y_test':np.array([0,1]),
            'original_Xtest':x,'original_ytest':np.array([0,0,1,1]),
            'log_reg_sm':FakeLogistic(),'best_est':FakeLogistic(),
            'undersample_predictions':np.column_stack([1-x[:,0],x[:,0]]),
            'oversample_predictions':np.column_stack([1-x[:,0],x[:,0]])}
        report = {'evaluations':{}}
        with tempfile.TemporaryDirectory() as directory, \
             patch('sklearn.ensemble.HistGradientBoostingClassifier',FakeBoosting):
            matched_controls(state,report,Path(directory))
            self.assertTrue((Path(directory)/'matched_scores.npz').exists())
        for (actual_x,actual_y),key,ykey in zip(seen,
                ['original_Xtrain','Xsm_train','X_train'],['original_ytrain','ysm_train','y_train'],strict=True):
            np.testing.assert_array_equal(actual_x,state[key])
            np.testing.assert_array_equal(actual_y,state[ykey])
        self.assertEqual(report['matched_boosting_params']['max_iter'],100)


if __name__=='__main__': unittest.main()
