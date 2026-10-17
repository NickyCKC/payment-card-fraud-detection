# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.replicate_kaggle_survey import (ROOT,adapt,checked_source,install_split_recorder,
                                           preda_constants,sha_bytes)
from scripts.report_kaggle_survey import validate_saved_evaluation
from scripts.reproduce_kaggle_notebook import metrics


class KaggleSurveyTests(unittest.TestCase):
    def test_pinned_source_rejects_changed_code_version_or_wrong_dataset(self):
        text = json.dumps({'cells':[]})
        entry = {'source_sha256':sha_bytes(text.encode()),'version':2}
        payload = {'blob':{'source':text},'metadata':{'currentVersionNumber':2,
                   'datasetDataSources':['mlg-ulb/creditcardfraud']}}
        self.assertEqual(checked_source(payload,entry),{'cells':[]})
        for bad in [dict(entry,version=3),dict(entry,source_sha256='changed')]:
            with self.assertRaises(ValueError): checked_source(payload,bad)
        payload['metadata']['datasetDataSources'] = ['other/dataset']
        with self.assertRaises(ValueError): checked_source(payload,entry)

    def test_scope_explicitly_selects_modeling_and_excludes_unrelated_titanic(self):
        config = json.loads((ROOT/'configs/kaggle_survey.json').read_text())
        self.assertEqual(config['label_delay_days'],0)
        self.assertEqual(max(config['notebooks']['bansal']['cells']),25)
        self.assertNotIn(23,config['notebooks']['bansal']['cells'])
        self.assertNotIn(82,config['notebooks']['preda']['cells'])  # CatBoost excluded.
        self.assertEqual(config['notebooks']['dobal']['cells'],'all_code')

    def test_split_instrumentation_preserves_arrays_indices_and_rng_state(self):
        self.addCleanup(np.random.set_state,np.random.get_state())
        x = np.arange(80).reshape(20,4)
        y = np.arange(20)%2
        np.random.seed(203)
        expected = train_test_split(x,y,test_size=.25)
        expected_rng = np.random.get_state()
        np.random.seed(203)
        state = {'train_test_split':train_test_split}
        install_split_recorder(state)
        actual = state['train_test_split'](x,y,test_size=.25)
        actual_rng = np.random.get_state()
        for a,b in zip(actual,expected,strict=True): np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(x[state['_representation_validation_indices']],actual[1])
        np.testing.assert_array_equal(actual_rng[1],expected_rng[1])
        self.assertEqual(actual_rng[2:],expected_rng[2:])

    def test_adaptations_only_replace_io_install_and_resource_settings(self):
        source = 'rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)'
        got,changes = adapt('dobal',31,source,Path('data.csv'),4)
        self.assertEqual(got,source.replace('n_jobs=-1','n_jobs=4'))
        self.assertEqual(len(changes),1)
        got,_ = adapt('dobal',28,'!pip install imbalanced-learn',Path('data.csv'),4)
        self.assertNotIn('!pip',got)
        source = "clf = LogisticRegression(solver='lbfgs').fit(train_x,train_y)"
        self.assertEqual(adapt('bansal',25,source,Path('data.csv'),4),(source,[]))

    def test_constant_extraction_never_executes_imports_calls_or_extra_assignments(self):
        names = ['RFC_METRIC','NUM_ESTIMATORS','NO_JOBS','VALID_SIZE','TEST_SIZE','NUMBER_KFOLDS',
                 'RANDOM_STATE','MAX_ROUNDS','EARLY_STOP','OPT_ROUNDS','VERBOSE_EVAL','IS_LOCAL']
        text = '\n'.join(f'{name} = 1' for name in names)+'\n%matplotlib inline\nraise RuntimeError()\nUNRELATED = 999'
        extracted = preda_constants(text)
        namespace = {}
        exec(extracted,namespace)
        self.assertTrue(all(namespace[name]==1 for name in names))
        self.assertNotIn('UNRELATED',namespace)
        with self.assertRaises(ValueError): preda_constants('NUM_ESTIMATORS=100')

    def test_saved_score_check_handles_anomaly_direction_and_probability_thresholds(self):
        y = np.array([0,0,1,1])
        for name,scores,threshold in [('isolation_forest',np.array([-.2,0,.3,.5]),0),
                                      ('our_boosting_validation',np.array([-.2,-.1,.2,.9]),0),
                                      ('weighted_random_forest',np.array([.2,.5,.6,.9]),.5)]:
            result = metrics(y,(scores>threshold).astype(int),scores)
            validate_saved_evaluation(name,result,scores,y)
            bad = dict(result,tp=0)
            with self.assertRaisesRegex(ValueError,'saved counts differ'):
                validate_saved_evaluation(name,bad,scores,y)


if __name__=='__main__': unittest.main()
