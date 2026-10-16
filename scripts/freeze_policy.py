"""Freeze the selected existing model and validation threshold; no test access."""
# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

try:
    from scripts.decision_policy import ROOT, digest, versions, verify_policy
    from scripts.run_baselines import measurements
except ModuleNotFoundError:
    from decision_policy import ROOT, digest, versions, verify_policy
    from run_baselines import measurements


def main():
    target = ROOT/'configs/policy_v1.json'
    if target.exists():
        raise FileExistsError('Policy v1 already exists; it will not be overwritten')
    source = ROOT/'reports/model-comparison/results.json'
    if json.loads(source.read_text()) != json.loads((ROOT/'docs/model-comparison-results.json').read_text()):
        raise ValueError('Local comparison differs from reviewed results')
    report = json.loads(source.read_text())
    if report['versions'] != versions():
        raise ValueError('Comparison environment changed')
    for relative,key in [('configs/evaluation.json','protocol'),('configs/baselines.json','baseline_config'),
                         ('configs/history_features.json','history_config'),('configs/model_comparison.json','comparison_config')]:
        if json.loads((ROOT/relative).read_text()) != report[key]:
            raise ValueError('Comparison configuration changed')
    selected = report['validation_recommendation']
    if selected != 'gradient_boosting':
        raise ValueError('Policy v1 expects the reviewed gradient-boosting selection')
    outcome = report['models'][selected]
    point = next(p for p in outcome['operating_points'] if p['target_false_positive_rate']==report['baseline_config']['primary_false_positive_target'])
    # Verify that the saved model generates the recorded validation scores.
    scores_path = ROOT/'reports/model-comparison/validation_scores.csv'
    if digest(scores_path) != report['validation_scores_sha256']:
        raise ValueError('Recorded validation predictions changed')
    history = json.loads((ROOT/'reports/history/results.json').read_text())
    matrix_path = ROOT/'reports/history/development_features.csv'
    if digest(matrix_path) != history['feature_matrix_sha256']:
        raise ValueError('Development features changed')
    matrix = pd.read_csv(matrix_path,index_col='TRANSACTION_ID',float_precision='round_trip')
    predictions = pd.read_csv(scores_path,float_precision='round_trip')
    model_path = ROOT/f'reports/model-comparison/{selected}.joblib'
    model = joblib.load(model_path)
    with threadpool_limits(limits=1):
        actual = model.predict_proba(matrix.loc[predictions['TRANSACTION_ID'],outcome['features']].to_numpy())[:,1]
    np.testing.assert_array_equal(actual,predictions[selected].to_numpy())
    reference = measurements(predictions['TX_FRAUD'],actual,point['threshold'])
    for key in reference:
        if reference[key] != point[key]:
            raise ValueError('Model and reviewed validation operating point differ')
    model_target = ROOT/'models/policy_v1/model.joblib'
    model_target.parent.mkdir(parents=True,exist_ok=True)
    if model_target.exists():
        if digest(model_target) != digest(model_path):
            raise ValueError('Existing policy model differs')
    else:
        with model_target.open('xb') as output:
            output.write(model_path.read_bytes())
    files = ['models/policy_v1/model.joblib','data/splits/manifest.json','requirements.txt',
             'configs/evaluation.json','configs/baselines.json','configs/history_features.json',
             'configs/model_comparison.json','docs/model-comparison-results.json',
             'scripts/history_features.py','scripts/run_baselines.py','scripts/decision_policy.py',
             'scripts/evaluate_final.py']
    policy = {'policy_version':1,'model':'gradient_boosting','model_kind':'HistGradientBoostingClassifier',
              'model_path':'models/policy_v1/model.joblib','model_params':outcome['candidate']['params'],
              'features':outcome['features'],'threshold':point['threshold'],'comparison':'>=',
              'at_or_above_threshold':'review','below_threshold':'approve',
              'score_semantics':'uncalibrated classifier ranking score; not a fraud probability claim',
              'protocol':report['protocol'],'versions':versions(),'validation_reference':point,
              'calibration':'not applied; scores are not presented as probabilities',
              'cost_model':'none; no monetary savings claims',
              'hash_semantics':'CSV and binary bytewise; .py/.json/.txt normalize CRLF to LF',
              'files_sha256':{relative:digest(ROOT/relative) for relative in files}}
    with target.open('x',encoding='utf-8') as output:
        output.write(json.dumps(policy,indent=2,allow_nan=False)+'\n')
    verify_policy()
    print('Policy v1 frozen; model and threshold verified using validation only.')


if __name__ == '__main__':
    main()
