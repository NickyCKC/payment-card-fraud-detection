"""One-time assessment of policy v1 on its fixed final-test period."""
# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import subprocess

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

try:
    from scripts.decision_policy import ROOT, claim_assessment, decisions, digest, verify_policy
    from scripts.run_baselines import features, measurements
    from scripts.history_features import HistoryState, replay_features
    from scripts.prepare_splits import split_transactions
    from scripts.compare_models import error_summary
except ModuleNotFoundError:
    from decision_policy import ROOT, claim_assessment, decisions, digest, verify_policy
    from run_baselines import features, measurements
    from history_features import HistoryState, replay_features
    from prepare_splits import split_transactions
    from compare_models import error_summary


def read_assessment_timeline(root, protocol):
    manifest = json.loads((root/'data/splits/manifest.json').read_text())
    if manifest['protocol'] != protocol:
        raise ValueError('Manifest protocol differs')
    parts = {}
    for name in ['train','pending_before_fit','validation','label_wait','test']:
        path = root/f'data/splits/{name}.csv'
        info = manifest['partitions'][name]
        if digest(path) != info['csv_sha256']:
            raise ValueError(f'{name} hash differs from frozen manifest')
        frame = pd.read_csv(path)
        time = pd.to_datetime(frame['TX_DATETIME'])
        available = pd.to_datetime(frame['LABEL_AVAILABLE_AT'])
        if len(frame) != info['rows'] or not frame['TX_FRAUD'].isin([0,1]).all():
            raise ValueError('Invalid partition records')
        if int(frame['TX_FRAUD'].sum()) != info['frauds']:
            raise ValueError('Partition outcome count differs')
        if not (available == time+pd.Timedelta(days=protocol['label_delay_days'])).all():
            raise ValueError('Incorrect label availability')
        parts[name] = frame
    timeline = pd.concat(parts.values(),ignore_index=True).sort_values('TX_DATETIME',kind='stable')
    reconstructed = split_transactions(timeline,protocol)
    for name,frame in parts.items():
        if set(frame['TRANSACTION_ID']) != set(reconstructed[name]['TRANSACTION_ID']):
            raise ValueError('Partition boundaries differ from frozen protocol')
    return timeline,parts['test'],manifest


def main():
    policy = verify_policy()
    policy_path = ROOT/'configs/policy_v1.json'
    policy_hash = digest(policy_path)
    # Require the freeze and evaluation code to have been committed before access.
    frozen_paths = ['configs/policy_v1.json','scripts/evaluate_final.py','scripts/decision_policy.py']
    subprocess.run(['git','ls-files','--error-unmatch',*frozen_paths],cwd=ROOT,check=True,capture_output=True)
    subprocess.run(['git','diff','--exit-code','HEAD','--',*frozen_paths],cwd=ROOT,check=True,capture_output=True)
    source_commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    model = joblib.load(ROOT/policy['model_path'])
    if list(model.classes_) != [0,1] or model.n_features_in_ != len(policy['features']):
        raise ValueError('Frozen model interface differs')
    for key,value in policy['model_params'].items():
        if model.get_params()[key] != value:
            raise ValueError('Frozen model settings differ')
    output = ROOT/'reports/final_assessment'
    marker = output/'policy_v1.attempt.json'
    claim_assessment(marker,policy_hash)
    # No final-test rows are opened above this point.
    timeline,test,manifest = read_assessment_timeline(ROOT,policy['protocol'])
    historical = replay_features(timeline,HistoryState(policy['protocol']['label_delay_days']))
    base = features(timeline)
    base.index = timeline['TRANSACTION_ID']
    matrix = base.join(historical,validate='one_to_one').loc[test['TRANSACTION_ID'],policy['features']]
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Nonfinite final features')
    with threadpool_limits(limits=1):
        scores = model.predict_proba(matrix.to_numpy())[:,1]
    actions = decisions(scores,policy['threshold'])
    outcome = measurements(test['TX_FRAUD'],scores,policy['threshold'])
    if int((actions=='review').sum()) != outcome['flagged']:
        raise ValueError('Policy decisions and measured outcomes disagree')
    report = {'scope':'one-time synthetic final-test assessment of frozen policy v1',
              'policy_sha256':policy_hash,'frozen_source_commit':source_commit,
              'model_sha256':digest(ROOT/policy['model_path']),'protocol':policy['protocol'],
              'versions':policy['versions'],'features':policy['features'],
              'test_partition':manifest['partitions']['test'],
              'label_assessment_as_of':str(pd.Timestamp(policy['protocol']['end'])+pd.Timedelta(days=policy['protocol']['label_delay_days'])),
              'metrics':outcome,'average_precision':float(average_precision_score(test['TX_FRAUD'],scores)),
              'simulated_approved':int((actions=='approve').sum()),'simulated_reviewed':int((actions=='review').sum()),
              'validation_reference':policy['validation_reference'],
              'threshold_refitted':False,'model_refitted':False,'calibrated_probability_claim':False}
    row_scores = test[['TRANSACTION_ID','TX_DATETIME','TX_FRAUD']].copy()
    row_scores['score'],row_scores['decision'] = scores,actions
    row_scores.to_csv(output/'scores.csv',index=False,float_format='%.17g',lineterminator='\n')
    report['scores_sha256'] = digest(output/'scores.csv')
    with (output/'results.json').open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    analysis,examples = error_summary(test,matrix,scores,policy['threshold'])
    (output/'error_summary.json').write_text(json.dumps(analysis,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    examples.to_csv(output/'error_examples.csv',index=False)
    marker.write_text(json.dumps({'policy_sha256':policy_hash,'status':'complete',
                                  'results_sha256':digest(output/'results.json')},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Assessment complete. Policy and threshold unchanged; normal repeat access is blocked.')


if __name__ == '__main__':
    main()
