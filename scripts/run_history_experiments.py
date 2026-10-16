"""Compare feature groups on validation data without reading final-test rows."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scripts.run_baselines import (ROOT, FEATURES, features, read_development_data, select_threshold)
    from scripts.history_features import (HistoryState, replay_features, CUSTOMER_FEATURES, TERMINAL_FEATURES)
except ModuleNotFoundError:
    from run_baselines import (ROOT, FEATURES, features, read_development_data, select_threshold)
    from history_features import (HistoryState, replay_features, CUSTOMER_FEATURES, TERMINAL_FEATURES)


def development_replay(split_dir, protocol, train, validation, manifest):
    """Include the unlabeled pre-fit gap as observation history."""
    path = split_dir/'pending_before_fit.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['partitions']['pending_before_fit']['csv_sha256']:
        raise ValueError('Pending history hash mismatch')
    pending = pd.read_csv(path)
    times = pd.to_datetime(pending['TX_DATETIME'])
    available = pd.to_datetime(pending['LABEL_AVAILABLE_AT'])
    fit_at = pd.Timestamp(protocol['fit_at'])
    valid = ((times >= pd.Timestamp(protocol['start'])) & (times < fit_at) & (available > fit_at)
             & (available == times+pd.Timedelta(days=protocol['label_delay_days'])))
    if len(pending) != manifest['partitions']['pending_before_fit']['rows'] or not valid.all():
        raise ValueError('Pending history does not match label-delay protocol')
    timeline = pd.concat([train,pending,validation],ignore_index=True).sort_values('TX_DATETIME',kind='stable')
    if timeline['TRANSACTION_ID'].duplicated().any():
        raise ValueError('Overlapping development histories')
    return timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/history')
    args = parser.parse_args()
    protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
    baseline = json.loads((ROOT/'configs/baselines.json').read_text())
    config = json.loads((ROOT/'configs/history_features.json').read_text())
    if config['customer_windows_days'] != [1,7] or config['terminal_label_window_days'] != 14:
        raise ValueError('Feature implementation and configuration disagree')
    train, validation, manifest = read_development_data(args.splits,protocol)
    timeline = development_replay(args.splits,protocol,train,validation,manifest)
    historical = replay_features(timeline, HistoryState(protocol['label_delay_days']))
    base = features(timeline)
    base.index = timeline['TRANSACTION_ID']
    matrix = base.join(historical,validate='one_to_one')
    x_train = matrix.loc[train['TRANSACTION_ID']]
    x_val = matrix.loc[validation['TRANSACTION_ID']]
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Nonfinite replay features')
    variants = {'base':FEATURES, 'customer':FEATURES+CUSTOMER_FEATURES,
                'terminal':FEATURES+TERMINAL_FEATURES,
                'combined':FEATURES+CUSTOMER_FEATURES+TERMINAL_FEATURES}
    if list(variants) != config['variants']:
        raise ValueError('Variant implementation and configuration disagree')
    args.output.mkdir(parents=True,exist_ok=True)
    report = {'scope':'synthetic validation only; no final-test rows read',
              'protocol':protocol,'baseline_config':baseline,'history_config':config,
              'versions':{'python':platform.python_version(),'numpy':np.__version__,
                          'pandas':pd.__version__,'scikit_learn':sklearn.__version__},
              'source_splits':{k:manifest['partitions'][k] for k in ['train','pending_before_fit','validation']},
              'models':{}}
    predictions = pd.DataFrame({'TRANSACTION_ID':validation['TRANSACTION_ID'],'TX_FRAUD':validation['TX_FRAUD']})
    for name,columns in variants.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(**baseline['logistic_regression']))
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model.fit(x_train[columns],train['TX_FRAUD'].to_numpy())
        score = model.decision_function(x_val[columns])
        predictions[name] = score
        model_path = args.output/f'{name}.joblib'
        joblib.dump(model,model_path)
        np.testing.assert_array_equal(joblib.load(model_path).decision_function(x_val[columns]),score)
        outcome = {'features':columns,'average_precision':float(average_precision_score(validation['TX_FRAUD'],score)),
                   'operating_points':[select_threshold(validation['TX_FRAUD'],score,t) for t in baseline['false_positive_targets']],
                   'scaler_mean':model[0].mean_.tolist(),'scaler_scale':model[0].scale_.tolist(),
                   'coefficients_standardized':model[1].coef_[0].tolist(),
                   'intercept':float(model[1].intercept_[0]),'iterations':int(model[1].n_iter_[0])}
        report['models'][name] = outcome
        point = next(p for p in outcome['operating_points'] if p['target_false_positive_rate']==baseline['primary_false_positive_target'])
        print(name,json.dumps({'AP':outcome['average_precision'],'TP':point['tp'],'FP':point['fp'],'recall':point['recall']}),flush=True)
    def ranking(name):
        outcome = report['models'][name]
        point = next(p for p in outcome['operating_points'] if p['target_false_positive_rate']==baseline['primary_false_positive_target'])
        return (-point['recall'],point['fp'],len(outcome['features']))
    report['validation_recommendation'] = min(variants,key=ranking)
    predictions.to_csv(args.output/'validation_scores.csv',index=False,float_format='%.17g',lineterminator='\n')
    matrix.to_csv(args.output/'development_features.csv',index=True,float_format='%.17g',lineterminator='\n')
    report['feature_matrix_sha256'] = hashlib.sha256((args.output/'development_features.csv').read_bytes()).hexdigest()
    report['validation_scores_sha256'] = hashlib.sha256((args.output/'validation_scores.csv').read_bytes()).hexdigest()
    (args.output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Completed feature-group comparison; final-test performance remains untouched.')


if __name__ == '__main__':
    main()
