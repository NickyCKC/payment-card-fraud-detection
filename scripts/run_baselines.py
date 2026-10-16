"""Fit simple baselines and measure validation results; never open test.csv."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
import platform
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['amount', 'time_sin', 'time_cos']


def features(frame):
    """Use an explicit allowlist, independent of targets, IDs, or future history."""
    amount = pd.to_numeric(frame['TX_AMOUNT'], errors='raise').to_numpy(dtype=float)
    time = pd.to_datetime(frame['TX_DATETIME'], errors='raise')
    if time.isna().any() or time.dt.tz is not None or not np.isfinite(amount).all() or (amount < 0).any():
        raise ValueError('Require valid timezone-free times and finite nonnegative amounts')
    seconds = time.dt.hour * 3600 + time.dt.minute * 60 + time.dt.second
    angle = 2 * np.pi * seconds.to_numpy() / 86400
    return pd.DataFrame({'amount': amount, 'time_sin': np.sin(angle),
                         'time_cos': np.cos(angle)}, index=frame.index)


def checked_arrays(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError('Labels and scores must be nonempty matching vectors')
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2 or not np.isfinite(s).all():
        raise ValueError('Require both binary classes and finite scores')
    return y.astype(int), s


def wilson(successes, total):
    """Approximate 95% interval under an independent-binomial assumption."""
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z*z / total
    middle = (p + z*z/(2*total)) / denominator
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return [max(0., float(middle-half)), min(1., float(middle+half))]


def measurements(labels, scores, threshold):
    y, s = checked_arrays(labels, scores)
    # None encodes a threshold above every score, with no JSON Infinity values.
    predicted = np.zeros(len(s), dtype=bool) if threshold is None else s >= threshold
    tp = int(((y == 1) & predicted).sum())
    fp = int(((y == 0) & predicted).sum())
    fn, tn = int((y == 1).sum())-tp, int((y == 0).sum())-fp
    return {
        'threshold':threshold, 'tp':tp, 'fp':fp, 'fn':fn, 'tn':tn,
        'recall':tp/(tp+fn), 'precision':tp/(tp+fp) if tp+fp else None,
        'false_positive_rate':fp/(fp+tn), 'flagged':tp+fp, 'flagged_rate':(tp+fp)/len(y),
        'recall_wilson95':wilson(tp, tp+fn), 'precision_wilson95':wilson(tp, tp+fp),
        'false_positive_rate_wilson95':wilson(fp, fp+tn)
    }


def select_threshold(labels, scores, target):
    y, s = checked_arrays(labels, scores)
    if not np.isfinite(target) or not 0 <= target <= 1:
        raise ValueError('False-positive target must be between zero and one')
    fpr, recall, thresholds = roc_curve(y, s, drop_intermediate=False)
    candidates = np.flatnonzero(fpr <= target)
    # Thresholds are already descending; first index wins a remaining tie.
    best = min(candidates, key=lambda i: (-recall[i], fpr[i], i))
    threshold = None if np.isinf(thresholds[best]) else float(thresholds[best])
    result = measurements(y, s, threshold)
    result['target_false_positive_rate'] = target
    return result


def fit_logistic(train, config):
    model = make_pipeline(StandardScaler(), LogisticRegression(**config))
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(features(train), train['TX_FRAUD'].to_numpy())
    return model


def read_development_data(split_dir, protocol):
    """Validate manifests and training eligibility without reading final-test rows."""
    manifest = json.loads((split_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest['protocol'] != protocol or manifest['dataset_sha256'] != protocol['dataset_sha256']:
        raise ValueError('Split manifest does not match evaluation protocol')
    frames = {}
    for name in ['train', 'validation']:
        path = split_dir/f'{name}.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['partitions'][name]['csv_sha256']:
            raise ValueError(f'{name} split hash mismatch')
        frame = pd.read_csv(path)
        time = pd.to_datetime(frame['TX_DATETIME'])
        available = pd.to_datetime(frame['LABEL_AVAILABLE_AT'])
        if len(frame) != manifest['partitions'][name]['rows'] or frame.empty:
            raise ValueError('Split row count mismatch')
        if time.isna().any() or not time.is_monotonic_increasing or frame['TRANSACTION_ID'].duplicated().any():
            raise ValueError('Invalid split ordering or identifiers')
        if not (available == time + pd.Timedelta(days=protocol['label_delay_days'])).all():
            raise ValueError('Label availability differs from protocol')
        fit_at = pd.Timestamp(protocol['fit_at'])
        if name == 'train':
            valid = (time >= pd.Timestamp(protocol['start'])) & (time < fit_at) & (available <= fit_at)
        else:
            valid = (time >= fit_at) & (time < pd.Timestamp(protocol['validation_end']))
            valid &= available <= pd.Timestamp(protocol['test_start'])
        if not valid.all():
            raise ValueError(f'{name} contains ineligible transactions')
        checked_arrays(frame['TX_FRAUD'], frame['TX_AMOUNT'])
        frames[name] = frame
    if set(frames['train']['TRANSACTION_ID']) & set(frames['validation']['TRANSACTION_ID']):
        raise ValueError('Training and validation overlap')
    return frames['train'], frames['validation'], manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', type=Path, default=ROOT/'data/splits')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/baselines')
    args = parser.parse_args()
    protocol = json.loads((ROOT/'configs/evaluation.json').read_text(encoding='utf-8'))
    experiment = json.loads((ROOT/'configs/baselines.json').read_text(encoding='utf-8'))
    if experiment['features'] != FEATURES:
        raise ValueError('Feature configuration and implementation disagree')
    train, validation, manifest = read_development_data(args.splits, protocol)
    model = fit_logistic(train, experiment['logistic_regression'])
    x = features(validation)
    scores = {'amount_rule':validation['TX_AMOUNT'].to_numpy(),
              'logistic_regression':model.decision_function(x)}
    labels = validation['TX_FRAUD'].to_numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        'scope':'validation only; thresholds selected and assessed on the same validation period',
        'protocol':protocol, 'experiment':experiment,
        'versions':{'python':platform.python_version(), 'numpy':np.__version__,
                    'pandas':pd.__version__, 'scikit_learn':sklearn.__version__},
        'splits':{k:manifest['partitions'][k] for k in ['train','validation']},
        'validation_fraud_prevalence':float(labels.mean()),
        'training_class_weights':{str(k):len(train)/(2*int((train['TX_FRAUD']==k).sum())) for k in [0,1]},
        'logistic_state':{
            'feature_names':FEATURES,
            'scaler_mean':model[0].mean_.tolist(), 'scaler_scale':model[0].scale_.tolist(),
            'coefficients_standardized':model[1].coef_[0].tolist(),
            'intercept':float(model[1].intercept_[0]), 'iterations':int(model[1].n_iter_[0])},
        'models':{}
    }
    for name, score in scores.items():
        report['models'][name] = {
            'average_precision':float(average_precision_score(labels, score)),
            'operating_points':[select_threshold(labels, score, target)
                                for target in experiment['false_positive_targets']]
        }
    joblib.dump(model, args.output/'logistic_regression.joblib')
    loaded = joblib.load(args.output/'logistic_regression.joblib')
    if not np.array_equal(loaded.decision_function(x), scores['logistic_regression']):
        raise ValueError('Saved model does not reproduce validation scores')
    predictions = pd.DataFrame({'TRANSACTION_ID':validation['TRANSACTION_ID'], 'TX_FRAUD':labels,
                                **scores})
    predictions.to_csv(args.output/'validation_scores.csv', index=False, float_format='%.17g', lineterminator='\n')
    report['validation_scores_sha256'] = hashlib.sha256((args.output/'validation_scores.csv').read_bytes()).hexdigest()
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for name, outcome in report['models'].items():
        print(name, 'average_precision=', round(outcome['average_precision'], 6))
        for row in outcome['operating_points']:
            print(json.dumps(row))
    print('Saved validation results and model. Final-test transactions were not read.')


if __name__ == '__main__':
    main()
