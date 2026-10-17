"""Controlled development-only imbalance comparison; preserve frozen policy v1."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.decision_policy import digest, verify_policy
from scripts.history_features import CUSTOMER_FEATURES, TERMINAL_FEATURES, HistoryState, replay_features
from scripts.run_baselines import ROOT, FEATURES, features, read_development_data, select_threshold
from scripts.run_history_experiments import development_replay

COLUMNS = FEATURES + CUSTOMER_FEATURES + TERMINAL_FEATURES
METHODS = ['unweighted', 'class_weight', 'random_undersampling', 'smote']


def constraint_audit(values, columns=COLUMNS):
    """Count necessary feature constraints, not proof of realistic transactions."""
    x = pd.DataFrame(values, columns=columns)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Nonfinite feature values')
    tol = 1e-8
    counts = ['customer_count_1d', 'customer_count_7d', 'terminal_known_count_14d']
    flags = ['customer_no_history_7d', 'terminal_no_label_history_14d']
    violations = {
        'fractional_counts': (np.abs(x[counts] - np.round(x[counts])) > tol).any(axis=1),
        'nonbinary_flags': ((np.abs(x[flags]) > tol) & (np.abs(x[flags]-1) > tol)).any(axis=1),
        'time_not_on_unit_circle': np.abs(x.time_sin**2 + x.time_cos**2 - 1) > tol,
        'customer_count_order': x.customer_count_1d > x.customer_count_7d + tol,
        'customer_absence_mismatch': np.abs(x.customer_no_history_7d - (x.customer_count_7d < tol)) > tol,
        'terminal_absence_mismatch': np.abs(x.terminal_no_label_history_14d - (x.terminal_known_count_14d < tol)) > tol,
        'amount_ratio_mismatch': np.abs(x.customer_amount_ratio_7d - np.where(
            x.customer_count_7d < tol, 0, x.amount/(1+x.customer_mean_7d))) > tol,
        'fractional_known_fraud_count': np.abs(x.terminal_known_count_14d*x.terminal_known_fraud_rate_14d
            - np.round(x.terminal_known_count_14d*x.terminal_known_fraud_rate_14d)) > tol,
    }
    any_bad = np.zeros(len(x), dtype=bool)
    for mask in violations.values():
        any_bad |= np.asarray(mask)
    return {'rows':len(x), 'rows_with_any_violation':int(any_bad.sum()),
            'violations':{k:int(v.sum()) for k,v in violations.items()}, 'tolerance':tol}


def prepare_training(x, y, method, seed, config):
    """Accept eligible training rows only; no validation argument exists."""
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != len(COLUMNS) or y.shape != (len(x),):
        raise ValueError('Training matrix and labels must align')
    if not np.isfinite(x).all() or not np.isin(y, [0,1]).all() or set(y) != {0,1}:
        raise ValueError('Require finite features and both binary labels')
    if (y == 1).sum() >= (y == 0).sum():
        raise ValueError('This experiment requires fraud to be the minority')
    metadata = {'seed':seed, 'synthetic_rows':0, 'scaler':None}
    if method in ['unweighted', 'class_weight']:
        out_x, out_y = x.copy(), y.copy()
    elif method == 'random_undersampling':
        sampler = RandomUnderSampler(sampling_strategy=config['sampling_strategy'], random_state=seed)
        out_x, out_y = sampler.fit_resample(x,y)
        metadata['selected_indices_sha256'] = hashlib.sha256(
            sampler.sample_indices_.astype('<i8').tobytes()).hexdigest()
    elif method == 'smote':
        scaler = StandardScaler().fit(x)
        sampler = SMOTE(sampling_strategy=config['sampling_strategy'],
                        k_neighbors=config['smote_k_neighbors'], random_state=seed)
        scaled, out_y = sampler.fit_resample(scaler.transform(x), y)
        # Preserve all original rows bit-for-bit. Only synthetic points need inverse scaling.
        generated = scaler.inverse_transform(scaled[len(x):])
        out_x = np.vstack([x,generated])
        metadata.update(synthetic_rows=len(generated), synthetic_constraints=constraint_audit(generated),
                        scaler={'rows_fitted':len(x),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()})
    else:
        raise ValueError('Unknown imbalance method')
    metadata['training_counts'] = {str(k):int((out_y==k).sum()) for k in [0,1]}
    return out_x, out_y, metadata


def operating_points(labels, scores, targets):
    points = []
    for target in targets:
        point = select_threshold(labels,scores,target)
        point['f1'] = 2*point['tp']/(2*point['tp']+point['fp']+point['fn'])
        points.append(point)
    return points


def primary(outcome, target):
    return next(p for p in outcome['operating_points'] if p['target_false_positive_rate']==target)


def load_development(split_dir):
    protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
    train, validation, manifest = read_development_data(split_dir,protocol)
    timeline = development_replay(split_dir,protocol,train,validation,manifest)
    history = replay_features(timeline,HistoryState(protocol['label_delay_days']))
    base = features(timeline)
    base.index = timeline['TRANSACTION_ID']
    matrix = base.join(history,validate='one_to_one')[COLUMNS]
    return train, validation, matrix, manifest, protocol


def plot_curves(labels, scores, output, representative_seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,6),layout='constrained')
    for method in METHODS:
        key = method if method in METHODS[:2] else f'{method}_seed_{representative_seed}'
        precision, recall, _ = precision_recall_curve(labels,scores[key])
        ax.step(recall,precision,where='post',linewidth=1.4,
                label=f'{method.replace("_"," ")} (AP {average_precision_score(labels,scores[key]):.3f})')
    ax.axhline(float(np.mean(labels)),color='gray',linestyle='--',label='Fraud prevalence reference')
    ax.set(xlabel='Recall: fraction of fraud caught',ylabel='Precision: fraction of alerts that are fraud',
           xlim=(0,1),ylim=(0,1.02),title=f'Synthetic validation: imbalance methods (sampling seed {representative_seed})')
    ax.legend(loc='upper right',fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(output/'precision-recall.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/imbalance')
    args = parser.parse_args()
    verify_policy()
    # Import optional samplers before any timing, including the unweighted baseline.
    import imblearn.over_sampling
    import imblearn.under_sampling
    config_path = ROOT/'configs/imbalance_comparison.json'
    config = json.loads(config_path.read_text())
    if config['methods'] != METHODS:
        raise ValueError('Configured methods differ from implementation')
    comparison = json.loads((ROOT/'configs/model_comparison.json').read_text())
    original_params = next(c['params'] for c in comparison['candidates'] if c['name']=='gradient_boosting')
    train, validation, matrix, manifest, protocol = load_development(args.splits)
    x_train = matrix.loc[train.TRANSACTION_ID].to_numpy()
    x_val = matrix.loc[validation.TRANSACTION_ID].to_numpy()
    y_train, labels = train.TX_FRAUD.to_numpy(), validation.TX_FRAUD.to_numpy()
    if constraint_audit(matrix.to_numpy())['rows_with_any_violation']:
        raise ValueError('Original features violate audited constraints')
    # Original saved rows are never resampled, scaled, or shuffled for evaluation.
    val_hash = hashlib.sha256(x_val.astype('<f8').tobytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    report = {'scope':'Exploratory synthetic validation; thresholds selected and measured on same period; no final-test access',
              'experiment_config':config, 'experiment_config_sha256':digest(config_path),
              'protocol':protocol, 'features':COLUMNS, 'model_params':original_params,
              'versions':{'python':platform.python_version(),**{p:importlib.metadata.version(p)
                 for p in ['numpy','pandas','scikit-learn','imbalanced-learn','sklearn-compat','matplotlib']}},
              'source_sha256':{name:digest(ROOT/name) for name in [
                  'scripts/compare_imbalance.py','requirements-experiments.txt','configs/model_comparison.json',
                  'scripts/history_features.py','scripts/run_baselines.py','scripts/run_history_experiments.py']},
              'source_splits':{k:manifest['partitions'][k] for k in ['train','pending_before_fit','validation']},
              'training_counts':{str(k):int((y_train==k).sum()) for k in [0,1]},
              'validation_counts':{str(k):int((labels==k).sum()) for k in [0,1]},
              'validation_matrix_sha256':val_hash,'original_feature_constraints':constraint_audit(matrix.to_numpy()),
              'runs':{}}
    scores, curve_data = {}, {}
    with threadpool_limits(limits=config['threads']):
        for method in METHODS:
            seeds = [None] if method in METHODS[:2] else config['sampling_seeds']
            for seed in seeds:
                name = method if seed is None else f'{method}_seed_{seed}'
                before = time.perf_counter()
                fit_x, fit_y, metadata = prepare_training(x_train,y_train,method,seed,config)
                sampling_seconds = time.perf_counter()-before
                params = {**original_params,'class_weight':'balanced' if method=='class_weight' else None}
                model = HistGradientBoostingClassifier(**params)
                before = time.perf_counter()
                model.fit(fit_x,fit_y)
                fit_seconds = time.perf_counter()-before
                score = model.predict_proba(x_val)[:,1]
                scores[name] = score
                report['runs'][name] = {'method':method,'sampling':metadata,'model_params':params,
                    'sampling_seconds':sampling_seconds,'fit_seconds':fit_seconds,
                    'average_precision':float(average_precision_score(labels,score)),
                    'roc_auc':float(roc_auc_score(labels,score)),
                    'scores_sha256':hashlib.sha256(score.astype('<f8').tobytes()).hexdigest(),
                    'operating_points':operating_points(labels,score,config['false_positive_targets'])}
                p,r,t = precision_recall_curve(labels,score)
                curve_data[name] = {'precision':p.tolist(),'recall':r.tolist(),'thresholds':t.tolist()}
                point = primary(report['runs'][name],config['primary_false_positive_target'])
                print(name,json.dumps({'AP':report['runs'][name]['average_precision'],
                                      'TP':point['tp'],'FP':point['fp'],'F1':point['f1']}),flush=True)
    if len(report['runs']) != config['fit_budget']:
        raise ValueError('Fit budget differs from declared experiment')
    # Require exact reproduction of the already reviewed weighted model metrics.
    reference = json.loads((ROOT/'docs/model-comparison-results.json').read_text())['models']['gradient_boosting']
    weighted = report['runs']['class_weight']
    if weighted['average_precision'] != reference['average_precision']:
        raise ValueError('Weighted baseline average precision differs from original')
    for got, expected in zip(weighted['operating_points'],reference['operating_points'],strict=True):
        if {k:v for k,v in got.items() if k!='f1'} != expected:
            raise ValueError('Weighted baseline operating points differ from original')
    if hashlib.sha256(x_val.astype('<f8').tobytes()).hexdigest()!=val_hash:
        raise ValueError('Validation matrix was mutated')
    verify_policy()
    report['verification'] = {'weighted_baseline_matches_reviewed_metrics':True,
        'validation_matrix_unchanged':True,'frozen_policy_verified_before_and_after':True,
        'final_evaluator_invoked':False,'actual_fits':len(report['runs'])}
    pd.DataFrame({'TRANSACTION_ID':validation.TRANSACTION_ID,'TX_FRAUD':labels,**scores}).to_csv(
        args.output/'validation_scores.csv',index=False,float_format='%.17g',lineterminator='\n')
    (args.output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (args.output/'precision-recall.json').write_text(json.dumps(curve_data,allow_nan=False)+'\n',encoding='utf-8')
    plot_curves(labels,scores,args.output,config['sampling_seeds'][0])
    print('Completed development-only comparison. Frozen policy verified; no promotion performed.')


if __name__ == '__main__':
    main()
