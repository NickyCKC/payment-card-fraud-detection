"""Compare weighted/unweighted boosting across fixed chronological development windows."""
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
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.compare_imbalance import COLUMNS, operating_points, primary
from scripts.decision_policy import ROOT, digest, verify_policy
from scripts.history_features import HistoryState, replay_features
from scripts.run_baselines import features, read_development_data
from scripts.run_history_experiments import development_replay


def validate_windows(config, protocol):
    if config['methods'] != ['unweighted','class_weight'] or config['label_delay_days'] != protocol['label_delay_days']:
        raise ValueError('Methods or label delay differ from declared protocol')
    windows = config['windows']
    if not windows or config['fit_budget'] != 2*len(windows):
        raise ValueError('Window count differs from fit budget')
    previous_end, names = None,set()
    for window in windows:
        fit, end = pd.Timestamp(window['fit_at']),pd.Timestamp(window['validation_end'])
        if pd.isna(fit) or pd.isna(end) or fit.tz is not None or end.tz is not None:
            raise ValueError('Require valid timezone-free window boundaries')
        if not pd.Timestamp(protocol['start']) < fit < end <= pd.Timestamp(protocol['validation_end']):
            raise ValueError('Window exceeds existing development boundary')
        if end+pd.Timedelta(days=protocol['label_delay_days']) > pd.Timestamp(protocol['test_start']):
            raise ValueError('Window labels are not mature by development assessment cutoff')
        if previous_end is not None and fit < previous_end:
            raise ValueError('Validation windows overlap or are out of order')
        if window['name'] in names:
            raise ValueError('Duplicate window name')
        names.add(window['name'])
        previous_end = end


def load_timeline(split_dir, protocol):
    train,val,manifest = read_development_data(split_dir,protocol)
    timeline = development_replay(split_dir,protocol,train,val,manifest)
    times = pd.to_datetime(timeline.TX_DATETIME)
    if not ((times>=pd.Timestamp(protocol['start'])) & (times<pd.Timestamp(protocol['validation_end']))).all():
        raise ValueError('Timeline exceeds development boundary')
    history = replay_features(timeline,HistoryState(protocol['label_delay_days']))
    base = features(timeline)
    base.index = timeline.TRANSACTION_ID
    matrix = base.join(history,validate='one_to_one')[COLUMNS]
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Nonfinite development features')
    return timeline,matrix,manifest


def window_rows(timeline, window):
    times = pd.to_datetime(timeline.TX_DATETIME)
    available = pd.to_datetime(timeline.LABEL_AVAILABLE_AT)
    fit,end = pd.Timestamp(window['fit_at']),pd.Timestamp(window['validation_end'])
    train = timeline.loc[(times<fit) & (available<=fit)]
    validation = timeline.loc[(times>=fit) & (times<end)]
    for part in [train,validation]:
        if part.empty or set(part.TX_FRAUD.unique())!={0,1}:
            raise ValueError('Each window needs training/validation with both classes')
    if set(train.TRANSACTION_ID) & set(validation.TRANSACTION_ID):
        raise ValueError('Window training and validation overlap')
    return train,validation


def frame_summary(frame):
    return {'rows':len(frame),'frauds':int(frame.TX_FRAUD.sum()),
            'genuine':int((frame.TX_FRAUD==0).sum()),
            'first_transaction':str(pd.to_datetime(frame.TX_DATETIME).min()),
            'last_transaction':str(pd.to_datetime(frame.TX_DATETIME).max()),
            'latest_label_available':str(pd.to_datetime(frame.LABEL_AVAILABLE_AT).max()),
            'transaction_ids_sha256':hashlib.sha256(frame.TRANSACTION_ID.to_numpy(dtype='<i8').tobytes()).hexdigest()}


def evaluate_window(timeline, matrix, window, params, targets):
    train,validation = window_rows(timeline,window)
    x_train = matrix.loc[train.TRANSACTION_ID].to_numpy()
    x_val = matrix.loc[validation.TRANSACTION_ID].to_numpy()
    y_train,labels = train.TX_FRAUD.to_numpy(),validation.TX_FRAUD.to_numpy()
    result = {'window':window,'train':frame_summary(train),'validation':frame_summary(validation),'methods':{}}
    predictions = validation[['TRANSACTION_ID','TX_DATETIME','TX_FRAUD']].copy()
    predictions.insert(0,'window',window['name'])
    for method in ['unweighted','class_weight']:
        settings = {**params,'class_weight':'balanced' if method=='class_weight' else None}
        model = HistGradientBoostingClassifier(**settings)
        before = time.perf_counter()
        model.fit(x_train,y_train)
        elapsed = time.perf_counter()-before
        scores = model.predict_proba(x_val)[:,1]
        predictions[method] = scores
        result['methods'][method] = {'model_params':settings,'fit_seconds':elapsed,
            'average_precision':float(average_precision_score(labels,scores)),
            'roc_auc':float(roc_auc_score(labels,scores)),
            'scores_sha256':hashlib.sha256(scores.astype('<f8').tobytes()).hexdigest(),
            'operating_points':operating_points(labels,scores,targets)}
    return result,predictions


def summarize(windows, target):
    summary = {'window_count':len(windows),'recall_wins':{'unweighted':0,'class_weight':0,'tie':0},
               'average_precision_wins':{'unweighted':0,'class_weight':0,'tie':0},'methods':{}}
    for window in windows:
        methods = window['methods']
        for field,key in [('recall','recall_wins'),('average_precision','average_precision_wins')]:
            a,b = [primary(methods[m],target)['recall'] if field=='recall' else methods[m][field]
                   for m in ['unweighted','class_weight']]
            summary[key]['unweighted' if a>b else 'class_weight' if b>a else 'tie'] += 1
    for method in ['unweighted','class_weight']:
        points = [primary(w['methods'][method],target) for w in windows]
        totals = {key:sum(p[key] for p in points) for key in ['tp','fp','fn','tn']}
        tp,fp,fn,tn = [totals[key] for key in ['tp','fp','fn','tn']]
        summary['methods'][method] = {'summed_window_counts':totals,'pooled_recall':tp/(tp+fn),
            'pooled_precision':tp/(tp+fp) if tp+fp else None,'pooled_false_positive_rate':fp/(fp+tn),
            'mean_window_average_precision':float(np.mean([w['methods'][method]['average_precision'] for w in windows]))}
    return summary


def plot_windows(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    labels = [w['window']['name'].replace('_','–') for w in report['windows']]
    for method,marker in [('unweighted','o'),('class_weight','s')]:
        axes[0].plot(labels,[100*primary(w['methods'][method],.01)['recall'] for w in report['windows']],
                     marker=marker,label=method.replace('_',' '))
        axes[1].plot(labels,[w['methods'][method]['average_precision'] for w in report['windows']],
                     marker=marker,label=method.replace('_',' '))
    axes[0].set(ylabel='Fraud recall (%)',ylim=(0,100),title='Recall under 1% validation false positives')
    axes[1].set(ylabel='Average precision',ylim=(0,1),title='Ranking quality across thresholds')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
        ax.set_xlabel('Chronological validation window (2026)')
    fig.suptitle('Synthetic development windows: expanding training, seven-day label delay')
    fig.savefig(output/'temporal-weighting.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/temporal-weighting')
    args = parser.parse_args()
    verify_policy()
    config_path = ROOT/'configs/temporal_weighting.json'
    config = json.loads(config_path.read_text())
    protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
    validate_windows(config,protocol)
    params = next(c['params'] for c in json.loads((ROOT/'configs/model_comparison.json').read_text())['candidates']
                  if c['name']=='gradient_boosting')
    timeline,matrix,manifest = load_timeline(args.splits,protocol)
    matrix_hash = hashlib.sha256(matrix.to_numpy(dtype='<f8').tobytes()).hexdigest()
    report = {'scope':'Exploratory synthetic development; per-window threshold selection and measurement on same data',
        'config':config,'protocol':protocol,'features':COLUMNS,'config_sha256':digest(config_path),
        'source_sha256':{name:digest(ROOT/name) for name in ['scripts/compare_temporal_weighting.py',
            'scripts/compare_imbalance.py','scripts/history_features.py','scripts/run_baselines.py',
            'scripts/run_history_experiments.py','configs/model_comparison.json','requirements-experiments.txt']},
        'versions':{'python':platform.python_version(),**{p:importlib.metadata.version(p)
                    for p in ['numpy','pandas','scikit-learn','matplotlib']}},
        'source_splits':{k:manifest['partitions'][k] for k in ['train','pending_before_fit','validation']},
        'development_feature_matrix_sha256':matrix_hash,'windows':[]}
    predictions = []
    with threadpool_limits(limits=config['threads']):
        for window in config['windows']:
            outcome,score_frame = evaluate_window(timeline,matrix,window,params,config['false_positive_targets'])
            report['windows'].append(outcome)
            predictions.append(score_frame)
            for name,result in outcome['methods'].items():
                point = primary(result,config['primary_false_positive_target'])
                print(window['name'],name,json.dumps({'TP':point['tp'],'FP':point['fp'],
                     'recall':point['recall'],'AP':result['average_precision']}),flush=True)
    if hashlib.sha256(matrix.to_numpy(dtype='<f8').tobytes()).hexdigest()!=matrix_hash:
        raise ValueError('Development matrix was mutated')
    verify_policy()
    report['summary'] = summarize(report['windows'],config['primary_false_positive_target'])
    report['verification'] = {'actual_fits':2*len(report['windows']),'frozen_policy_verified_before_and_after':True,
                             'development_matrix_unchanged':True,'final_evaluator_invoked':False}
    args.output.mkdir(parents=True,exist_ok=True)
    pd.concat(predictions,ignore_index=True).to_csv(args.output/'validation_scores.csv',index=False,
        float_format='%.17g',lineterminator='\n')
    report['validation_scores_csv_sha256'] = hashlib.sha256((args.output/'validation_scores.csv').read_bytes()).hexdigest()
    (args.output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    plot_windows(report,args.output)
    print('Completed six development fits; frozen policy verified, no promotion performed.')


if __name__ == '__main__':
    main()
