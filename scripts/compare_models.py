"""Fixed-budget validation model comparison, prediction timing, and errors."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_info, threadpool_limits

try:
    from scripts.run_baselines import ROOT, FEATURES, features, read_development_data, select_threshold
    from scripts.history_features import HistoryState, replay_features, CUSTOMER_FEATURES, TERMINAL_FEATURES
    from scripts.run_history_experiments import development_replay
except ModuleNotFoundError:
    from run_baselines import ROOT, FEATURES, features, read_development_data, select_threshold
    from history_features import HistoryState, replay_features, CUSTOMER_FEATURES, TERMINAL_FEATURES
    from run_history_experiments import development_replay


def build_model(candidate, logistic_params):
    kind, params = candidate['kind'], candidate['params']
    if kind == 'amount_rule':
        return None
    if kind == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression(**logistic_params))
    constructors = {'decision_tree':DecisionTreeClassifier, 'random_forest':RandomForestClassifier,
                    'gradient_boosting':HistGradientBoostingClassifier}
    if kind not in constructors:
        raise ValueError('Unknown model kind')
    return constructors[kind](**params)


def score_model(model, kind, matrix):
    if kind == 'amount_rule':
        return matrix[:,0]
    if kind == 'logistic':
        return model.decision_function(matrix)
    return model.predict_proba(matrix)[:,1]


def primary_point(outcome, target):
    return next(p for p in outcome['operating_points'] if p['target_false_positive_rate'] == target)


def select_candidate(outcomes, target):
    # Dict insertion order is the declared final tie-break, not measured latency.
    return min(outcomes, key=lambda name:(-primary_point(outcomes[name],target)['recall'],
                                         primary_point(outcomes[name],target)['fp']))


def error_summary(validation, matrix, scores, threshold):
    """Describe errors without changing model selection or fitting."""
    if len(scores) != len(validation) or not matrix.index.equals(pd.Index(validation['TRANSACTION_ID'],name=matrix.index.name)):
        raise ValueError('Error analysis rows are not aligned')
    work = validation[['TRANSACTION_ID','TX_DATETIME','TX_AMOUNT','TX_FRAUD']].copy().reset_index(drop=True)
    work['score'] = scores
    flagged = np.zeros(len(work),dtype=bool) if threshold is None else scores >= threshold
    work['flagged'] = flagged
    work['error'] = np.select([(work['TX_FRAUD']==1)&~flagged,(work['TX_FRAUD']==0)&flagged],
                              ['missed_fraud','false_alarm'], default='correct')
    work['day'] = pd.to_datetime(work['TX_DATETIME']).dt.strftime('%Y-%m-%d')
    work['amount_band'] = pd.cut(work['TX_AMOUNT'],[-np.inf,50,150,np.inf],right=False,
                                 labels=['below_50','50_to_below_150','150_or_more']).astype(str)
    count = matrix['terminal_known_count_14d'].to_numpy()
    work['terminal_history'] = np.select([count==0,count<5],['none','1_to_4'],default='5_or_more')
    work['customer_history'] = np.where(matrix['customer_no_history_7d'].to_numpy()==1,'none','present')
    work['terminal_known_count_14d'] = count
    work['terminal_known_fraud_rate_14d'] = matrix['terminal_known_fraud_rate_14d'].to_numpy()
    work['customer_amount_ratio_7d'] = matrix['customer_amount_ratio_7d'].to_numpy()
    summary = {}
    for field in ['day','amount_band','terminal_history','customer_history']:
        summary[field] = []
        for value,part in work.groupby(field,sort=True):
            fraud = part['TX_FRAUD']==1
            tp = int((fraud & part['flagged']).sum())
            fp = int((~fraud & part['flagged']).sum())
            positives, negatives = int(fraud.sum()), int((~fraud).sum())
            summary[field].append({'group':str(value),'rows':len(part),'frauds':positives,
                'genuine':negatives,'tp':tp,'fp':fp,'fn':positives-tp,'tn':negatives-fp,
                'recall':tp/positives if positives else None,
                'false_positive_rate':fp/negatives if negatives else None})
    # Local inspection examples are synthetic; never included in model inputs.
    examples = pd.concat([work.loc[work['error']=='false_alarm'].nlargest(10,'score'),
                          work.loc[work['error']=='missed_fraud'].nsmallest(10,'score')])
    return summary, examples


def benchmark(models, kinds, matrices, config, seed):
    """Measure prebuilt numeric inputs; no feature construction or I/O timed."""
    rng = np.random.default_rng(seed)
    names = list(models)
    samples = {name:{str(size):[] for size in config['batch_sizes']} for name in names}
    # Every candidate receives the same sampled validation row positions.
    rows = len(next(iter(matrices.values())))
    inputs = {name:{} for name in names}
    for size in config['batch_sizes']:
        calls = config['single_calls_per_round'] if size == 1 else config['batch_calls_per_round']
        indices = [rng.integers(0,rows,size=size) for _ in range(calls)]
        for name in names:
            inputs[name][size] = [np.ascontiguousarray(matrices[name][idx]) for idx in indices]
    for round_id in range(config['rounds']):
        for name in rng.permutation(names):
            model, kind = models[name], kinds[name]
            for size in config['batch_sizes']:
                batches = inputs[name][size]
                for i in range(config['warmup_calls']):
                    score_model(model,kind,batches[i % len(batches)])
                for batch in batches:
                    before = time.perf_counter_ns()
                    score_model(model,kind,batch)
                    elapsed = time.perf_counter_ns()-before
                    samples[name][str(size)].append(elapsed/1_000_000)
    result = {}
    for name in names:
        result[name] = {}
        for size,values in samples[name].items():
            result[name][size] = {'calls':len(values),'p50_request_ms':float(np.percentile(values,50)),
                                  'p95_request_ms':float(np.percentile(values,95))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/model-comparison')
    args = parser.parse_args()
    protocol = json.loads((ROOT/'configs/evaluation.json').read_text())
    baseline = json.loads((ROOT/'configs/baselines.json').read_text())
    history = json.loads((ROOT/'configs/history_features.json').read_text())
    config = json.loads((ROOT/'configs/model_comparison.json').read_text())
    if history['customer_windows_days'] != [1,7] or history['terminal_label_window_days'] != 14:
        raise ValueError('Feature configuration differs from implementation')
    train, validation, manifest = read_development_data(args.splits,protocol)
    timeline = development_replay(args.splits,protocol,train,validation,manifest)
    past = replay_features(timeline,HistoryState(protocol['label_delay_days']))
    base = features(timeline)
    base.index = timeline['TRANSACTION_ID']
    matrix = base.join(past,validate='one_to_one')
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Nonfinite features')
    groups = {'amount':['amount'],'terminal':FEATURES+TERMINAL_FEATURES,
              'combined':FEATURES+CUSTOMER_FEATURES+TERMINAL_FEATURES}
    x_train, x_val = matrix.loc[train['TRANSACTION_ID']], matrix.loc[validation['TRANSACTION_ID']]
    labels = validation['TX_FRAUD'].to_numpy()
    args.output.mkdir(parents=True,exist_ok=True)
    report = {'scope':'synthetic validation only; thresholds selected on validation',
        'protocol':protocol,'baseline_config':baseline,'history_config':history,'comparison_config':config,
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
                    'scikit_learn':sklearn.__version__},
        'source_splits':{k:manifest['partitions'][k] for k in ['train','pending_before_fit','validation']},
        'models':{}}
    models, kinds, inputs, all_scores = {}, {}, {}, {}
    fits = 0
    with threadpool_limits(limits=config['latency']['threads']):
        for candidate in config['candidates']:
            name,kind = candidate['name'],candidate['kind']
            columns = groups[candidate['feature_group']]
            model = build_model(candidate,baseline['logistic_regression'])
            if model is not None:
                fits += 1
                if fits > config['fit_budget_per_run']:
                    raise ValueError('Declared fit budget exceeded')
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning)
                    model.fit(x_train[columns].to_numpy(),train['TX_FRAUD'].to_numpy())
            values = np.ascontiguousarray(x_val[columns].to_numpy())
            scores = score_model(model,kind,values)
            if model is not None:
                joblib.dump(model,args.output/f'{name}.joblib')
                restored = joblib.load(args.output/f'{name}.joblib')
                np.testing.assert_array_equal(score_model(restored,kind,values),scores)
            models[name], kinds[name], inputs[name], all_scores[name] = model,kind,values,scores
            outcome = {'features':columns,'candidate':candidate,
                'average_precision':float(average_precision_score(labels,scores)),
                'operating_points':[select_threshold(labels,scores,t) for t in baseline['false_positive_targets']]}
            report['models'][name] = outcome
            point = primary_point(outcome,baseline['primary_false_positive_target'])
            print(name,json.dumps({'AP':outcome['average_precision'],'TP':point['tp'],'FP':point['fp']}),flush=True)
        report['actual_fits'] = fits
        selected = select_candidate(report['models'],baseline['primary_false_positive_target'])
        report['validation_recommendation'] = selected
        score_frame = pd.DataFrame({'TRANSACTION_ID':validation['TRANSACTION_ID'],'TX_FRAUD':labels,**all_scores})
        score_frame.to_csv(args.output/'validation_scores.csv',index=False,float_format='%.17g',lineterminator='\n')
        report['validation_scores_sha256'] = hashlib.sha256((args.output/'validation_scores.csv').read_bytes()).hexdigest()
        (args.output/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        analysis, examples = error_summary(validation,x_val,all_scores[selected],
                                          primary_point(report['models'][selected],baseline['primary_false_positive_target'])['threshold'])
        (args.output/'error_summary.json').write_text(json.dumps(analysis,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        examples.to_csv(args.output/'error_examples.csv',index=False)
        timing = {'scope':'warmed prediction calls only; excludes features, thresholding, I/O, network, and model loading',
            'hardware':{'processor':platform.processor(),'logical_cpus':os.cpu_count(),
                        'os':platform.system()+' '+platform.release(),'machine':platform.machine()},
            'versions':report['versions'],'config':config['latency'],'seed':config['seed'],
            'threadpools':[{'api':p['internal_api'],'threads':p['num_threads'],'version':p['version']} for p in threadpool_info()],
            'models':benchmark(models,kinds,inputs,config['latency'],config['seed'])}
        (args.output/'latency.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
    print('Recommended for next stage:',selected)
    print('Saved metrics, validation error analysis, and prediction timings. No final-test rows read.')


if __name__ == '__main__':
    main()
