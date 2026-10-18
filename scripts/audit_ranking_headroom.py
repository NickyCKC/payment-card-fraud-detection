"""Hindsight ranking diagnostics; never exports an eligible operating policy."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json

import numpy as np

from scripts import report_forest_leaf_experiment as audit
from scripts import report_temporal_common_benchmark as temporal_audit
from scripts import run_forest_leaf_experiment as leaf
from scripts import run_regularized_boosting as regular
from scripts import run_flexible_boosting as flexible
from scripts import run_pattern_classifiers as pattern
from scripts import run_forest_time_views as time_views

base, temporal = audit.base, audit.temporal
ROOT = base.ROOT
TARGET = .001


def empirical_ceiling(labels, scores, target):
    """Best TP then fewest FP among complete score-tie groups under an FPR ceiling."""
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if (y.ndim != 1 or s.shape != y.shape or not len(y) or
            not np.isin(y, [0, 1]).all() or not np.isfinite(s).all() or
            len(np.unique(y)) != 2 or not np.isfinite(target) or not 0 <= target <= 1):
        raise ValueError('Require finite aligned scores, both binary classes, and a valid ceiling')
    order = np.argsort(-s, kind='stable')
    ordered_y, ordered_s = y[order], s[order]
    ends = np.r_[np.flatnonzero(ordered_s[:-1] != ordered_s[1:]), len(y) - 1]
    tp = np.r_[0, np.cumsum(ordered_y)[ends]].astype(int)
    fp = np.r_[0, np.cumsum(1 - ordered_y)[ends]].astype(int)
    feasible = np.flatnonzero(fp / np.sum(y == 0) <= target)
    best = min(feasible, key=lambda i: (-tp[i], fp[i], i))
    threshold = None if best == 0 else float(ordered_s[ends[best - 1]])
    return base.add_f1(base.measurements(y, s, threshold))


def summarize(points):
    counts = {k: sum(p[k] for p in points) for k in ['tp', 'fp', 'fn', 'tn']}
    tp, fp, fn, tn = (counts[k] for k in ['tp', 'fp', 'fn', 'tn'])
    return {**counts, 'recall': tp / (tp + fn), 'false_positive_rate': fp / (fp + tn),
            'periods_above_ceiling': sum(p['false_positive_rate'] > TARGET for p in points)}


def run():
    _, _, frame, _, windows, _ = temporal.load_inputs()
    sources = [(temporal, temporal_audit.reconcile(temporal.OUTPUT))]
    for runner in [leaf, regular, flexible, pattern, time_views]:
        print(f'Auditing {runner.OUTPUT.name}', flush=True)
        sources.append((runner, audit.reconcile(runner.OUTPUT, experiment=runner)))
    result = {'scope': 'Retrospective ranking diagnostic on explored data; zero label delay',
        'warning': 'Uses evaluation labels. Thresholds are ineligible and must not be deployed.',
        'false_positive_ceiling': TARGET, 'source_results_sha256': {}, 'models': {}}
    checked = 0
    for runner, report in sources:
        source = runner.OUTPUT
        result['source_results_sha256'][source.name] = base.digest(source / 'results.json')
        # Reference models appear in several combined reports; use each original source once.
        names = list(json.loads((source / 'results.json').read_text(encoding='utf-8'))['summary']['models'])
        for name in names:
            if name in result['models']:
                raise ValueError('Duplicate original model source')
            rows = {}
            for window, parts in windows.items():
                saved = report['windows'][window]['models'][name]
                labels = frame.Class.to_numpy()[parts['evaluation']]
                scores = audit.checked_vector(source / window, name, 'evaluation', parts['evaluation'],
                    labels, saved['evaluation_scores_sha256'])
                ceiling = empirical_ceiling(labels, scores, TARGET)
                independent = base.select_threshold(labels, scores, TARGET)
                if any(ceiling[k] != independent[k] for k in ['tp', 'fp', 'fn', 'tn']):
                    raise ValueError('Independent ROC enumeration disagrees with ranking ceiling')
                temporal_audit.audit_operating_points(labels, scores, [ceiling])
                original = temporal.primary(saved['evaluation'], TARGET)
                rows[window] = {'frozen_validation_policy': original, 'hindsight_ceiling': ceiling,
                    'extra_catch_possible_if_frozen_policy_is_feasible':
                        ceiling['tp'] - original['tp'] if original['false_positive_rate'] <= TARGET else None}
                checked += 1
            frozen = summarize([v['frozen_validation_policy'] for v in rows.values()])
            hindsight = summarize([v['hindsight_ceiling'] for v in rows.values()])
            result['models'][name] = {'windows': rows, 'frozen_validation_policy': frozen,
                'hindsight_ceiling': hindsight, 'eligible_in_every_observed_period': frozen['periods_above_ceiling'] == 0}
    result['verification'] = {'evaluation_vectors_audited': checked,
        'independent_ROC_and_confusion_checks': checked, 'new_fits': 0, 'new_predictions': 0,
        'original_final_evaluator_invoked': False}
    result['source_code_sha256'] = base.digest(ROOT / 'scripts/audit_ranking_headroom.py')
    base.write_json(ROOT / 'docs/ranking-headroom-results.json', result)
    print(json.dumps(result['verification']))
    for name, model in result['models'].items():
        print(name, json.dumps({k: model[k] for k in ['frozen_validation_policy', 'hindsight_ceiling']}))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
