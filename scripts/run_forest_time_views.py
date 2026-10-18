"""Compare dropping elapsed time with a fixed daily phase in the same weighted forest."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from scripts import development_experiment as engine
from scripts import report_forest_leaf_experiment as reference_audit
from scripts.time_representation import TimeViewTransformer

base, temporal = engine.base, engine.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/forest_time_views.json'
OUTPUT = ROOT / 'reports/forest-time-views'


def candidates(protocol, reference):
    if protocol['time_views'] != ['drop', 'cycle'] or protocol['period_seconds'] != 86400:
        raise ValueError('Unexpected time representation intervention')
    original = next(c for c in reference['identity']['candidate_settings'] if c['name'] == protocol['reference_model'])
    if original['kind'] != 'random_forest' or original['smote'] or original['params']['min_samples_leaf'] != 5:
        raise ValueError('Expected the preserved leaf-5 weighted forest')
    result = []
    for view in protocol['time_views']:
        candidate = copy.deepcopy(original)
        candidate['name'] = f'forest_time_{view}'
        candidate['time_view'] = view
        candidate['period_seconds'] = protocol['period_seconds']
        result.append(candidate)
    return result


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0:
        raise ValueError('This comparison requires zero label delay')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Unexpected operating targets')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    settings = {**settings, 'candidates': candidates(protocol, reference)}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': settings['candidates'],
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/forest_time_views.json', 'scripts/run_forest_time_views.py',
            'scripts/time_representation.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def fit_candidate(candidate, matrix, labels, settings):
    model = Pipeline([('time_view', TimeViewTransformer(candidate['time_view'], candidate['period_seconds'])),
                      ('classifier', RandomForestClassifier(**candidate['params']))])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(matrix, labels)
    elapsed = time.perf_counter() - started
    model.named_steps['classifier'].n_jobs = 1
    return model, {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_excluding_resampling': elapsed, 'time_view': candidate['time_view'],
        'transformed_feature_count': 29 if candidate['time_view'] == 'drop' else 31}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.phase == 'fit':
        engine.fit(load_inputs, args.output, fit_candidate=fit_candidate)
    elif args.phase == 'evaluate':
        engine.evaluate(load_inputs, args.output)
    else:
        report = reference_audit.reconcile(args.output, experiment=sys.modules[__name__])
        reference_audit.export(report, prefix='forest-time-views', title='Weighted forest time representations',
            model_labels={'forest_leaf_5': 'Original elapsed time', 'forest_time_drop': 'No time', 'forest_time_cycle': '24-hour relative phase'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
