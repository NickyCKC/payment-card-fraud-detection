"""Compare fixed extra-randomized trees with the preserved daily-phase forest."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from scripts import run_forest_time_views as prior
from scripts import run_forest_feature_coverage as coverage
from scripts import report_forest_leaf_experiment as reporter
from scripts.time_representation import TimeViewTransformer

engine, base, temporal = prior.engine, prior.base, prior.temporal
reference_audit = coverage.TimeReferenceAudit
ROOT = base.ROOT
CONFIG = ROOT / 'configs/extra_trees.json'
OUTPUT = ROOT / 'reports/extra-trees'


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['leaf_sizes'] != [1, 5] or protocol['label_delay_days'] != 0 or protocol['bootstrap'] is not False:
        raise ValueError('Unexpected extra-tree intervention')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets changed')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    original = next(c for c in reference['identity']['candidate_settings'] if c['name'] == protocol['reference_model'])
    if (original['params']['min_samples_leaf'] != 5 or original['time_view'] != 'cycle' or
            original['params'].get('max_features', 'sqrt') != 'sqrt'):
        raise ValueError('Expected the daily-phase leaf-5 reference')
    candidates = candidate_settings(protocol, original)
    settings = {**settings, 'candidates': candidates}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': candidates,
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in ['configs/extra_trees.json',
            'scripts/run_extra_trees.py', 'scripts/time_representation.py',
            'scripts/run_forest_feature_coverage.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def candidate_settings(protocol, original):
    if (original['time_view'] != 'cycle' or original['period_seconds'] != 86400 or
            original['params']['min_samples_leaf'] != 5 or original['smote']):
        raise ValueError('Expected the original daily-phase weighted forest')
    candidates = []
    for leaf in protocol['leaf_sizes']:
        candidate = copy.deepcopy(original)
        candidate.update(name=f'extra_trees_leaf_{leaf}', kind='extra_trees')
        candidate['params'].update(bootstrap=False, min_samples_leaf=leaf)
        candidates.append(candidate)
    return candidates


def fit_candidate(candidate, matrix, labels, settings):
    model = Pipeline([('time_view', TimeViewTransformer(candidate['time_view'], candidate['period_seconds'])),
        ('classifier', ExtraTreesClassifier(**candidate['params']))])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(matrix, labels)
    elapsed = time.perf_counter() - started
    model.named_steps['classifier'].set_params(n_jobs=1)
    return model, {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_including_time_features': elapsed, 'classifier': 'ExtraTreesClassifier',
        'feature_count': 31, 'bootstrap': False, 'resampling': 'none'}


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
        result = reporter.reconcile(args.output, experiment=sys.modules[__name__])
        reporter.export(result, prefix='extra-trees', title='Extra-randomized trees with daily-phase inputs',
            model_labels={'forest_time_cycle': 'Reference', 'extra_trees_leaf_1': 'Extra Trees leaf 1', 'extra_trees_leaf_5': 'Extra Trees leaf 5'})
        base.write_json(ROOT / 'docs/extra-trees-results.json', result)
        print(json.dumps(result['verification']))
        print(json.dumps(result['summary']['models']))


if __name__ == '__main__':
    main()
