"""Test moment additions without source feature selection or removal of the strongest input view."""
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

from scripts import run_forest_time_views as prior
from scripts import run_forest_feature_coverage as coverage
from scripts import report_forest_leaf_experiment as reporter
from scripts.moment_features import MomentFeatures

engine, base, temporal = prior.engine, prior.base, prior.temporal
reference_audit = coverage.TimeReferenceAudit
ROOT = base.ROOT
CONFIG = ROOT / 'configs/forest_moments.json'
OUTPUT = ROOT / 'reports/forest-moments'


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['moment_modes'] != ['std', 'all'] or protocol['label_delay_days'] != 0:
        raise ValueError('Unexpected moment intervention')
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
    candidates = []
    for mode in protocol['moment_modes']:
        candidate = copy.deepcopy(original)
        candidate.update(name=f'forest_moments_{mode}', moment_mode=mode)
        candidates.append(candidate)
    settings = {**settings, 'candidates': candidates}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': candidates,
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in ['configs/forest_moments.json',
            'scripts/run_forest_moments.py', 'scripts/moment_features.py', 'scripts/time_representation.py',
            'scripts/run_forest_feature_coverage.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def fit_candidate(candidate, matrix, labels, settings):
    model = Pipeline([('features', MomentFeatures(candidate['moment_mode'])),
        ('classifier', RandomForestClassifier(**candidate['params']))])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(matrix, labels)
    elapsed = time.perf_counter() - started
    model.named_steps['classifier'].set_params(n_jobs=1)
    return model, {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_including_moment_features': elapsed, 'moment_mode': candidate['moment_mode'],
        'feature_count': 32 if candidate['moment_mode'] == 'std' else 34,
        'base_31_features_preserved': True, 'training_dtype': 'float64 inputs; classifier native conversion unchanged'}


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
        reporter.export(result, prefix='forest-moments', title='Moment-only additions to the daily-phase forest',
            model_labels={'forest_time_cycle': 'Reference', 'forest_moments_std': 'Add PCA std', 'forest_moments_all': 'Add three moments'})
        base.write_json(ROOT / 'docs/forest-moments-results.json', result)
        print(json.dumps(result['verification']))
        print(json.dumps(result['summary']['models']))


if __name__ == '__main__':
    main()
