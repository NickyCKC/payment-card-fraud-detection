"""Fixed unweighted/weighted XGBoost candidates on the preserved expanding windows."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import development_experiment as engine
from scripts import report_forest_leaf_experiment as reference_audit

base, temporal = engine.base, engine.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/regularized_boosting.json'
OUTPUT = ROOT / 'reports/regularized-boosting'


def load_inputs():
    import xgboost
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0 or xgboost.__version__ != protocol['xgboost_version']:
        raise ValueError('Unexpected delay or XGBoost version')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets differ from preserved benchmark')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    candidates = [{**candidate, 'params': protocol['model_params']} for candidate in protocol['candidates']]
    settings = {**settings, 'candidates': candidates}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': candidates, 'xgboost_version': xgboost.__version__,
        'reference_results_sha256': base.digest(source / 'results.json'),
        'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/regularized_boosting.json', 'scripts/run_regularized_boosting.py',
            'scripts/development_experiment.py', 'requirements-boosting.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def class_weight(labels, weighting):
    labels = np.asarray(labels)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('Training labels need both classes')
    if weighting == 'none':
        return 1.0
    if weighting == 'training_negative_positive_ratio':
        return float(np.sum(labels == 0) / np.sum(labels == 1))
    raise ValueError('Unknown class weighting rule')


def fit_candidate(candidate, matrix, labels, settings):
    import xgboost
    if candidate['kind'] != 'xgboost' or 'scale_pos_weight' in candidate['params']:
        raise ValueError('Class weights must be derived from training labels only')
    weight = class_weight(labels, candidate['weighting'])
    model = xgboost.XGBClassifier(**candidate['params'], scale_pos_weight=weight)
    started = time.perf_counter()
    with threadpool_limits(limits=4):
        model.fit(matrix, labels)  # Fixed tree budget; no evaluation rows or early stopping.
    elapsed = time.perf_counter() - started
    model.set_params(n_jobs=1)
    return model, {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
                   'scale_pos_weight_from_training': weight, 'fit_seconds_excluding_resampling': elapsed}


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
        import sys
        report = reference_audit.reconcile(args.output, experiment=sys.modules[__name__])
        reference_audit.export(report, prefix='regularized-boosting', title='Regularized XGBoost comparison',
            model_labels={'forest_leaf_5': 'Forest, leaf 5', 'xgb_unweighted': 'XGBoost, unweighted', 'xgb_balanced': 'XGBoost, balanced'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
