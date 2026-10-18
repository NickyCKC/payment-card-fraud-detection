"""Test random versus class-balanced training landmarks for the same RBF classifier."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import development_experiment as engine
from scripts import report_forest_leaf_experiment as reference_audit
from scripts.numeric_representation import PaymentPatternTransformer
from scripts.kernel_representation import LandmarkKernel

base, temporal = engine.base, engine.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/kernel_classifiers.json'
OUTPUT = ROOT / 'reports/kernel-classifiers'


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if (protocol['label_delay_days'] != 0 or protocol['representation'] !=
            'drop_Time_log1p_Amount_training_StandardScaler_RBF_Nystroem'):
        raise ValueError('Unexpected representation or delay')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets differ from preserved benchmark')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    settings = {**settings, 'candidates': protocol['candidates'], 'kernel_params': protocol['kernel_params'],
        'classifier_params': protocol['classifier_params']}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': settings['candidates'],
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/kernel_classifiers.json', 'scripts/run_kernel_classifiers.py', 'scripts/kernel_representation.py',
            'scripts/numeric_representation.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def fit_candidate(candidate, matrix, labels, settings):
    if candidate['kind'] != 'nystroem_logistic':
        raise ValueError('Unknown kernel classifier')
    classifier = LogisticRegression(**settings['classifier_params'])
    kernel = LandmarkKernel(selection=candidate['selection'], **settings['kernel_params'])
    model = Pipeline([('pattern', PaymentPatternTransformer()), ('scale', StandardScaler()),
        ('kernel', kernel), ('classifier', classifier)])
    started = time.perf_counter()
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        model.fit(matrix, labels)
    metadata = {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_excluding_resampling': time.perf_counter() - started,
        'iterations': [int(x) for x in classifier.n_iter_], 'warnings': [str(m.message) for m in messages],
        'input_features': 30, 'pattern_features': 29, 'landmark_features': len(kernel.training_landmark_indices_),
        'landmark_genuine': int(kernel.landmark_class_counts_[0]), 'landmark_frauds': int(kernel.landmark_class_counts_[1]),
        'training_landmark_indices_sha256': hashlib.sha256(kernel.training_landmark_indices_.astype('<i8').tobytes()).hexdigest(),
        'training_scaler_mean_scale_sha256': hashlib.sha256(model.named_steps['scale'].mean_.astype('<f8').tobytes() +
            model.named_steps['scale'].scale_.astype('<f8').tobytes()).hexdigest()}
    return model, metadata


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
        reference_audit.export(report, prefix='kernel-classifiers', title='RBF kernel landmark comparison',
            model_labels={'forest_leaf_5': 'Forest, leaf 5', 'kernel_random': 'Random landmarks', 'kernel_balanced': 'Balanced landmarks'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
