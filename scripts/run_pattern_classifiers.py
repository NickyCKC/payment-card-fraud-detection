"""Linear/neural classifiers with training-only pattern preprocessing and class balancing."""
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import development_experiment as engine
from scripts import report_forest_leaf_experiment as reference_audit
from scripts.numeric_representation import PaymentPatternTransformer

base, temporal = engine.base, engine.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/pattern_classifiers.json'
OUTPUT = ROOT / 'reports/pattern-classifiers'


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0 or protocol['representation'] != 'drop_Time_log1p_Amount_training_StandardScaler':
        raise ValueError('Unexpected representation or delay')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets differ from preserved benchmark')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    settings = {**settings, 'candidates': protocol['candidates']}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': settings['candidates'],
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/pattern_classifiers.json', 'scripts/run_pattern_classifiers.py',
            'scripts/numeric_representation.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def balanced_weights(labels):
    labels = np.asarray(labels)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('Training labels need both classes')
    counts = np.bincount(labels.astype(int), minlength=2)
    return len(labels) / (2 * counts[labels.astype(int)])


def fit_candidate(candidate, matrix, labels, settings):
    if candidate['kind'] == 'logistic':
        classifier = LogisticRegression(**candidate['params'])
        fit_params = {}
    elif candidate['kind'] == 'mlp':
        params = {**candidate['params'], 'hidden_layer_sizes': tuple(candidate['params']['hidden_layer_sizes'])}
        classifier = MLPClassifier(**params)
        fit_params = {'classifier__sample_weight': balanced_weights(labels)}
    else:
        raise ValueError('Unknown classifier family')
    model = Pipeline([('pattern', PaymentPatternTransformer()), ('scale', StandardScaler()), ('classifier', classifier)])
    started = time.perf_counter()
    with threadpool_limits(limits=4), warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        model.fit(matrix, labels, **fit_params)
    elapsed = time.perf_counter() - started
    iteration = classifier.n_iter_
    iteration = int(iteration) if np.ndim(iteration) == 0 else [int(x) for x in iteration]
    metadata = {'rows_before': len(labels), 'rows_after': len(labels), 'frauds_after': int(np.sum(labels)),
        'fit_seconds_excluding_resampling': elapsed, 'iterations': iteration,
        'warnings': [str(message.message) for message in messages],
        'input_features': 30, 'pattern_features': 29,
        'training_class_weight_rule': 'balanced N/(2*class_count)',
        'training_scaler_mean_scale_sha256': hashlib.sha256(
            model.named_steps['scale'].mean_.astype('<f8').tobytes() + model.named_steps['scale'].scale_.astype('<f8').tobytes()).hexdigest()}
    if hasattr(classifier, 'loss_curve_'):
        metadata['training_loss_curve'] = [float(value) for value in classifier.loss_curve_]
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
        reference_audit.export(report, prefix='pattern-classifiers', title='Scaled payment-pattern classifiers',
            model_labels={'forest_leaf_5': 'Forest, leaf 5', 'pattern_logistic': 'Balanced logistic', 'pattern_mlp': 'Balanced neural network'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
