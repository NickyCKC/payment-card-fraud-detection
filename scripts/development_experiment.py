"""Checkpointed expanding-window development fits with FPR and recall operating targets."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import math

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import run_temporal_common_benchmark as temporal

base = temporal.base


def recall_point(labels, scores, target):
    """Highest inclusive threshold achieving the requested empirical recall."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    if (labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores) or
            set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all() or
            not 0 < target <= 1):
        raise ValueError('Invalid binary labels, scores, or recall target')
    positives = np.sort(scores[labels == 1])[::-1]
    rank = max(1, math.ceil(target * len(positives) - 1e-12))
    threshold = float(positives[rank - 1])
    return {**base.add_f1(base.measurements(labels, scores, threshold)), 'target_recall': target}


def apply_recall_points(labels, scores, frozen):
    return [{**base.add_f1(base.measurements(labels, scores, point['threshold'])),
             'target_recall': point['target_recall']} for point in frozen]


def validation_outcome(labels, scores, protocol):
    return {**base.quality(labels, scores), 'operating_points': base.validation_points(
        labels, scores, protocol['false_positive_targets']),
        'recall_operating_points': [recall_point(labels, scores, target) for target in protocol['recall_targets']]}


def evaluation_outcome(labels, scores, validation):
    return {**base.quality(labels, scores),
        'operating_points': base.apply_frozen_points(labels, scores, validation['operating_points']),
        'recall_operating_points': apply_recall_points(labels, scores, validation['recall_operating_points']),
        'hindsight_full_recall_diagnostic': recall_point(labels, scores, 1.0)}


def fit(load_inputs, output, fit_candidate=base.fit_candidate):
    protocol, settings, frame, matrix, windows, identity = load_inputs()
    if protocol['fit_budget'] != len(windows) * len(settings['candidates']):
        raise ValueError('Fit budget differs from declared candidates and windows')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'freeze.json').exists():
        raise ValueError('Experiment already frozen; proceed to evaluation or use a new directory')
    freeze = {'identity': identity, 'windows': {}}
    for window, parts in windows.items():
        directory = output / window
        directory.mkdir(exist_ok=True)
        y_train = frame['Class'].to_numpy()[parts['train']]
        y_val = frame['Class'].to_numpy()[parts['validation']]
        records = {}
        for candidate in settings['candidates']:
            name = candidate['name']
            saved = base.checked_checkpoint(directory, name, temporal.checkpoint_identity(identity, window))
            if saved is None:
                print(window, name, 'fitting training rows only', flush=True)
                model, training = fit_candidate(candidate, matrix[parts['train']], y_train, settings)
                with threadpool_limits(limits=1):
                    scores = model.predict_proba(matrix[parts['validation']])[:, 1]
                joblib.dump(model, directory / f'{name}.joblib')
                np.savez_compressed(directory / f'{name}.npz', indices=parts['validation'], labels=y_val, scores=scores)
                with threadpool_limits(limits=1):
                    np.testing.assert_array_equal(joblib.load(directory / f'{name}.joblib').predict_proba(
                        matrix[parts['validation']])[:, 1], scores)
                saved = {'identity': temporal.checkpoint_identity(identity, window), 'candidate': candidate,
                    'training': {**training, 'original_frauds': int(y_train.sum())},
                    'validation': validation_outcome(y_val, scores, protocol),
                    'artifact_hashes': {suffix: base.digest(directory / f'{name}{suffix}')
                                       for suffix in ['.joblib', '.npz']}}
                base.write_json(directory / f'{name}.json', saved)
            else:
                print(window, name, 'verified checkpoint; skipping fit', flush=True)
            records[name] = saved
            point = temporal.primary(saved['validation'], protocol['primary_false_positive_target'])
            print(window, name, json.dumps({'validation_tp': point['tp'], 'validation_fp': point['fp'],
                'validation_frauds': saved['validation']['frauds']}), flush=True)
        selected = min(records, key=lambda name: (-temporal.primary(records[name]['validation'],
            protocol['primary_false_positive_target'])['recall'], temporal.primary(records[name]['validation'],
            protocol['primary_false_positive_target'])['fp']))
        freeze['windows'][window] = {'validation_recommendation': selected,
            'checkpoint_hashes': {name: base.digest(directory / f'{name}.json') for name in records}}
    # Recheck the current input/source identity before committing the all-model freeze.
    base.require_identity(identity, load_inputs()[-1])
    base.write_json(output / 'freeze.json', freeze)
    print('All declared fits and validation thresholds frozen; evaluation not predicted.', flush=True)


def evaluate(load_inputs, output):
    protocol, settings, frame, matrix, windows, identity = load_inputs()
    freeze = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(freeze['identity'], identity)
    if (output / 'evaluation-started.json').exists():
        raise ValueError('Evaluation already started; retain the original results')
    checkpoints = {}
    for window in windows:
        checkpoints[window] = {}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            if base.digest(directory / f'{name}.json') != freeze['windows'][window]['checkpoint_hashes'][name]:
                raise ValueError('Frozen checkpoint metadata changed')
            checkpoints[window][name] = base.checked_checkpoint(directory, name,
                temporal.checkpoint_identity(identity, window))
    base.write_json(output / 'evaluation-started.json', {'freeze_sha256': base.digest(output / 'freeze.json')})
    report = {'identity': identity, 'freeze_sha256': base.digest(output / 'freeze.json'),
              'scope': 'Previously explored original data; zero delay; development only; no v1 promotion', 'windows': {}}
    for window, parts in windows.items():
        labels = frame['Class'].to_numpy()[parts['evaluation']]
        report['windows'][window] = {'validation_recommendation': freeze['windows'][window]['validation_recommendation'], 'models': {}}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            checkpoint = checkpoints[window][name]
            model = joblib.load(directory / f'{name}.joblib')
            with threadpool_limits(limits=1):
                scores = model.predict_proba(matrix[parts['evaluation']])[:, 1]
            np.savez_compressed(directory / f'{name}-evaluation.npz', indices=parts['evaluation'], labels=labels, scores=scores)
            outcome = evaluation_outcome(labels, scores, checkpoint['validation'])
            report['windows'][window]['models'][name] = {'training': checkpoint['training'],
                'validation': checkpoint['validation'], 'evaluation': outcome,
                'checkpoint_sha256': base.digest(directory / f'{name}.json'),
                'fitted_artifact_hashes': checkpoint['artifact_hashes'],
                'evaluation_scores_sha256': base.digest(directory / f'{name}-evaluation.npz')}
            point = temporal.primary(outcome, protocol['primary_false_positive_target'])
            print(window, name, json.dumps({'tp': point['tp'], 'fp': point['fp'], 'f1': point['f1'],
                'AP': outcome['average_precision'], 'fpr': point['false_positive_rate']}), flush=True)
            base.write_json(output / 'results.json', report)
    report['summary'] = temporal.summarize(report['windows'], protocol['primary_false_positive_target'])
    report['complete'] = True
    base.write_json(output / 'results.json', report)
    print('Evaluation complete; hindsight full-recall figures are diagnostics, not chosen policies.', flush=True)
