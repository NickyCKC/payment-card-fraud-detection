"""Three expanding original-data windows, with all nine fits frozen before evaluation."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import run_common_benchmark as base

ROOT = base.ROOT
CONFIG = ROOT / 'configs/temporal_common_benchmark.json'
OUTPUT = ROOT / 'reports/temporal-common-benchmark'
BOUND_FILES = ['scripts/run_temporal_common_benchmark.py', 'configs/temporal_common_benchmark.json',
               'requirements-experiments.txt', 'requirements.txt']


def validate_protocol(config, settings):
    if config['label_delay_days'] != 0 or settings['label_delay_days'] != 0:
        raise ValueError('This experiment requires zero label delay')
    if (config['false_positive_targets'] != settings['false_positive_targets'] or
            config['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets must match the completed shared benchmark')
    windows = config['windows']
    if len(windows) != 3 or config['fit_budget'] != len(windows) * len(settings['candidates']):
        raise ValueError('Expected three windows with one fixed fit per candidate')
    names, previous_end, previous_train = set(), 0.0, 0.0
    for window in windows:
        train, val, end = [window[key] for key in ['train_end', 'validation_end', 'evaluation_end']]
        if not 0 < train < val < end <= 1 or train <= previous_train or val < previous_end:
            raise ValueError('Invalid expanding windows or overlapping evaluation fractions')
        name = window['name']
        if not name or not name.replace('_', '').isalnum() or name in names:
            raise ValueError('Invalid or duplicate window name')
        names.add(name)
        previous_end, previous_train = end, train


def window_indices(times, windows):
    """Quantile boundaries move left to preserve whole simultaneous groups."""
    times = np.asarray(times)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError('Expected nonempty finite timestamps')
    order = np.argsort(times, kind='stable')
    sorted_times = times[order]
    def boundary(fraction):
        if fraction == 1:
            return len(times)
        return int(np.searchsorted(sorted_times, sorted_times[int(len(times) * fraction)], side='left'))
    result, previous_end = {}, 0
    for window in windows:
        cuts = [boundary(window[key]) for key in ['train_end', 'validation_end', 'evaluation_end']]
        if not 0 < cuts[0] < cuts[1] < cuts[2] <= len(times) or cuts[1] < previous_end:
            raise ValueError('Empty partition or overlapping evaluation rows after timestamp grouping')
        result[window['name']] = {'train': order[:cuts[0]], 'validation': order[cuts[0]:cuts[1]],
                                  'evaluation': order[cuts[1]:cuts[2]]}
        previous_end = cuts[2]
    return result


def load_inputs():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    settings = json.loads((ROOT / config['base_config']).read_text(encoding='utf-8'))
    validate_protocol(config, settings)
    if base.digest(base.DATA) != settings['data_sha256']:
        raise ValueError('Original dataset fingerprint mismatch')
    frame = pd.read_csv(base.DATA)
    matrix = base.feature_matrix(frame)
    windows = window_indices(frame['Time'].to_numpy(), config['windows'])
    manifest = {}
    for name, parts in windows.items():
        manifest[name] = {}
        for part, indices in parts.items():
            manifest[name][part] = {'rows': len(indices),
                'time_min': float(frame['Time'].iloc[indices].min()),
                'time_max': float(frame['Time'].iloc[indices].max()),
                'row_indices_sha256': hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()}
    current = base.identity(settings, manifest)
    current['window_protocol'] = config
    current['source_hashes'].update({name: base.digest(ROOT / name) for name in BOUND_FILES})
    return config, settings, frame, matrix, windows, current


def checkpoint_identity(current, window):
    return {**current, 'checkpoint_window': window}


def primary(outcome, target):
    return next(point for point in outcome['operating_points'] if point['target_false_positive_rate'] == target)


def fit(output):
    config, settings, frame, matrix, windows, current = load_inputs()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'freeze.json').exists():
        raise ValueError('All fits already frozen; proceed to evaluate or use a new output directory')
    freeze = {'identity': current, 'windows': {}}
    for window, parts in windows.items():
        directory = output / window
        directory.mkdir(exist_ok=True)
        y_train = frame['Class'].to_numpy()[parts['train']]
        y_val = frame['Class'].to_numpy()[parts['validation']]
        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
            raise ValueError('Training and validation need both classes')
        records = {}
        for candidate in settings['candidates']:
            name = candidate['name']
            saved = base.checked_checkpoint(directory, name, checkpoint_identity(current, window))
            if saved is None:
                print(f'{window} {name}: fitting training rows only', flush=True)
                model, training = base.fit_candidate(candidate, matrix[parts['train']], y_train, settings)
                with threadpool_limits(limits=1):
                    scores = model.predict_proba(matrix[parts['validation']])[:, 1]
                joblib.dump(model, directory / f'{name}.joblib')
                np.savez_compressed(directory / f'{name}.npz', indices=parts['validation'], labels=y_val, scores=scores)
                with threadpool_limits(limits=1):
                    np.testing.assert_array_equal(joblib.load(directory / f'{name}.joblib').predict_proba(
                        matrix[parts['validation']])[:, 1], scores)
                saved = {'identity': checkpoint_identity(current, window), 'candidate': candidate,
                    'training': {**training, 'original_frauds': int(y_train.sum())},
                    'validation': {**base.quality(y_val, scores), 'operating_points':
                        base.validation_points(y_val, scores, config['false_positive_targets'])},
                    'artifact_hashes': {suffix: base.digest(directory / f'{name}{suffix}')
                                       for suffix in ['.joblib', '.npz']}}
                base.write_json(directory / f'{name}.json', saved)
            else:
                print(f'{window} {name}: verified completed checkpoint; skipping fit', flush=True)
            records[name] = saved
            point = primary(saved['validation'], config['primary_false_positive_target'])
            print(window, name, json.dumps({'validation_tp': point['tp'], 'validation_fp': point['fp'],
                                           'validation_frauds': saved['validation']['frauds']}), flush=True)
        selected = min(records, key=lambda name: (-primary(records[name]['validation'],
            config['primary_false_positive_target'])['recall'], primary(records[name]['validation'],
            config['primary_false_positive_target'])['fp']))
        freeze['windows'][window] = {'validation_recommendation': selected,
            'checkpoint_hashes': {name: base.digest(directory / f'{name}.json') for name in records}}
    base.write_json(output / 'freeze.json', freeze)
    print('All nine fitted models and validation thresholds frozen; no evaluation predictions made.', flush=True)


def summarize(windows, target):
    names = list(next(iter(windows.values()))['models'])
    summary = {'evaluation_windows': len(windows), 'models': {}}
    for name in names:
        outcomes = [window['models'][name]['evaluation'] for window in windows.values()]
        points = [primary(outcome, target) for outcome in outcomes]
        totals = {key: sum(point[key] for point in points) for key in ['tp', 'fp', 'fn', 'tn']}
        tp, fp, fn, tn = (totals[key] for key in ['tp', 'fp', 'fn', 'tn'])
        summary['models'][name] = {'counts': totals, 'pooled_precision': tp / (tp + fp) if tp + fp else None,
            'pooled_recall': tp / (tp + fn), 'pooled_f1': 2 * tp / (2 * tp + fp + fn),
            'pooled_false_positive_rate': fp / (fp + tn),
            'mean_window_average_precision': float(np.mean([outcome['average_precision'] for outcome in outcomes])),
            'recall_range': [min(p['recall'] for p in points), max(p['recall'] for p in points)],
            'primary_fpr_breaches': sum(p['false_positive_rate'] > target for p in points),
            'validation_selections': sum(w['validation_recommendation'] == name for w in windows.values())}
    summary['best_by_window'] = {}
    for window, record in windows.items():
        outcomes = {name: record['models'][name]['evaluation'] for name in names}
        result = {}
        for metric in ['recall', 'f1', 'average_precision']:
            values = {name: outcomes[name][metric] if metric == 'average_precision' else
                      primary(outcomes[name], target)[metric] for name in names}
            best = max(values.values())
            result[metric] = [name for name, value in values.items() if value == best]
        summary['best_by_window'][window] = result
    return summary


def evaluate(output):
    config, settings, frame, matrix, windows, current = load_inputs()
    freeze = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(freeze['identity'], current)
    if (output / 'evaluation-started.json').exists():
        raise ValueError('Evaluation already started; inspect preserved results instead of repeating')
    records = {}
    for window in windows:
        records[window] = {}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            if base.digest(directory / f'{name}.json') != freeze['windows'][window]['checkpoint_hashes'][name]:
                raise ValueError('Frozen checkpoint metadata changed')
            records[window][name] = base.checked_checkpoint(directory, name, checkpoint_identity(current, window))
    base.write_json(output / 'evaluation-started.json', {'freeze_sha256': base.digest(output / 'freeze.json')})
    result = {'identity': current, 'freeze_sha256': base.digest(output / 'freeze.json'),
        'scope': 'Previously explored original data; three expanding development windows; zero delay; no v1 promotion',
        'windows': {}}
    for window, parts in windows.items():
        labels = frame['Class'].to_numpy()[parts['evaluation']]
        result['windows'][window] = {'validation_recommendation': freeze['windows'][window]['validation_recommendation'],
                                    'models': {}}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            checkpoint = records[window][name]
            model = joblib.load(directory / f'{name}.joblib')
            with threadpool_limits(limits=1):
                scores = model.predict_proba(matrix[parts['evaluation']])[:, 1]
            np.savez_compressed(directory / f'{name}-evaluation.npz', indices=parts['evaluation'], labels=labels, scores=scores)
            outcome = {**base.quality(labels, scores), 'operating_points': base.apply_frozen_points(
                labels, scores, checkpoint['validation']['operating_points'])}
            result['windows'][window]['models'][name] = {'training': checkpoint['training'],
                'validation': checkpoint['validation'], 'evaluation': outcome,
                'checkpoint_sha256': base.digest(directory / f'{name}.json'),
                'fitted_artifact_hashes': checkpoint['artifact_hashes'],
                'evaluation_scores_sha256': base.digest(directory / f'{name}-evaluation.npz')}
            point = primary(outcome, config['primary_false_positive_target'])
            print(window, name, json.dumps({'frauds': outcome['frauds'], 'tp': point['tp'], 'fp': point['fp'],
                'f1': point['f1'], 'AP': outcome['average_precision'], 'fpr': point['false_positive_rate']}), flush=True)
            base.write_json(output / 'results.json', result)
    result['summary'] = summarize(result['windows'], config['primary_false_positive_target'])
    result['complete'] = True
    base.write_json(output / 'results.json', result)
    print('Three-window evaluation complete; original benchmark and frozen policy unchanged.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'fit': fit, 'evaluate': evaluate}[args.phase](args.output)


if __name__ == '__main__':
    main()
