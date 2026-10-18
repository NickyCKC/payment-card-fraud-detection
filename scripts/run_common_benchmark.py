"""Shared chronological original-data benchmark; separate fit and evaluation gates."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.run_baselines import ROOT, measurements, select_threshold
from scripts.compare_models import benchmark

CONFIG = ROOT / 'configs/common_benchmark.json'
DATA = ROOT / 'data/external/creditcard.csv'
OUTPUT = ROOT / 'reports/common-benchmark'
FEATURES = ['Time', *[f'V{i}' for i in range(1, 29)], 'Amount']
BOUND_FILES = ['scripts/run_common_benchmark.py', 'scripts/run_baselines.py',
               'scripts/compare_models.py', 'configs/common_benchmark.json']


def digest(path):
    value = Path(path).read_bytes()
    if Path(path).suffix in {'.py', '.json'}:
        value = value.replace(b'\r\n', b'\n')
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def chronological_indices(times, fractions):
    """Stable order, assigning a boundary's entire timestamp group to the next block."""
    times = np.asarray(times)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError('Expected finite one-dimensional timestamps')
    if len(fractions) != 2 or not 0 < fractions[0] < fractions[1] < 1:
        raise ValueError('Expected two increasing internal split fractions')
    order = np.argsort(times, kind='stable')
    sorted_times = times[order]
    cuts = [int(np.searchsorted(sorted_times, sorted_times[int(len(times) * f)], side='left'))
            for f in fractions]
    if not 0 < cuts[0] < cuts[1] < len(times):
        raise ValueError('Timestamp groups leave an empty partition')
    return dict(zip(['train', 'validation', 'evaluation'], np.split(order, cuts)))


def feature_matrix(frame):
    if list(frame.columns) != [*FEATURES, 'Class']:
        raise ValueError('Unexpected dataset schema or column order')
    values = frame[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not set(frame['Class'].unique()) <= {0, 1}:
        raise ValueError('Nonfinite features or nonbinary labels')
    return np.ascontiguousarray(values)


def read_data(config):
    if digest(DATA) != config['data_sha256']:
        raise ValueError('Dataset fingerprint mismatch')
    frame = pd.read_csv(DATA)
    matrix = feature_matrix(frame)
    splits = chronological_indices(frame['Time'].to_numpy(), config['split_fractions'])
    manifest = {}
    for name, indices in splits.items():
        manifest[name] = {'rows': len(indices), 'time_min': float(frame['Time'].iloc[indices].min()),
                          'time_max': float(frame['Time'].iloc[indices].max()),
                          'row_indices_sha256': hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()}
    return frame, matrix, splits, manifest


def identity(config, manifest):
    return {'config': config, 'splits': manifest, 'features': FEATURES,
            'source_hashes': {name: digest(ROOT / name) for name in BOUND_FILES},
            'versions': {'python': platform.python_version(), **{name: importlib.metadata.version(name)
                for name in ['numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'joblib', 'scipy', 'threadpoolctl']}}}


def require_identity(saved, current):
    if saved != current:
        raise ValueError('Benchmark inputs, source, dependencies, or configuration changed')


def quality(labels, scores):
    return {'rows': len(labels), 'frauds': int(np.sum(labels)), 'genuine': int(np.sum(labels == 0)),
            'average_precision': float(average_precision_score(labels, scores)),
            'roc_auc': float(roc_auc_score(labels, scores))}


def add_f1(point):
    return {**point, 'f1': 2 * point['tp'] / (2 * point['tp'] + point['fp'] + point['fn'])}


def validation_points(labels, scores, targets):
    return [add_f1(select_threshold(labels, scores, target)) for target in targets]


def apply_frozen_points(labels, scores, points):
    return [{**add_f1(measurements(labels, scores, point['threshold'])),
             'target_false_positive_rate': point['target_false_positive_rate']}
            for point in points]


def fit_candidate(candidate, matrix, labels, config):
    rows_before = len(labels)
    if candidate['smote']:
        # Only the caller's training arrays reach the sampler; no scaler is fitted.
        matrix, labels = SMOTE(**config['smote']).fit_resample(matrix, labels)
    constructor = HistGradientBoostingClassifier if candidate['kind'] == 'gradient_boosting' else RandomForestClassifier
    model = constructor(**candidate['params'])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        model.fit(matrix, labels)
    elapsed = time.perf_counter() - started
    if isinstance(model, RandomForestClassifier):
        model.n_jobs = 1  # Same scoring concurrency for every candidate, including validation.
    return model, {'rows_before': rows_before, 'rows_after': len(labels),
                   'frauds_after': int(np.sum(labels)), 'fit_seconds_excluding_resampling': elapsed}


def checked_checkpoint(output, name, current):
    path = output / f'{name}.json'
    if not path.exists():
        return None
    checkpoint = json.loads(path.read_text(encoding='utf-8'))
    require_identity(checkpoint['identity'], current)
    for suffix, expected in checkpoint['artifact_hashes'].items():
        if digest(output / f'{name}{suffix}') != expected:
            raise ValueError(f'Checkpoint artifact changed: {name}{suffix}')
    return checkpoint


def fit(output):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    frame, matrix, splits, manifest = read_data(config)
    current = identity(config, manifest)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'freeze.json').exists():
        raise ValueError('Already frozen; use evaluate or a separate new output directory')
    train, val = splits['train'], splits['validation']
    # Evaluation labels are deliberately not summarized or supplied to fitting/selection.
    y_train = frame['Class'].to_numpy()[train]
    y_val = frame['Class'].to_numpy()[val]
    checkpoints = {}
    for candidate in config['candidates']:
        name = candidate['name']
        saved = checked_checkpoint(output, name, current)
        if saved is not None:
            print(f'{name}: verified checkpoint, skipping fit', flush=True)
            checkpoints[name] = saved
            continue
        print(f'{name}: fitting training rows only', flush=True)
        model, training = fit_candidate(candidate, matrix[train], y_train, config)
        with threadpool_limits(limits=1):
            scores = model.predict_proba(matrix[val])[:, 1]
        joblib.dump(model, output / f'{name}.joblib')
        np.savez_compressed(output / f'{name}.npz', indices=val, labels=y_val, scores=scores)
        with threadpool_limits(limits=1):
            np.testing.assert_array_equal(joblib.load(output / f'{name}.joblib').predict_proba(matrix[val])[:, 1], scores)
        saved = {'identity': current, 'candidate': candidate, 'training': training,
                 'validation': {**quality(y_val, scores), 'operating_points':
                     validation_points(y_val, scores, config['false_positive_targets'])},
                 'artifact_hashes': {suffix: digest(output / f'{name}{suffix}') for suffix in ['.joblib', '.npz']}}
        write_json(output / f'{name}.json', saved)
        checkpoints[name] = saved
        print(name, json.dumps(saved['validation']), flush=True)
    target = config['primary_false_positive_target']
    def rank(name):
        point = next(p for p in checkpoints[name]['validation']['operating_points'] if p['target_false_positive_rate'] == target)
        return (-point['recall'], point['fp'])
    freeze = {'identity': current, 'validation_recommendation': min(checkpoints, key=rank),
              'checkpoint_hashes': {name: digest(output / f'{name}.json') for name in checkpoints}}
    write_json(output / 'freeze.json', freeze)
    print('Frozen all validation thresholds. Evaluation has not been scored.', flush=True)


def evaluate(output):
    freeze_path = output / 'freeze.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    frame, matrix, splits, manifest = read_data(config)
    require_identity(freeze['identity'], identity(config, manifest))
    if (output / 'evaluation-started.json').exists():
        raise ValueError('Evaluation already started; inspect existing artifacts rather than retuning/rerunning')
    checkpoints = {}
    for candidate in config['candidates']:
        name = candidate['name']
        if digest(output / f'{name}.json') != freeze['checkpoint_hashes'][name]:
            raise ValueError('Frozen checkpoint metadata changed')
        checkpoints[name] = checked_checkpoint(output, name, freeze['identity'])
    write_json(output / 'evaluation-started.json', {'freeze_sha256': digest(freeze_path)})
    indices = splits['evaluation']
    labels = frame['Class'].to_numpy()[indices]
    models, kinds, inputs = {}, {}, {}
    result = {'scope': 'Previously explored public data; chronological development benchmark, no label delay; no v1 promotion',
              'freeze_sha256': digest(freeze_path), 'identity': freeze['identity'],
              'validation_recommendation': freeze['validation_recommendation'], 'models': {}}
    for candidate in config['candidates']:
        name = candidate['name']
        model = joblib.load(output / f'{name}.joblib')
        with threadpool_limits(limits=1):
            scores = model.predict_proba(matrix[indices])[:, 1]
        np.savez_compressed(output / f'{name}-evaluation.npz', indices=indices, labels=labels, scores=scores)
        result['models'][name] = {'training': checkpoints[name]['training'],
            'validation': checkpoints[name]['validation'],
            'evaluation': {**quality(labels, scores), 'operating_points': apply_frozen_points(labels, scores,
                checkpoints[name]['validation']['operating_points'])},
            'evaluation_scores_sha256': digest(output / f'{name}-evaluation.npz')}
        models[name], kinds[name], inputs[name] = model, candidate['kind'], matrix[indices]
        print(name, json.dumps(result['models'][name]['evaluation']), flush=True)
        write_json(output / 'results.json', result)
    with threadpool_limits(limits=1):
        result['latency'] = {'scope': 'Warmed model predict_proba only; excludes loading, features, thresholding, network and API',
            'hardware': {'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                         'platform': platform.platform()}, 'config': config['latency'],
            'models': benchmark(models, kinds, inputs, config['latency'], config['seed'])}
    result['complete'] = True
    write_json(output / 'results.json', result)
    print('Evaluation and model-only timing complete; frozen v1 unchanged.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'fit': fit, 'evaluate': evaluate}[args.phase](args.output)


if __name__ == '__main__':
    main()
