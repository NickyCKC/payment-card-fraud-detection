"""Audit exact label conflicts and training-only nearest class patterns, without model changes."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import report_forest_leaf_experiment as source_audit

base, temporal = source_audit.base, source_audit.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/feature_pattern_audit.json'
OUTPUT = ROOT / 'reports/feature-pattern-audit'


def exact_groups(frame, columns):
    if not columns or 'Class' in columns or not set(columns) <= set(base.FEATURES):
        raise ValueError('Exact grouping requires features only')
    grouped = frame.groupby(columns, sort=False, dropna=False)
    stats = grouped.Class.agg(['size', 'nunique', 'sum'])
    conflicts = stats[stats['nunique'] > 1]
    return {'unique_patterns': len(stats), 'duplicate_patterns': int((stats['size'] > 1).sum()),
        'duplicate_rows_beyond_first': int(len(frame) - len(stats)),
        'conflicting_patterns': len(conflicts), 'conflicting_transactions': int(conflicts['size'].sum()),
        'frauds_in_conflicts': int(conflicts['sum'].sum())}, grouped.ngroup().to_numpy()


def nearest_classes(train_x, train_y, queries, threads):
    train_x, train_y, queries = np.asarray(train_x), np.asarray(train_y), np.asarray(queries)
    if (set(np.unique(train_y)) != {0, 1} or len(train_x) != len(train_y) or
            train_x.ndim != 2 or queries.ndim != 2 or train_x.shape[1] != queries.shape[1] or
            not np.isfinite(train_x).all() or not np.isfinite(queries).all()):
        raise ValueError('Invalid training/query arrays')
    scaler = StandardScaler().fit(train_x)  # Queries and their outcomes never fit the transform.
    train_z, query_z = scaler.transform(train_x), scaler.transform(queries)
    result = {}
    with threadpool_limits(limits=threads):
        for value, name in [(0, 'genuine'), (1, 'fraud')]:
            positions = np.flatnonzero(train_y == value)
            neighbors = NearestNeighbors(n_neighbors=1, algorithm='brute', metric='euclidean', n_jobs=1)
            neighbors.fit(train_z[positions])
            distance, index = neighbors.kneighbors(query_z)
            result[name] = {'distance': distance[:, 0], 'training_position': positions[index[:, 0]]}
    return scaler, result


def distance_summary(positive_distance, negative_distance, tolerance):
    positive_distance, negative_distance = np.asarray(positive_distance), np.asarray(negative_distance)
    if (positive_distance.ndim != 1 or negative_distance.ndim != 1 or len(positive_distance) != len(negative_distance)
            or not np.isfinite(positive_distance).all() or not np.isfinite(negative_distance).all()
            or (positive_distance < 0).any() or (negative_distance < 0).any() or tolerance < 0):
        raise ValueError('Distance vectors are not aligned')
    ratio = np.divide(positive_distance, negative_distance, out=np.full(len(positive_distance), np.nan),
                      where=negative_distance > tolerance)
    finite_ratio = ratio[np.isfinite(ratio)]
    difference = positive_distance - negative_distance
    return {'frauds': len(positive_distance),
        'closer_to_training_fraud': int(np.sum(difference < -tolerance)),
        'closer_to_training_genuine': int(np.sum(difference > tolerance)),
        'distance_ties': int(np.sum(np.abs(difference) <= tolerance)),
        'median_distance_to_training_fraud': float(np.median(positive_distance)) if len(positive_distance) else None,
        'median_distance_to_training_genuine': float(np.median(negative_distance)) if len(negative_distance) else None,
        'median_fraud_to_genuine_distance_ratio': float(np.median(finite_ratio)) if len(finite_ratio) else None}


def run(source, output):
    if source.resolve() == output.resolve():
        raise ValueError('Audit cannot overwrite the source experiment')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    reviewed = source_audit.reconcile(source)
    _, _, frame, matrix, windows, identity = temporal.load_inputs()
    base.require_identity(identity, reviewed['identity']['reference_identity'])
    if config['primary_false_positive_target'] != identity['window_protocol']['primary_false_positive_target']:
        raise ValueError('Unexpected reference operating point')
    columns = [column for column in base.FEATURES if column not in config['exclude_from_distance']]
    if config['exclude_from_distance'] != ['Time'] or config['distance'] != 'euclidean_after_training_standard_scaler':
        raise ValueError('Unexpected diagnostic representation')
    all_stats, _ = exact_groups(frame, base.FEATURES)
    pattern_stats, codes = exact_groups(frame, columns)
    result = {'scope': 'Descriptive audit on explored data; no fitted fraud classifier or threshold changes',
        'config': config, 'features_for_distance': columns, 'source_identity': reviewed['identity'],
        'source_results_sha256': base.digest(source / 'results.json'),
        'source_freeze_sha256': reviewed['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'scripts/audit_feature_patterns.py', 'configs/feature_pattern_audit.json',
            'scripts/report_forest_leaf_experiment.py']},
        'exact_patterns': {'all_30_inputs': all_stats, 'without_time': pattern_stats}, 'windows': {}}
    column_positions = [base.FEATURES.index(column) for column in columns]
    cases, pooled = [], {'caught': {'positive': [], 'negative': []}, 'missed': {'positive': [], 'negative': []}}
    for window, parts in windows.items():
        train, evaluation = parts['train'], parts['evaluation']
        train_y = frame.Class.to_numpy()[train]
        labels = frame.Class.to_numpy()[evaluation]
        name = config['reference_model']
        model = reviewed['windows'][window]['models'][name]
        threshold = temporal.primary(model['validation'], config['primary_false_positive_target'])['threshold']
        path = source / window / f'{name}-evaluation.npz'
        if base.digest(path) != model['evaluation_scores_sha256']:
            raise ValueError('Reference scores changed')
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['indices'], evaluation)
            np.testing.assert_array_equal(saved['labels'], labels)
            scores = saved['scores'].copy()
        fraud = labels == 1
        query_indices = evaluation[fraud]
        flagged = scores[fraud] >= threshold
        scaler, distances = nearest_classes(matrix[train][:, column_positions], train_y,
                                             matrix[query_indices][:, column_positions], config['threads'])
        positive, negative = distances['fraud']['distance'], distances['genuine']['distance']
        summary = {}
        train_fraud_codes = codes[train[train_y == 1]]
        train_genuine_codes = codes[train[train_y == 0]]
        for cohort, mask in [('caught', flagged), ('missed', ~flagged)]:
            summary[cohort] = {**distance_summary(positive[mask], negative[mask], config['distance_tie_tolerance']),
                'exact_fraud_pattern_in_training': int(np.isin(codes[query_indices[mask]], train_fraud_codes).sum()),
                'exact_genuine_pattern_in_training': int(np.isin(codes[query_indices[mask]], train_genuine_codes).sum())}
            pooled[cohort]['positive'].append(positive[mask])
            pooled[cohort]['negative'].append(negative[mask])
        result['windows'][window] = {'train_rows': len(train), 'training_frauds': int(train_y.sum()),
            'scaler_fit_row_indices_sha256': identity['splits'][window]['train']['row_indices_sha256'],
            'scaler_mean_scale_sha256': hashlib.sha256(scaler.mean_.astype('<f8').tobytes() + scaler.scale_.astype('<f8').tobytes()).hexdigest(),
            'cohorts': summary}
        primary = temporal.primary(model['evaluation'], config['primary_false_positive_target'])
        if summary['caught']['frauds'] != primary['tp'] or summary['missed']['frauds'] != primary['fn']:
            raise ValueError('Fraud cohorts disagree with reference')
        cases.append(pd.DataFrame({'window': window, 'source_row_index': query_indices, 'reference_flagged': flagged,
            'score': scores[fraud], 'threshold': threshold, 'nearest_training_fraud_distance': positive,
            'nearest_training_genuine_distance': negative,
            'nearest_training_fraud_row_index': train[distances['fraud']['training_position']],
            'nearest_training_genuine_row_index': train[distances['genuine']['training_position']]}))
    result['pooled'] = {cohort: distance_summary(np.concatenate(values['positive']), np.concatenate(values['negative']),
                        config['distance_tie_tolerance']) for cohort, values in pooled.items()}
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(cases, ignore_index=True).to_csv(output / 'fraud_neighbors.csv', index=False, float_format='%.17g')
    result['local_cases'] = {'rows': sum(record['frauds'] for record in result['pooled'].values()),
                            'sha256': base.digest(output / 'fraud_neighbors.csv'), 'ignored': True}
    if base.digest(source / 'results.json') != result['source_results_sha256'] or base.digest(source / 'freeze.json') != result['source_freeze_sha256']:
        raise ValueError('Reference metadata changed during audit')
    base.write_json(output / 'results.json', result)
    base.write_json(ROOT / 'docs/feature-pattern-audit-results.json', result)
    print(json.dumps({'exact_patterns': result['exact_patterns'], 'pooled': result['pooled']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/forest-leaf-experiment')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.source, args.output)


if __name__ == '__main__':
    main()
