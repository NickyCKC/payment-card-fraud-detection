"""Compare genuine-only validation threshold policies using preserved score vectors."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom

from scripts import report_forest_leaf_experiment as source_audit
from scripts.report_temporal_common_benchmark import audit_operating_points

base, temporal = source_audit.base, source_audit.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/genuine_score_calibration.json'
OUTPUT = ROOT / 'reports/genuine-score-calibration'


def guarded_allowance(n, alpha, delta):
    """Maximum K with P[Binomial(n,alpha)<=K] <= delta; descending boundary is index K."""
    if n <= 0 or not 0 < alpha < 1 or not 0 < delta < 1:
        raise ValueError('Invalid calibration size or probability')
    if binom.cdf(0, n, alpha) > delta:
        raise ValueError('Not enough genuine calibration examples for this order-statistic margin')
    low, high = 0, n - 1
    while low < high:
        middle = (low + high + 1) // 2
        if binom.cdf(middle, n, alpha) <= delta:
            low = middle
        else:
            high = middle - 1
    return low


def calibrate(negative_scores, alpha, policy, delta):
    scores = np.asarray(negative_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError('Invalid genuine calibration scores')
    if policy == 'empirical_budget':
        allowed = math.floor(alpha * len(scores))
    elif policy == 'np_guarded':
        allowed = guarded_allowance(len(scores), alpha, delta)
    else:
        raise ValueError('Unknown calibration policy')
    boundary = float(np.sort(scores)[::-1][allowed])
    # Float64 successor preserves the project's >= semantics while implementing > boundary,
    # even when boundary=0 or source probabilities were stored as float32.
    threshold = float(np.nextafter(boundary, np.inf))
    return {'threshold': threshold, 'negative_boundary_score': boundary, 'calibration_genuine': len(scores),
        'allowed_genuine_exceedances': allowed,
        'actual_genuine_exceedances': int(np.sum(scores >= threshold)),
        'nominal_iid_violation_bound': float(binom.cdf(allowed, len(scores), alpha)) if policy == 'np_guarded' else None}


def load_inputs(source):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    reference = source_audit.reconcile(source)
    _, _, frame, _, windows, temporal_identity = temporal.load_inputs()
    base.require_identity(reference['identity']['reference_identity'], temporal_identity)
    if config['false_positive_target'] != temporal_identity['window_protocol']['primary_false_positive_target'] or config['label_delay_days'] != 0:
        raise ValueError('Unexpected target or delay')
    identity = {'config': config, 'reference_identity': reference['identity'],
        'source_results_sha256': base.digest(source / 'results.json'), 'source_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/genuine_score_calibration.json', 'scripts/calibrate_genuine_scores.py',
            'scripts/report_forest_leaf_experiment.py']}}
    return config, reference, frame, windows, identity


def load_vector(source, window, model, partition, indices, labels, expected_hash):
    suffix = '.npz' if partition == 'validation' else '-evaluation.npz'
    path = source / window / f'{model}{suffix}'
    if base.digest(path) != expected_hash:
        raise ValueError('Source score vector changed')
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['indices'], indices)
        np.testing.assert_array_equal(saved['labels'], labels)
        return saved['scores'].astype(np.float64)


def freeze(source, output):
    if source.resolve() == output.resolve():
        raise ValueError('Do not overwrite source experiment')
    config, reference, frame, windows, identity = load_inputs(source)
    if (output / 'freeze.json').exists():
        raise ValueError('Calibration already frozen; use evaluate or a separate output')
    result = {'identity': identity, 'windows': {}}
    for window, parts in windows.items():
        model = reference['windows'][window]['models'][config['reference_model']]
        y = frame.Class.to_numpy()[parts['validation']]
        scores = load_vector(source, window, config['reference_model'], 'validation', parts['validation'], y,
                             model['fitted_artifact_hashes']['.npz'])
        result['windows'][window] = {'original_primary': {
            'threshold': temporal.primary(model['validation'], config['false_positive_target'])['threshold']}}
        for policy in config['policies']:
            chosen = calibrate(scores[y == 0], config['false_positive_target'], policy, config['nominal_violation_probability'])
            point = base.add_f1(base.measurements(y, scores, chosen['threshold']))
            if point['false_positive_rate'] > config['false_positive_target']:
                raise ValueError('Calibration violates its declared empirical budget')
            result['windows'][window][policy] = {**chosen, 'validation': point}
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output / 'freeze.json', result)
    print('All genuine-only thresholds frozen; evaluation scores not used in calibration.', flush=True)


def evaluate(source, output):
    config, reference, frame, windows, identity = load_inputs(source)
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    if (output / 'evaluation-started.json').exists():
        raise ValueError('Policy replay already started; retain its results')
    base.write_json(output / 'evaluation-started.json', {'freeze_sha256': base.digest(output / 'freeze.json')})
    result = {'identity': identity, 'freeze_sha256': base.digest(output / 'freeze.json'),
        'scope': 'Retrospective development replay on already observed scores; no new models or untouched test',
        'warning': 'Nominal NP bounds require a fixed independently trained score function and iid class-0 calibration; no temporal guarantee claimed',
        'windows': {}}
    for window, parts in windows.items():
        model = reference['windows'][window]['models'][config['reference_model']]
        y = frame.Class.to_numpy()[parts['evaluation']]
        scores = load_vector(source, window, config['reference_model'], 'evaluation', parts['evaluation'], y,
                             model['evaluation_scores_sha256'])
        outcomes = {}
        for policy, saved in frozen['windows'][window].items():
            point = {**base.add_f1(base.measurements(y, scores, saved['threshold'])),
                     'target_false_positive_rate': config['false_positive_target']}
            audit_operating_points(y, scores, [point])
            outcomes[policy] = {'frozen': saved, 'evaluation': point}
        original = temporal.primary(model['evaluation'], config['false_positive_target'])
        if any(outcomes['original_primary']['evaluation'][key] != original[key] for key in ['tp', 'fp', 'fn', 'tn']):
            raise ValueError('Saved original operating point disagrees')
        result['windows'][window] = outcomes
        base.write_json(output / 'results.json', result)
    summary = {}
    for policy in ['original_primary', *config['policies']]:
        points = [record[policy]['evaluation'] for record in result['windows'].values()]
        counts = {key: sum(point[key] for point in points) for key in ['tp', 'fp', 'fn', 'tn']}
        tp, fp, fn, tn = (counts[key] for key in ['tp', 'fp', 'fn', 'tn'])
        summary[policy] = {'counts': counts, 'recall': tp / (tp + fn), 'precision': tp / (tp + fp) if tp + fp else None,
            'f1': 2 * tp / (2 * tp + fp + fn), 'false_positive_rate': fp / (fp + tn),
            'window_fpr_breaches': sum(point['false_positive_rate'] > config['false_positive_target'] for point in points)}
    result['summary'] = summary
    result['verification'] = {'new_classifier_fits': 0, 'new_model_predictions': 0, 'frozen_policy_operating_points_checked': 9,
        'source_vectors_checked': 6, 'original_service_unchanged': True}
    result['complete'] = True
    if base.digest(source / 'results.json') != identity['source_results_sha256'] or base.digest(source / 'freeze.json') != identity['source_freeze_sha256']:
        raise ValueError('Source experiment changed during policy replay')
    base.write_json(output / 'results.json', result)
    base.write_json(ROOT / 'docs/genuine-score-calibration-results.json', result)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate'])
    parser.add_argument('--source', type=Path, default=ROOT / 'reports/forest-leaf-experiment')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.phase](args.source, args.output)


if __name__ == '__main__':
    main()
