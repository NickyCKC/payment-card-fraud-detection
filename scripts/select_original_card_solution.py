"""Reconcile primary development policies on identical rows and record the recommendation."""
# SPDX-License-Identifier: GPL-3.0-only
import json

import numpy as np

from scripts import run_temporal_common_benchmark as temporal
from scripts.report_forest_leaf_experiment import checked_vector
from scripts.report_temporal_common_benchmark import audit_operating_points

base = temporal.base
ROOT = base.ROOT
TARGET = .001
STANDARD_RUNS = ['temporal-common-benchmark', 'forest-leaf-experiment', 'regularized-boosting',
    'flexible-boosting', 'pattern-classifiers', 'forest-time-views', 'kernel-classifiers',
    'forest-feature-coverage', 'forest-seed-stability']


def rank_candidates(candidates):
    eligible = [name for name, record in candidates.items() if record['period_fpr_breaches'] == 0]
    if not eligible:
        raise ValueError('No candidate meets the per-period false-positive ceiling')
    return sorted(eligible, key=lambda name: (-candidates[name]['counts']['tp'], candidates[name]['counts']['fp'], name))


def summarize(points):
    if len(points) != 3:
        raise ValueError('Require all three chronological periods')
    for p in points:
        if any(not isinstance(p[k], int) or p[k] < 0 for k in ['tp', 'fp', 'fn', 'tn']):
            raise ValueError('Invalid confusion counts')
        if not p['tp'] + p['fn'] or not p['fp'] + p['tn']:
            raise ValueError('Require both classes in each period')
        if p['false_positive_rate'] != p['fp'] / (p['fp'] + p['tn']):
            raise ValueError('FPR disagrees with genuine denominator')
    counts = {k: sum(p[k] for p in points) for k in ['tp', 'fp', 'fn', 'tn']}
    tp, fp, fn, tn = (counts[k] for k in ['tp', 'fp', 'fn', 'tn'])
    return {'counts': counts, 'recall': tp / (tp + fn), 'precision': tp / (tp + fp) if tp + fp else None,
        'f1': 2 * tp / (2 * tp + fp + fn), 'false_positive_rate': fp / (fp + tn),
        'period_fpr_breaches': sum(p['false_positive_rate'] > TARGET for p in points)}


def verify_bound_sources(value):
    if isinstance(value, dict):
        for name, fingerprint in value.get('source_hashes', {}).items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or base.digest(path) != fingerprint:
                raise ValueError(f'Bound implementation changed: {name}')
        for item in value.values():
            verify_bound_sources(item)
    elif isinstance(value, list):
        for item in value:
            verify_bound_sources(item)


def temporal_identity_of(identity):
    while 'window_protocol' not in identity:
        identity = identity.get('temporal_identity', identity.get('reference_identity'))
        if identity is None:
            raise ValueError('No chronological identity in source')
    return identity


def main():
    _, _, frame, _, windows, current = temporal.load_inputs()
    labels = frame.Class.to_numpy()
    vectors, records, fingerprints = {}, {}, {}

    def read(path):
        fingerprints[str(path.relative_to(ROOT))] = base.digest(path)
        return json.loads(path.read_text(encoding='utf-8'))

    def register(name, points, validations, provenance):
        if name in records:
            raise ValueError('Duplicate candidate')
        records[name] = {**summarize(list(points.values())), 'periods': points,
            'validation_points': validations, 'provenance': provenance}

    def check_point(y, scores, saved, validation=None):
        if validation is not None and saved['threshold'] != validation['threshold']:
            raise ValueError('Evaluation threshold differs from its validation freeze')
        measured = base.add_f1(base.measurements(y, scores, saved['threshold']))
        for key in ['threshold', 'tp', 'fp', 'fn', 'tn', 'recall', 'precision', 'false_positive_rate', 'f1']:
            if measured[key] != saved[key]:
                raise ValueError(f'Operating point disagrees: {key}')
        audit_operating_points(y, scores, [saved])
        return saved

    for run in STANDARD_RUNS:
        directory = ROOT / 'reports' / run
        result = read(directory / 'results.json')
        freeze = read(directory / 'freeze.json')
        if not result.get('complete') or result['freeze_sha256'] != base.digest(directory / 'freeze.json'):
            raise ValueError('Incomplete or changed source run')
        identity = result['identity']
        base.require_identity(temporal_identity_of(identity), current)
        base.require_identity(freeze['identity'], identity)
        verify_bound_sources(identity)
        for name in result['summary']['models']:
            points, validations = {}, {}
            for window, parts in windows.items():
                record = result['windows'][window]['models'][name]
                checkpoint_path = directory / window / f'{name}.json'
                checkpoint = read(checkpoint_path)
                if (base.digest(checkpoint_path) != freeze['windows'][window]['checkpoint_hashes'][name] or
                        record['checkpoint_sha256'] != base.digest(checkpoint_path)):
                    raise ValueError('Checkpoint freeze changed')
                base.checked_checkpoint(directory / window, name, temporal.checkpoint_identity(identity, window))
                if (record['fitted_artifact_hashes'] != checkpoint['artifact_hashes'] or
                        record['training'] != checkpoint['training']):
                    raise ValueError('Model/score artifacts disagree with the frozen checkpoint')
                for partition in ['validation', 'evaluation']:
                    y = labels[parts[partition]]
                    expected = (record['fitted_artifact_hashes']['.npz'] if partition == 'validation'
                                else record['evaluation_scores_sha256'])
                    scores = checked_vector(directory / window, name, partition, parts[partition], y, expected)
                    vectors[run, name, window, partition] = scores
                    point = temporal.primary(record[partition], TARGET)
                    check_point(y, scores, point, validations.get(window) if partition == 'evaluation' else None)
                    if partition == 'validation':
                        if point != base.validation_points(y, scores, [TARGET])[0] or point != temporal.primary(checkpoint['validation'], TARGET):
                            raise ValueError('Validation rule or checkpoint changed')
                        validations[window] = point
                    else:
                        points[window] = point
            register(name, points, validations, {'run': run, 'model': name})

    run = 'forest-seed-stability'
    directory = ROOT / 'reports' / run
    mean = read(directory / 'mean-results.json')
    frozen = read(directory / 'mean-freeze.json')
    if (not mean.get('complete') or mean['mean_freeze_sha256'] != base.digest(directory / 'mean-freeze.json') or
            mean['individual_results_sha256'] != base.digest(directory / 'results.json') or
            frozen['individual_freeze_sha256'] != base.digest(directory / 'freeze.json')):
        raise ValueError('Mean sources changed')
    points, validations = {}, {}
    for window, parts in windows.items():
        for partition in ['validation', 'evaluation']:
            arrays = [vectors[source, name, window, partition] for source, name in [
                ('forest-time-views', 'forest_time_cycle'), (run, 'forest_seed_7'), (run, 'forest_seed_19')]]
            scores = np.mean(np.stack(arrays), axis=0)
            y = labels[parts[partition]]
            saved = frozen['windows'][window]['validation'] if partition == 'validation' else mean['windows'][window]['evaluation']
            point = temporal.primary(saved, TARGET)
            check_point(y, scores, point, validations.get(window) if partition == 'evaluation' else None)
            if partition == 'validation':
                if point != base.validation_points(y, scores, [TARGET])[0]:
                    raise ValueError('Mean threshold changed')
                validations[window] = point
            else:
                points[window] = point
    register('forest_seed_mean', points, validations, {'run': run, 'rule': 'equal mean of seeds 42,7,19'})

    for run, rules in [('score-combination', ['mean', 'maximum']),
                       ('genuine-score-calibration', ['empirical_budget', 'np_guarded'])]:
        directory = ROOT / 'reports' / run
        result, freeze = read(directory / 'results.json'), read(directory / 'freeze.json')
        if not result.get('complete') or result['freeze_sha256'] != base.digest(directory / 'freeze.json'):
            raise ValueError('Incomplete or changed policy replay')
        verify_bound_sources(result['identity'])
        base.require_identity(temporal_identity_of(result['identity']), current)
        base.require_identity(result['identity'], freeze['identity'])
        for rule in rules:
            points, validations = {}, {}
            for window, parts in windows.items():
                for partition in ['validation', 'evaluation']:
                    y = labels[parts[partition]]
                    if run == 'score-combination':
                        left = vectors['forest-time-views', 'forest_time_cycle', window, partition]
                        right = vectors['regularized-boosting', 'xgb_balanced', window, partition]
                        scores = (left.astype(float) + right.astype(float)) / 2 if rule == 'mean' else np.maximum(left, right)
                        val = freeze['windows'][window]['validation'][rule]
                        point = val if partition == 'validation' else result['windows'][window]['rules'][rule]['evaluation']
                    else:
                        scores = vectors['forest-leaf-experiment', 'forest_leaf_5', window, partition]
                        val = freeze['windows'][window][rule]['validation']
                        point = val if partition == 'validation' else result['windows'][window][rule]['evaluation']
                    check_point(y, scores, point, val if partition == 'evaluation' else None)
                    if partition == 'validation':
                        if point['false_positive_rate'] > TARGET:
                            raise ValueError('Policy calibration exceeds its validation budget')
                        validations[window] = point
                    else:
                        points[window] = point
            register(f'{run}:{rule}', points, validations, {'run': run, 'rule': rule})

    ranked = rank_candidates(records)
    selected = ranked[0]
    # Fail closed rather than silently exporting a different model if the reviewed evidence changes.
    if selected != 'forest_time_cycle':
        raise ValueError(f'Recommendation changed; review required before packaging: {selected}')
    output = {'scope': 'Selection on observed development outcomes; no fresh test or global-optimum claim',
        'criterion': 'Maximum fraud captured, then fewer false alarms; at most 0.1% FPR in every period',
        'false_positive_ceiling': TARGET, 'selected': selected, 'ranked_eligible': ranked,
        'candidates': records, 'input_files_sha256': fingerprints,
        'source_code_sha256': base.digest(ROOT / 'scripts/select_original_card_solution.py'),
        'verification': {'policies_compared': len(records), 'periods_per_policy': 3,
            'validation_and_evaluation_operating_points_checked': len(records) * 6,
            'new_fits': 0, 'new_predictions': 0, 'original_final_evaluator_invoked': False}}
    base.write_json(ROOT / 'docs/solution-selection-results.json', output)
    print(json.dumps({'selected': selected, 'verification': output['verification']}))


if __name__ == '__main__':
    main()
