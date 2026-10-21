"""Freeze member-calibrated seed-blend votes and reconcile later decisions."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import report_forest_leaf_experiment as audit
from scripts import blend_seed_catboost as saved
from scripts.report_temporal_common_benchmark import audit_operating_points

base, temporal = audit.base, audit.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/seed_blend_votes.json'
OUTPUT = ROOT / 'reports/seed-blend-votes'


def combine(forest42, forest7, forest19, catboost, rule, *, member_thresholds):
    arrays = [np.asarray(a, dtype=np.float64) for a in [forest42, forest7, forest19, catboost]]
    saved.combine(*arrays, 'forest_only')  # Validate all aligned input probability vectors.
    if rule == 'forest_only':
        return arrays[0].copy()
    if rule not in ['majority', 'unanimous'] or len(member_thresholds) != 3:
        raise ValueError('Require a fixed voting rule and three member thresholds')
    if any(t is not None and (not np.isfinite(t) or not 0 <= t <= 1) for t in member_thresholds):
        raise ValueError('Require finite member probability cutoffs or None')
    members = [.75 * a + .25 * arrays[3] for a in arrays[:3]]
    return np.sum([np.zeros(len(arrays[0]), dtype=bool) if t is None else s >= t
        for s, t in zip(members, member_thresholds)], axis=0).astype(float)


def calibrate_members(y, vectors):
    return [base.validation_points(y, .75 * a + .25 * vectors[3], [.001])[0] for a in vectors[:3]]


def validation_point(y, vectors, rule, members):
    scores = combine(*vectors, rule, member_thresholds=[p['threshold'] for p in members])
    if rule == 'forest_only':
        point = base.validation_points(y, scores, [.001])[0]
    else:
        point = {**base.add_f1(base.measurements(y, scores, 2.0 if rule == 'majority' else 3.0)),
            'target_false_positive_rate': .001}
    audit_operating_points(y, scores, [point])
    return point


def select_rule(points, config):
    eligible = [n for n,p in points.items() if p['false_positive_rate'] <= config['false_positive_target']]
    if not eligible:
        raise ValueError('No validation-eligible policy')
    return min(eligible, key=lambda n: (-points[n]['recall'], points[n]['fp'], config['rules'].index(n)))


def load_inputs(output):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    prior_config, frame, windows, reports, prior_identity = saved.load_inputs(output)
    if (config['rules'] != ['forest_only', 'majority', 'unanimous'] or
            config['sources'] != prior_config['sources'] or config['false_positive_target'] != .001 or
            config['label_delay_days'] != 0):
        raise ValueError('Unexpected member-calibrated vote protocol')
    identity = {'config': config, 'source_context_identity': prior_identity,
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/seed_blend_votes.json', 'scripts/vote_seed_blends.py', 'scripts/blend_seed_catboost.py']}}
    return config, frame, windows, reports, identity


def source_scores(config, reports, frame, window, indices, partition):
    labels = frame.Class.to_numpy()[indices]
    vectors = []
    for source, report in zip(config['sources'], reports):
        saved = report['windows'][window]['models'][source['model']]
        expected = saved['fitted_artifact_hashes']['.npz'] if partition == 'validation' else saved['evaluation_scores_sha256']
        vectors.append(audit.checked_vector(ROOT / source['run'] / window, source['model'], partition,
            indices, labels, expected))
    return labels, vectors


def freeze(output):
    config, frame, windows, reports, identity = load_inputs(output)
    if (output / 'freeze.json').exists() or (output / 'evaluation-started.json').exists():
        raise ValueError('Combination already frozen or started; preserve existing results')
    frozen = {'identity': identity, 'windows': {}}
    for window, parts in windows.items():
        y, vectors = source_scores(config, reports, frame, window, parts['validation'], 'validation')
        members = calibrate_members(y, vectors)
        points = {rule: validation_point(y, vectors, rule, members) for rule in config['rules']}
        chosen = select_rule(points, config)
        frozen['windows'][window] = {'member_validation_points': members, 'validation': points, 'validation_selected_rule': chosen}
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output / 'freeze.json', frozen)
    print('All nine member thresholds, nine policy points and three selections frozen; evaluation combinations not computed.', flush=True)


def pooled(points, target):
    counts = {k: sum(p[k] for p in points) for k in ['tp', 'fp', 'fn', 'tn']}
    tp, fp, fn, tn = (counts[k] for k in ['tp', 'fp', 'fn', 'tn'])
    return {'counts': counts, 'recall': tp / (tp + fn), 'precision': tp / (tp + fp) if tp + fp else None,
        'f1': 2 * tp / (2 * tp + fp + fn), 'false_positive_rate': fp / (fp + tn),
        'period_fpr_breaches': sum(p['false_positive_rate'] > target for p in points)}


def evaluate(output):
    config, frame, windows, reports, identity = load_inputs(output)
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    # Exclusive creation prevents accidental repeated replay, including concurrent starts.
    with (output / 'evaluation-started.json').open('x', encoding='utf-8') as marker:
        json.dump({'freeze_sha256': base.digest(output / 'freeze.json')}, marker)
    result = {'identity': identity, 'freeze_sha256': base.digest(output / 'freeze.json'), 'windows': {}}
    for window, parts in windows.items():
        y, vectors = source_scores(config, reports, frame, window, parts['evaluation'], 'evaluation')
        outcomes = {}
        for rule in config['rules']:
            scores = combine(*vectors, rule, member_thresholds=[p['threshold'] for p in frozen['windows'][window]['member_validation_points']])
            point = base.apply_frozen_points(y, scores, [frozen['windows'][window]['validation'][rule]])[0]
            audit_operating_points(y, scores, [point])
            directory = output / window
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'{rule}-evaluation.npz'
            np.savez_compressed(path, indices=parts['evaluation'], labels=y, scores=scores)
            outcomes[rule] = {'evaluation': point, 'scores_sha256': base.digest(path)}
        selected = frozen['windows'][window]['validation_selected_rule']
        reference = temporal.primary(reports[0]['windows'][window]['models']['forest_time_cycle']['evaluation'], config['false_positive_target'])
        result['windows'][window] = {'rules': outcomes, 'validation_selected_rule': selected,
            'reference': reference, 'validation_selected_evaluation': outcomes[selected]['evaluation']}
        base.write_json(output / 'results.json', result)
    summary = {}
    for rule in [*config['rules'], 'validation_selected', 'reference']:
        points = [(row['rules'][rule]['evaluation'] if rule in config['rules'] else
                   row['validation_selected_evaluation'] if rule == 'validation_selected' else row['reference'])
                  for row in result['windows'].values()]
        summary[rule] = pooled(points, config['false_positive_target'])
    result.update(summary=summary, complete=True)
    base.write_json(output / 'results.json', result)
    print(json.dumps(summary), flush=True)


def report(output):
    config, frame, windows, reports, identity = load_inputs(output)
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    base.require_identity(result['identity'], identity)
    if not result.get('complete') or result['freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Incomplete replay or changed freeze')
    checked = 0
    for window, parts in windows.items():
        val_y, val_vectors = source_scores(config, reports, frame, window, parts['validation'], 'validation')
        eval_y, eval_vectors = source_scores(config, reports, frame, window, parts['evaluation'], 'evaluation')
        members = calibrate_members(val_y, val_vectors)
        if members != frozen['windows'][window]['member_validation_points']:
            raise ValueError('Member calibration changed')
        thresholds = [p['threshold'] for p in members]
        points = {}
        for rule in config['rules']:
            val_scores = combine(*val_vectors, rule, member_thresholds=thresholds)
            points[rule] = validation_point(val_y, val_vectors, rule, members)
            if points[rule] != frozen['windows'][window]['validation'][rule]:
                raise ValueError('Validation decision changed')
            expected = combine(*eval_vectors, rule, member_thresholds=thresholds)
            saved = result['windows'][window]['rules'][rule]
            scores = audit.checked_vector(output / window, rule, 'evaluation', parts['evaluation'], eval_y, saved['scores_sha256'])
            np.testing.assert_array_equal(scores, expected)
            measured = base.apply_frozen_points(eval_y, scores, [points[rule]])[0]
            if measured != saved['evaluation']:
                raise ValueError('Replay counts changed')
            audit_operating_points(val_y, val_scores, [points[rule]])
            audit_operating_points(eval_y, scores, [measured])
            checked += 2
        chosen = select_rule(points, config)
        row = result['windows'][window]
        if (chosen != frozen['windows'][window]['validation_selected_rule'] or chosen != row['validation_selected_rule'] or
                row['validation_selected_evaluation'] != row['rules'][chosen]['evaluation'] or
                row['reference'] != temporal.primary(reports[0]['windows'][window]['models']['forest_time_cycle']['evaluation'], config['false_positive_target'])):
            raise ValueError('Rule selection or reference changed')
    for rule, saved in result['summary'].items():
        points = [(row['rules'][rule]['evaluation'] if rule in config['rules'] else
                   row['validation_selected_evaluation'] if rule == 'validation_selected' else row['reference'])
                  for row in result['windows'].values()]
        if pooled(points, config['false_positive_target']) != saved:
            raise ValueError('Pooled replay summary changed')
    result['verification'] = {'source_vectors_checked': 24, 'combined_evaluation_vectors_checked': 9,
        'operating_points_independently_checked': checked, 'new_classifier_fits': 0,
        'new_base_model_predictions': 0, 'original_final_evaluator_invoked': False}
    base.write_json(ROOT / 'docs/seed-blend-votes-results.json', result)
    print(json.dumps(result['verification']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate, 'report': report}[args.phase](args.output)


if __name__ == '__main__':
    main()
