"""Freeze fixed multi-seed forest/CatBoost score blends and independently audit their outcomes."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import report_forest_leaf_experiment as audit
from scripts.select_original_card_solution import verify_bound_sources
from scripts.report_temporal_common_benchmark import audit_operating_points

base, temporal = audit.base, audit.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/seed_catboost_blend.json'
OUTPUT = ROOT / 'reports/seed-catboost-blend'


def combine(forest42, forest7, forest19, catboost, rule):
    arrays = [np.asarray(a, dtype=np.float64) for a in [forest42, forest7, forest19, catboost]]
    if any(a.ndim != 1 or a.shape != arrays[0].shape or not len(a) or
            not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) for a in arrays):
        raise ValueError('Require aligned finite probability-score vectors in [0,1]')
    forest, cat = np.stack(arrays[:3]), arrays[3]
    if rule == 'forest_only':
        return arrays[0].copy()
    if rule == 'single_blend':
        aggregate = arrays[0]
    elif rule == 'minimum':
        aggregate = np.min(forest, axis=0)
    elif rule == 'median':
        aggregate = np.median(forest, axis=0)
    elif rule == 'mean':
        aggregate = np.mean(forest, axis=0)
    else:
        raise ValueError('Unknown fixed seed aggregation')
    return .75 * aggregate + .25 * cat


def load_inputs(output):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    expected = [
        {'run': 'reports/forest-time-views', 'model': 'forest_time_cycle'},
        {'run': 'reports/forest-seed-stability', 'model': 'forest_seed_7'},
        {'run': 'reports/forest-seed-stability', 'model': 'forest_seed_19'},
        {'run': 'reports/external-recipe-transfer', 'model': 'preda_catboost'}]
    if (config['rules'] != ['forest_only', 'single_blend', 'minimum', 'median', 'mean'] or
            config['sources'] != expected or config['false_positive_target'] != .001 or config['label_delay_days'] != 0):
        raise ValueError('Unexpected seed/CatBoost protocol')
    if output.resolve() in [(ROOT / source['run']).resolve() for source in expected]:
        raise ValueError('Do not overwrite source experiments')
    _, _, frame, _, windows, current = temporal.load_inputs()
    reports, bindings = [], []
    for source in expected:
        directory = ROOT / source['run']
        result = json.loads((directory / 'results.json').read_text(encoding='utf-8'))
        frozen = json.loads((directory / 'freeze.json').read_text(encoding='utf-8'))
        if not result.get('complete') or result['freeze_sha256'] != base.digest(directory / 'freeze.json'):
            raise ValueError('Incomplete or changed source')
        base.require_identity(result['identity']['temporal_identity'], current)
        base.require_identity(frozen['identity'], result['identity'])
        verify_bound_sources(result['identity'])
        for window in windows:
            name = source['model']
            if base.digest(directory / window / f'{name}.json') != frozen['windows'][window]['checkpoint_hashes'][name]:
                raise ValueError('Frozen source checkpoint changed')
            base.checked_checkpoint(directory / window, name, temporal.checkpoint_identity(result['identity'], window))
        reports.append(result)
        bindings.append({'results_sha256': base.digest(directory / 'results.json'),
            'freeze_sha256': base.digest(directory / 'freeze.json')})
    identity = {'config': config, 'temporal_identity': current, 'source_bindings': bindings,
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/seed_catboost_blend.json', 'scripts/blend_seed_catboost.py',
            'scripts/select_original_card_solution.py', 'scripts/report_forest_leaf_experiment.py',
            'scripts/report_temporal_common_benchmark.py']}}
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
        points = {}
        for rule in config['rules']:
            scores = combine(*vectors, rule)
            point = base.validation_points(y, scores, [config['false_positive_target']])[0]
            audit_operating_points(y, scores, [point])
            points[rule] = point
        chosen = min(points, key=lambda rule: (-points[rule]['recall'], points[rule]['fp'], config['rules'].index(rule)))
        frozen['windows'][window] = {'validation': points, 'validation_selected_rule': chosen}
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output / 'freeze.json', frozen)
    print('All fifteen validation thresholds and three rule selections frozen; evaluation combinations not computed.', flush=True)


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
            scores = combine(*vectors, rule)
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
        points = {}
        for rule in config['rules']:
            val_scores = combine(*val_vectors, rule)
            points[rule] = base.validation_points(val_y, val_scores, [config['false_positive_target']])[0]
            if points[rule] != frozen['windows'][window]['validation'][rule]:
                raise ValueError('Validation decision changed')
            expected = combine(*eval_vectors, rule)
            saved = result['windows'][window]['rules'][rule]
            scores = audit.checked_vector(output / window, rule, 'evaluation', parts['evaluation'], eval_y, saved['scores_sha256'])
            np.testing.assert_array_equal(scores, expected)
            measured = base.apply_frozen_points(eval_y, scores, [points[rule]])[0]
            if measured != saved['evaluation']:
                raise ValueError('Replay counts changed')
            audit_operating_points(val_y, val_scores, [points[rule]])
            audit_operating_points(eval_y, scores, [measured])
            checked += 2
        chosen = min(points, key=lambda rule: (-points[rule]['recall'], points[rule]['fp'], config['rules'].index(rule)))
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
    result['verification'] = {'source_vectors_checked': 24, 'combined_evaluation_vectors_checked': 15,
        'operating_points_independently_checked': checked, 'new_classifier_fits': 0,
        'new_base_model_predictions': 0, 'original_final_evaluator_invoked': False}
    base.write_json(ROOT / 'docs/seed-catboost-blend-results.json', result)
    print(json.dumps(result['verification']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate, 'report': report}[args.phase](args.output)


if __name__ == '__main__':
    main()
