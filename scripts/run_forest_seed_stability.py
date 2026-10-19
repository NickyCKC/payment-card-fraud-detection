"""Fixed-seed robustness and a validation-frozen equal-weight forest score mean."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from scripts import run_forest_time_views as prior
from scripts import run_forest_feature_coverage as coverage
from scripts import report_forest_leaf_experiment as reporter
from scripts.report_temporal_common_benchmark import audit_operating_points

engine, base, temporal = prior.engine, prior.base, prior.temporal
reference_audit = coverage.TimeReferenceAudit
ROOT = base.ROOT
CONFIG = ROOT / 'configs/forest_seed_stability.json'
OUTPUT = ROOT / 'reports/forest-seed-stability'


def equal_mean(vectors):
    arrays = [np.asarray(v, dtype=np.float64) for v in vectors]
    if (len(arrays) != 3 or arrays[0].ndim != 1 or not len(arrays[0]) or
            any(a.shape != arrays[0].shape or not np.isfinite(a).all() or
                np.any((a < 0) | (a > 1)) for a in arrays)):
        raise ValueError('Require exactly three aligned finite score vectors in [0,1]')
    return np.mean(np.stack(arrays), axis=0)


def candidates(protocol, reference):
    if (protocol['reference_seed'] != 42 or protocol['additional_seeds'] != [7, 19] or
            protocol['mean_member_order'] != ['forest_time_cycle', 'forest_seed_7', 'forest_seed_19'] or
            protocol['mean_name'] != 'forest_seed_mean'):
        raise ValueError('Unexpected fixed seed/mean protocol')
    original = next(c for c in reference['identity']['candidate_settings'] if c['name'] == protocol['reference_model'])
    if (original['kind'] != 'random_forest' or original['time_view'] != 'cycle' or original['smote'] or
            original['params']['random_state'] != 42 or original['params']['min_samples_leaf'] != 5 or
            original['params'].get('max_features', 'sqrt') != 'sqrt'):
        raise ValueError('Expected the preserved seed-42 daily-phase forest')
    result = []
    for seed in protocol['additional_seeds']:
        candidate = copy.deepcopy(original)
        candidate['name'] = f'forest_seed_{seed}'
        candidate['params']['random_state'] = seed
        result.append(candidate)
    return result


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0:
        raise ValueError('Expected zero label delay')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets changed')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    settings = {**settings, 'candidates': candidates(protocol, reference)}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': settings['candidates'],
        'reference_results_sha256': base.digest(source / 'results.json'), 'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/forest_seed_stability.json', 'scripts/run_forest_seed_stability.py',
            'scripts/run_forest_feature_coverage.py', 'scripts/run_forest_time_views.py',
            'scripts/time_representation.py', 'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def member_scores(output, protocol, window, partition, indices, labels):
    vectors, fingerprints = [], {}
    source = ROOT / protocol['reference_run']
    reference = json.loads((source / 'results.json').read_text(encoding='utf-8'))
    new_results = (json.loads((output / 'results.json').read_text(encoding='utf-8'))
                   if partition == 'evaluation' else None)
    for name in protocol['mean_member_order']:
        directory = source if name == protocol['reference_model'] else output
        if name == protocol['reference_model']:
            record = reference['windows'][window]['models'][name]
            expected = (record['fitted_artifact_hashes']['.npz'] if partition == 'validation'
                        else record['evaluation_scores_sha256'])
        elif partition == 'validation':
            record = json.loads((directory / window / f'{name}.json').read_text(encoding='utf-8'))
            expected = record['artifact_hashes']['.npz']
        else:
            expected = new_results['windows'][window]['models'][name]['evaluation_scores_sha256']
        vectors.append(reporter.checked_vector(directory / window, name, partition, indices, labels, expected))
        fingerprints[name] = expected
    return equal_mean(vectors), fingerprints


def checked_freezes(output, identity):
    fitted = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    averaged = json.loads((output / 'mean-freeze.json').read_text(encoding='utf-8'))
    base.require_identity(fitted['identity'], identity)
    base.require_identity(averaged['identity'], identity)
    if averaged['individual_freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Individual model freeze changed')
    return averaged


def fit(output):
    # A completed individual freeze may be retained if interruption occurs before mean freezing.
    if not (output / 'freeze.json').exists():
        engine.fit(load_inputs, output, fit_candidate=prior.fit_candidate)
    protocol, settings, frame, _, windows, identity = load_inputs()
    fitted = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(fitted['identity'], identity)
    if (output / 'evaluation-started.json').exists() or (output / 'mean-freeze.json').exists():
        raise ValueError('Mean already frozen or evaluation started; preserve existing artifacts')
    averaged = {'identity': identity, 'individual_freeze_sha256': base.digest(output / 'freeze.json'), 'windows': {}}
    for window, parts in windows.items():
        # Verify every resumed checkpoint before using its validation scores.
        for candidate in settings['candidates']:
            name = candidate['name']
            if base.digest(output / window / f'{name}.json') != fitted['windows'][window]['checkpoint_hashes'][name]:
                raise ValueError('Checkpoint metadata changed')
            base.checked_checkpoint(output / window, name, temporal.checkpoint_identity(identity, window))
        labels = frame.Class.to_numpy()[parts['validation']]
        scores, hashes = member_scores(output, protocol, window, 'validation', parts['validation'], labels)
        averaged['windows'][window] = {'member_validation_sha256': hashes,
            'validation': engine.validation_outcome(labels, scores, protocol)}
    base.write_json(output / 'mean-freeze.json', averaged)
    print('All individual and equal-mean validation thresholds frozen before new later predictions.', flush=True)


def evaluate(output):
    inputs = load_inputs()
    protocol, _, frame, _, windows, identity = inputs
    averaged = checked_freezes(output, identity)
    # One verified input snapshot for the individual evaluation; no extra model selection.
    engine.evaluate(lambda: inputs, output)
    result = {'identity': identity, 'mean_freeze_sha256': base.digest(output / 'mean-freeze.json'),
        'individual_results_sha256': base.digest(output / 'results.json'), 'windows': {}}
    for window, parts in windows.items():
        labels = frame.Class.to_numpy()[parts['evaluation']]
        scores, hashes = member_scores(output, protocol, window, 'evaluation', parts['evaluation'], labels)
        path = output / window / 'forest_seed_mean-evaluation.npz'
        np.savez_compressed(path, indices=parts['evaluation'], labels=labels, scores=scores)
        outcome = engine.evaluation_outcome(labels, scores, averaged['windows'][window]['validation'])
        result['windows'][window] = {'evaluation': outcome, 'scores_sha256': base.digest(path),
            'member_evaluation_sha256': hashes}
    result['complete'] = True
    base.write_json(output / 'mean-results.json', result)
    print('Individual and fixed-mean evaluation complete; do not rerun evaluation.', flush=True)


def report(output):
    combined = reporter.reconcile(output, experiment=sys.modules[__name__])
    protocol, _, frame, _, windows, identity = load_inputs()
    averaged = checked_freezes(output, identity)
    result = json.loads((output / 'mean-results.json').read_text(encoding='utf-8'))
    base.require_identity(result['identity'], identity)
    if (not result.get('complete') or result['mean_freeze_sha256'] != base.digest(output / 'mean-freeze.json') or
            result['individual_results_sha256'] != base.digest(output / 'results.json')):
        raise ValueError('Incomplete mean or changed source freeze/results')
    point_checks = 0
    for window, parts in windows.items():
        saved = averaged['windows'][window]
        for partition in ['validation', 'evaluation']:
            labels = frame.Class.to_numpy()[parts[partition]]
            scores, hashes = member_scores(output, protocol, window, partition, parts[partition], labels)
            if partition == 'validation':
                measured = engine.validation_outcome(labels, scores, protocol)
                if hashes != saved['member_validation_sha256'] or measured != saved['validation']:
                    raise ValueError('Mean validation freeze disagrees with members')
            else:
                record = result['windows'][window]
                persisted = reporter.checked_vector(output / window, protocol['mean_name'], partition,
                    parts[partition], labels, record['scores_sha256'])
                np.testing.assert_array_equal(persisted, scores)
                measured = engine.evaluation_outcome(labels, scores, saved['validation'])
                if hashes != record['member_evaluation_sha256'] or measured != record['evaluation']:
                    raise ValueError('Mean later outcome disagrees with frozen rule')
            points = [*measured['operating_points'], *measured['recall_operating_points']]
            if partition == 'evaluation':
                points.append(measured['hindsight_full_recall_diagnostic'])
            audit_operating_points(labels, scores, points)
            point_checks += len(points)
        combined['windows'][window]['models'][protocol['mean_name']] = {
            'validation': saved['validation'], 'evaluation': result['windows'][window]['evaluation']}
        # Retrospective validation-only choice, reported explicitly rather than choosing a lucky evaluation seed.
        models = combined['windows'][window]['models']
        combined['windows'][window]['validation_recommendation'] = min(models, key=lambda name: (
            -temporal.primary(models[name]['validation'], protocol['primary_false_positive_target'])['recall'],
            temporal.primary(models[name]['validation'], protocol['primary_false_positive_target'])['fp']))
    combined['summary'] = temporal.summarize(combined['windows'], protocol['primary_false_positive_target'])
    combined['recall_target_summary'] = reporter.summarize_recall(combined['windows'],
        list(combined['summary']['models']), protocol['recall_targets'])
    combined['verification'].update(mean_validation_vectors_reconstructed=3, mean_evaluation_vectors_checked=3,
        mean_operating_points_independently_checked=point_checks,
        mean_thresholds_frozen_before_new_later_predictions=True)
    combined['mean_freeze_sha256'] = result['mean_freeze_sha256']
    base.write_json(ROOT / 'docs/forest-seed-stability-results.json', combined)
    print(json.dumps(combined['verification']), flush=True)
    print(json.dumps(combined['summary']['models']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'fit': fit, 'evaluate': evaluate, 'report': report}[args.phase](args.output)


if __name__ == '__main__':
    main()
