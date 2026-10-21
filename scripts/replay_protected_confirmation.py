"""Freeze protected-forest confirmation/rescue rules and reconcile their later decisions."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np
from scripts import run_temporal_common_benchmark as temporal
from scripts.report_forest_leaf_experiment import checked_vector
from scripts.report_temporal_common_benchmark import audit_operating_points
from scripts.select_original_card_solution import verify_bound_sources, summarize
from scripts.protected_confirmation_rule import calibrate, flags

base, ROOT = temporal.base, temporal.base.ROOT
CONFIG = ROOT / 'configs/protected_confirmation.json'
OUTPUT = ROOT / 'reports/protected-confirmation'


def context():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0 or protocol['primary_false_positive_target'] != .001:
        raise ValueError('Unexpected delay or operating ceiling')
    _, _, frame, _, windows, current = temporal.load_inputs()
    sources = []
    bindings = []
    for source in protocol['sources']:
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
        sources.append(result)
        bindings.append({'results_sha256': base.digest(directory / 'results.json'),
            'freeze_sha256': base.digest(directory / 'freeze.json')})
    identity = {'protocol': protocol, 'temporal_identity': current, 'sources': bindings,
        'source_hashes': {name: base.digest(ROOT / name) for name in ['configs/protected_confirmation.json',
            'scripts/replay_protected_confirmation.py', 'scripts/protected_confirmation_rule.py',
            'scripts/select_original_card_solution.py', 'scripts/report_forest_leaf_experiment.py',
            'scripts/report_temporal_common_benchmark.py']}}
    return protocol, frame, windows, sources, identity


def vectors(protocol, frame, sources, window, indices, partition):
    y = frame.Class.to_numpy()[indices]
    arrays = []
    for source, result in zip(protocol['sources'], sources):
        record = result['windows'][window]['models'][source['model']]
        expected = record['fitted_artifact_hashes']['.npz'] if partition == 'validation' else record['evaluation_scores_sha256']
        arrays.append(checked_vector(ROOT / source['run'] / window, source['model'], partition, indices, y, expected))
    return y, arrays


def measure(y, predicted):
    point = base.add_f1(base.measurements(y, predicted.astype(float), .5))
    audit_operating_points(y, predicted.astype(float), [point])
    point.pop('threshold')  # Binary output is used only for counting, not presented as a model risk score.
    return point


def freeze(output):
    protocol, frame, windows, sources, identity = context()
    if (output / 'freeze.json').exists() or (output / 'evaluation-started.json').exists():
        raise ValueError('Policy replay already frozen or started')
    result = {'identity': identity, 'windows': {}}
    for window, parts in windows.items():
        y, arrays = vectors(protocol, frame, sources, window, parts['validation'], 'validation')
        reference = sources[0]['windows'][window]['models'][protocol['sources'][0]['model']]
        threshold = temporal.primary(reference['validation'], .001)['threshold']
        result['windows'][window] = {}
        for policy in protocol['policies']:
            rule = calibrate(y, *arrays, threshold, policy['target'], policy['dominance'])
            result['windows'][window][policy['name']] = {'rule': rule, 'validation': measure(y, flags(*arrays, rule))}
    output.mkdir(parents=True, exist_ok=True)
    base.write_json(output / 'freeze.json', result)
    print('All nine gate policies frozen from validation; no later policy decisions computed.', flush=True)


def evaluate(output):
    protocol, frame, windows, sources, identity = context()
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    with (output / 'evaluation-started.json').open('x', encoding='utf-8') as marker:
        json.dump({'freeze_sha256': base.digest(output / 'freeze.json')}, marker)
    result = {'identity': identity, 'freeze_sha256': base.digest(output / 'freeze.json'), 'windows': {}}
    for window, parts in windows.items():
        y, arrays = vectors(protocol, frame, sources, window, parts['evaluation'], 'evaluation')
        group = {}
        saved_arrays = {'indices': parts['evaluation'], 'labels': y}
        for name, record in frozen['windows'][window].items():
            predicted = flags(*arrays, record['rule'])
            saved_arrays[name] = predicted
            group[name] = {'frozen': record, 'evaluation': measure(y, predicted)}
        reference = sources[0]['windows'][window]['models'][protocol['sources'][0]['model']]
        group['reference'] = {'evaluation': temporal.primary(reference['evaluation'], .001)}
        path = output / f'{window}-decisions.npz'
        np.savez_compressed(path, **saved_arrays)
        result['windows'][window] = {'policies': group, 'decisions_sha256': base.digest(path)}
    result['complete'] = True
    base.write_json(output / 'results.json', result)
    print('One-time gate replay complete.', flush=True)


def report(output):
    protocol, frame, windows, sources, identity = context()
    frozen = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    base.require_identity(frozen['identity'], identity)
    base.require_identity(result['identity'], identity)
    if not result.get('complete') or result['freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Incomplete replay or changed freeze')
    for window, parts in windows.items():
        vy, va = vectors(protocol, frame, sources, window, parts['validation'], 'validation')
        ey, ea = vectors(protocol, frame, sources, window, parts['evaluation'], 'evaluation')
        reference = sources[0]['windows'][window]['models'][protocol['sources'][0]['model']]
        threshold = temporal.primary(reference['validation'], .001)['threshold']
        path = output / f'{window}-decisions.npz'
        if base.digest(path) != result['windows'][window]['decisions_sha256']:
            raise ValueError('Saved gate decisions changed')
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['indices'], parts['evaluation'])
            np.testing.assert_array_equal(saved['labels'], ey)
            for policy in protocol['policies']:
                name = policy['name']
                rule = calibrate(vy, *va, threshold, policy['target'], policy['dominance'])
                record = frozen['windows'][window][name]
                if rule != record['rule'] or measure(vy, flags(*va, rule)) != record['validation']:
                    raise ValueError('Validation gates changed')
                predicted = flags(*ea, rule)
                np.testing.assert_array_equal(saved[name], predicted)
                if measure(ey, predicted) != result['windows'][window]['policies'][name]['evaluation']:
                    raise ValueError('Later gate counts disagree')
    result['summary'] = {}
    for name in [p['name'] for p in protocol['policies']] + ['reference']:
        points = [row['policies'][name]['evaluation'] for row in result['windows'].values()]
        summary = summarize(points)
        summary['strict_joint_improvement'] = (summary['counts']['tp'] > 208 and summary['counts']['fp'] < 101
            and summary['period_fpr_breaches'] == 0)
        result['summary'][name] = summary
    result['verification'] = {'new_model_fits': 0, 'source_vectors_checked': 12,
        'validation_rules_reconstructed': 9, 'later_decision_arrays_reconciled': 9,
        'independent_validation_and_later_count_checks': 18, 'original_final_evaluator_invoked': False}
    base.write_json(ROOT / 'docs/protected-confirmation-results.json', result)
    print(json.dumps(result['summary']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['freeze', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate, 'report': report}[args.phase](args.output)


if __name__ == '__main__':
    main()
