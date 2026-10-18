"""Compare weighted forest leaf sizes 5 and 20 with the saved leaf-size-1 reference."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import json
from pathlib import Path

from scripts import development_experiment as engine
from scripts import report_temporal_common_benchmark as reference_audit

base, temporal = engine.base, engine.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/forest_leaf_experiment.json'
OUTPUT = ROOT / 'reports/forest-leaf-experiment'


def candidates(protocol, settings):
    if protocol['minimum_leaf_sizes'] != [5, 20] or protocol['label_delay_days'] != 0:
        raise ValueError('Unexpected leaf-size or delay intervention')
    reference = next(candidate for candidate in settings['candidates'] if candidate['name'] == protocol['reference_model'])
    if reference['kind'] != 'random_forest' or reference['smote'] or reference['params'].get('min_samples_leaf', 1) != 1:
        raise ValueError('Expected the unresampled leaf-size-1 weighted forest reference')
    result = []
    for leaf in protocol['minimum_leaf_sizes']:
        candidate = copy.deepcopy(reference)
        candidate['name'] = f'forest_leaf_{leaf}'
        candidate['params']['min_samples_leaf'] = leaf
        result.append(candidate)
    return result


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('False-positive targets must match the source benchmark')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    base.require_identity(reference['identity'], previous_identity)
    settings = {**settings, 'candidates': candidates(protocol, settings)}
    identity = {'reference_identity': previous_identity, 'protocol': protocol, 'candidate_settings': settings['candidates'],
        'reference_results_sha256': base.digest(source / 'results.json'),
        'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/forest_leaf_experiment.json', 'scripts/run_forest_leaf_experiment.py',
            'scripts/development_experiment.py', 'scripts/report_temporal_common_benchmark.py']}}
    return protocol, settings, frame, matrix, windows, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'fit': engine.fit, 'evaluate': engine.evaluate}[args.phase](load_inputs, args.output)


if __name__ == '__main__':
    main()
