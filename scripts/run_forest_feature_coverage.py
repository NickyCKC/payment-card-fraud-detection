"""Isolate larger split feature sets in the preserved daily-phase forest."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import json
import sys
from pathlib import Path

from scripts import run_forest_time_views as prior
from scripts import report_forest_leaf_experiment as reporter

engine, base, temporal = prior.engine, prior.base, prior.temporal
ROOT = base.ROOT
CONFIG = ROOT / 'configs/forest_feature_coverage.json'
OUTPUT = ROOT / 'reports/forest-feature-coverage'


class TimeReferenceAudit:
    @staticmethod
    def reconcile(directory):
        return reporter.reconcile(directory, experiment=prior)


reference_audit = TimeReferenceAudit


def candidates(protocol, reference):
    if protocol['max_features'] != [.5, 1.0]:
        raise ValueError('Unexpected feature coverage intervention')
    original = next(c for c in reference['identity']['candidate_settings'] if c['name'] == protocol['reference_model'])
    if (original['kind'] != 'random_forest' or original['smote'] or original['time_view'] != 'cycle' or
            original['period_seconds'] != 86400 or original['params']['min_samples_leaf'] != 5 or
            original['params'].get('max_features', 'sqrt') != 'sqrt'):
        raise ValueError('Expected the preserved daily-phase leaf-5 sqrt forest')
    result = []
    for name, fraction in zip(['forest_features_half', 'forest_features_all'], protocol['max_features']):
        candidate = copy.deepcopy(original)
        candidate['name'] = name
        candidate['params']['max_features'] = fraction
        result.append(candidate)
    return result


def load_inputs():
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0:
        raise ValueError('This comparison requires zero delay')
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
            'configs/forest_feature_coverage.json', 'scripts/run_forest_feature_coverage.py',
            'scripts/run_forest_time_views.py', 'scripts/time_representation.py',
            'scripts/development_experiment.py', 'requirements-experiments.txt']}}
    return protocol, settings, frame, matrix, windows, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit', 'evaluate', 'report'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.phase == 'fit':
        engine.fit(load_inputs, args.output, fit_candidate=prior.fit_candidate)
    elif args.phase == 'evaluate':
        engine.evaluate(load_inputs, args.output)
    else:
        report = reporter.reconcile(args.output, experiment=sys.modules[__name__])
        reporter.export(report, prefix='forest-feature-coverage', title='Daily-phase forest split feature coverage',
            model_labels={'forest_time_cycle': 'Square root, reference', 'forest_features_half': 'Half of inputs', 'forest_features_all': 'All inputs'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
