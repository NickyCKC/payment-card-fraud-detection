"""Test the predeclared depth-6 XGBoost capacity bundle without modifying prior runs."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
import sys
from pathlib import Path

from scripts import run_regularized_boosting as prior

engine, base, temporal = prior.engine, prior.base, prior.temporal
reference_audit = prior.reference_audit
ROOT = base.ROOT
CONFIG = ROOT / 'configs/flexible_boosting.json'
OUTPUT = ROOT / 'reports/flexible-boosting'


def load_inputs():
    import xgboost
    protocol = json.loads(CONFIG.read_text(encoding='utf-8'))
    if protocol['label_delay_days'] != 0 or xgboost.__version__ != protocol['xgboost_version']:
        raise ValueError('Unexpected delay or XGBoost version')
    _, settings, frame, matrix, windows, previous_identity = temporal.load_inputs()
    if (protocol['false_positive_targets'] != settings['false_positive_targets'] or
            protocol['primary_false_positive_target'] != settings['primary_false_positive_target']):
        raise ValueError('Operating targets differ from preserved benchmark')
    source = ROOT / protocol['reference_run']
    reference = reference_audit.reconcile(source)
    candidates = [{**candidate, 'params': protocol['model_params']} for candidate in protocol['candidates']]
    settings = {**settings, 'candidates': candidates}
    identity = {'temporal_identity': previous_identity, 'reference_identity': reference['identity'],
        'protocol': protocol, 'candidate_settings': candidates, 'xgboost_version': xgboost.__version__,
        'reference_results_sha256': base.digest(source / 'results.json'),
        'reference_freeze_sha256': reference['freeze_sha256'],
        'source_hashes': {name: base.digest(ROOT / name) for name in [
            'configs/flexible_boosting.json', 'scripts/run_flexible_boosting.py',
            'scripts/run_regularized_boosting.py', 'scripts/development_experiment.py', 'requirements-boosting.txt']}}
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
        report = reference_audit.reconcile(args.output, experiment=sys.modules[__name__])
        reference_audit.export(report, prefix='flexible-boosting', title='Higher-capacity XGBoost comparison',
            model_labels={'forest_leaf_5': 'Forest, leaf 5', 'flexible_xgb_unweighted': 'XGBoost depth 6, unweighted',
                          'flexible_xgb_balanced': 'XGBoost depth 6, balanced'})
        print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
