"""Verify the observed joint capture/alarm gain without refitting or choosing new thresholds."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import numpy as np
from sklearn.metrics import confusion_matrix
from scripts import vote_seed_blends as experiment

base, ROOT = experiment.base, experiment.ROOT


def main():
    # Reconstruct the frozen member choices, saved vote arrays and all existing metrics first.
    experiment.report(experiment.OUTPUT)
    config, frame, windows, sources, identity = experiment.load_inputs(experiment.OUTPUT)
    result = json.loads((ROOT / 'docs/seed-blend-votes-results.json').read_text(encoding='utf-8'))
    frozen = json.loads((experiment.OUTPUT / 'freeze.json').read_text(encoding='utf-8'))
    marker = json.loads((experiment.OUTPUT / 'evaluation-started.json').read_text(encoding='utf-8'))
    if marker['freeze_sha256'] != base.digest(experiment.OUTPUT / 'freeze.json'):
        raise ValueError('Replay marker does not bind the frozen rules')
    base.require_identity(result['identity'], identity)
    rows = {}
    totals = {k: 0 for k in ['lost_fraud', 'gained_fraud', 'removed_false_alarms', 'added_false_alarms']}
    period_fpr = []
    calibrated_members_checked = 0
    for window, parts in windows.items():
        validation_labels, validation_vectors = experiment.source_scores(config, sources, frame, window, parts['validation'], 'validation')
        members = experiment.calibrate_members(validation_labels, validation_vectors)
        if members != frozen['windows'][window]['member_validation_points']:
            raise ValueError('Member cutoffs do not match validation-only calibration')
        calibrated_members_checked += len(members)
        labels, arrays = experiment.source_scores(config, sources, frame, window, parts['evaluation'], 'evaluation')
        source_point = result['windows'][window]['reference']
        baseline = arrays[0] >= source_point['threshold'] if source_point['threshold'] is not None else np.zeros(len(labels), dtype=bool)
        with np.load(experiment.OUTPUT / window / 'unanimous-evaluation.npz') as saved:
            np.testing.assert_array_equal(saved['labels'], labels)
            np.testing.assert_array_equal(saved['indices'], parts['evaluation'])
            threshold = frozen['windows'][window]['validation']['unanimous']['threshold']
            if threshold != 3:
                raise ValueError('Unanimity vote requirement changed')
            proposed = saved['scores'] >= threshold
        tn, fp, fn, tp = map(int, confusion_matrix(labels, proposed, labels=[0, 1]).ravel())
        recorded = result['windows'][window]['rules']['unanimous']['evaluation']
        if (tp, fp, fn, tn) != tuple(recorded[k] for k in ['tp', 'fp', 'fn', 'tn']):
            raise ValueError('Independent count audit disagrees')
        change = {
            'lost_fraud': int(np.sum((labels == 1) & baseline & ~proposed)),
            'gained_fraud': int(np.sum((labels == 1) & ~baseline & proposed)),
            'removed_false_alarms': int(np.sum((labels == 0) & baseline & ~proposed)),
            'added_false_alarms': int(np.sum((labels == 0) & ~baseline & proposed))}
        for key in totals:
            totals[key] += change[key]
        period_fpr.append(fp / (fp + tn))
        rows[window] = {'frauds': tp + fn, 'genuine': fp + tn, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'false_positive_rate': period_fpr[-1], 'paired_changes': change}
    original = result['summary']['reference']['counts']
    proposed = result['summary']['unanimous']['counts']
    requirements = {
        'identical_251_fraud_and_170635_genuine_rows': sum(r['frauds'] for r in rows.values()) == 251 and sum(r['genuine'] for r in rows.values()) == 170635,
        'more_capture_than_208': proposed['tp'] > original['tp'] == 208,
        'fewer_false_alarms_than_101': proposed['fp'] < original['fp'] == 101,
        'all_three_periods_within_0_1_percent': len(period_fpr) == 3 and max(period_fpr) <= .001,
        'zero_simulated_label_delay': config['label_delay_days'] == 0,
        'fixed_unanimity_after_validation_member_calibration': calibrated_members_checked == 9 and all(
            row['validation']['unanimous']['threshold'] == 3 for row in frozen['windows'].values()),
        'no_original_fraud_capture_lost': totals['lost_fraud'] == 0,
        'original_final_evaluator_not_invoked': result['verification']['original_final_evaluator_invoked'] is False}
    if not all(requirements.values()):
        raise ValueError(f'Joint gain audit failed: {requirements}')
    output = {'scope': 'Small observed development gain; not statistical significance, fresh-final or future-payment evidence',
        'source_report_sha256': base.digest(ROOT / 'docs/seed-blend-votes-results.json'),
        'freeze_sha256': base.digest(experiment.OUTPUT / 'freeze.json'),
        'audit_source_sha256': base.digest(ROOT / 'scripts/audit_joint_gain.py'),
        'baseline_counts': original, 'unanimous_counts': proposed, 'periods': rows, 'paired_changes': totals,
        'requirements': requirements,
        'validation_selected_recipe_counts': result['summary']['validation_selected']['counts'],
        'validation_selection_note': 'Per-window validation selection yields 209/103, not the fixed unanimous policy\'s 209/98; neither is an independent final assessment.'}
    base.write_json(ROOT / 'docs/joint-gain-audit-results.json', output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    main()
