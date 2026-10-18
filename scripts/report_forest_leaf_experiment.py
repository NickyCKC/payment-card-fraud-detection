"""Reconcile leaf experiments and quantify validation-frozen and hindsight recall costs."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import run_forest_leaf_experiment as leaf

engine, base, temporal = leaf.engine, leaf.base, leaf.temporal


def checked_vector(directory, name, partition, indices, labels, expected_hash):
    suffix = '.npz' if partition == 'validation' else '-evaluation.npz'
    path = directory / f'{name}{suffix}'
    if base.digest(path) != expected_hash:
        raise ValueError('Saved score fingerprint changed')
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['indices'], indices)
        np.testing.assert_array_equal(saved['labels'], labels)
        return saved['scores'].copy()


def summarize_recall(windows, model_names, targets):
    result = {}
    for name in model_names:
        result[name] = []
        for target in targets:
            points = [next(p for p in w['models'][name]['evaluation']['recall_operating_points']
                           if p['target_recall'] == target) for w in windows.values()]
            totals = {key: sum(p[key] for p in points) for key in ['tp', 'fp', 'fn', 'tn']}
            tp, fp, fn, tn = (totals[key] for key in ['tp', 'fp', 'fn', 'tn'])
            result[name].append({'validation_target_recall': target, 'counts': totals,
                'pooled_recall': tp / (tp + fn), 'pooled_false_positive_rate': fp / (fp + tn),
                'pooled_precision': tp / (tp + fp) if tp + fp else None,
                'windows_meeting_recall_target': sum(p['recall'] >= target for p in points)})
    return result


def reconcile(output, experiment=leaf):
    protocol, settings, frame, _, windows, identity = experiment.load_inputs()
    report = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    freeze = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    if report.get('complete') is not True:
        raise ValueError('Incomplete leaf experiment')
    base.require_identity(report['identity'], identity)
    base.require_identity(freeze['identity'], identity)
    if report['freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Frozen leaf metadata changed')
    reference_directory = experiment.ROOT / protocol['reference_run']
    reference = experiment.reference_audit.reconcile(reference_directory)
    # Reconstruct reference recall targets using only its already saved validation scores.
    # Reference predictions were observed previously; this is a retrospective comparator.
    combined = {'scope': protocol.get('scope', 'Leaf-size development comparison on explored original data; zero delay; no v1 promotion'),
        'identity': identity, 'freeze_sha256': report['freeze_sha256'], 'windows': {},
        'reference_status': 'Existing observed predictions; extra recall targets reconstructed from saved validation only',
        'hindsight_warning': 'Evaluation full-recall diagnostics use evaluation labels and are not eligible policies'}
    new_vectors, reference_vectors, point_checks, reference_point_checks = 0, 0, 0, 0
    for window, parts in windows.items():
        combined['windows'][window] = {'models': {}}
        record = combined['windows'][window]
        name = protocol['reference_model']
        saved_reference = reference['windows'][window]['models'][name]
        reference_scores = {}
        for partition in ['validation', 'evaluation']:
            labels = frame['Class'].to_numpy()[parts[partition]]
            expected = (saved_reference['fitted_artifact_hashes']['.npz'] if partition == 'validation'
                        else saved_reference['evaluation_scores_sha256'])
            reference_scores[partition] = checked_vector(reference_directory / window, name, partition,
                parts[partition], labels, expected)
            reference_vectors += 1
        val_y = frame['Class'].to_numpy()[parts['validation']]
        eval_y = frame['Class'].to_numpy()[parts['evaluation']]
        validation = engine.validation_outcome(val_y, reference_scores['validation'], protocol)
        for key in ['average_precision', 'roc_auc', 'rows', 'frauds', 'genuine', 'operating_points']:
            if validation[key] != saved_reference['validation'][key]:
                raise ValueError('Reference validation metrics changed')
        evaluation = engine.evaluation_outcome(eval_y, reference_scores['evaluation'], validation)
        for partition, outcome, labels in [('validation', validation, val_y), ('evaluation', evaluation, eval_y)]:
            points = [*outcome['operating_points'], *outcome['recall_operating_points']]
            if partition == 'evaluation':
                points.append(outcome['hindsight_full_recall_diagnostic'])
            leaf.reference_audit.audit_operating_points(labels, reference_scores[partition], points)
            reference_point_checks += len(points)
        for key in ['average_precision', 'roc_auc', 'rows', 'frauds', 'genuine', 'operating_points']:
            if evaluation[key] != saved_reference['evaluation'][key]:
                raise ValueError('Reference evaluation metrics changed')
        record['models'][name] = {**saved_reference, 'validation': validation, 'evaluation': evaluation}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            saved = report['windows'][window]['models'][name]
            checkpoint_hash = freeze['windows'][window]['checkpoint_hashes'][name]
            if saved['checkpoint_sha256'] != checkpoint_hash or base.digest(directory / f'{name}.json') != checkpoint_hash:
                raise ValueError('Frozen new checkpoint changed')
            checkpoint = base.checked_checkpoint(directory, name, temporal.checkpoint_identity(identity, window))
            for partition in ['validation', 'evaluation']:
                labels = val_y if partition == 'validation' else eval_y
                expected = checkpoint['artifact_hashes']['.npz'] if partition == 'validation' else saved['evaluation_scores_sha256']
                scores = checked_vector(directory, name, partition, parts[partition], labels, expected)
                measured = (engine.validation_outcome(labels, scores, protocol) if partition == 'validation' else
                            engine.evaluation_outcome(labels, scores, checkpoint['validation']))
                if measured != saved[partition] or (partition == 'validation' and measured != checkpoint['validation']):
                    raise ValueError('New score vector disagrees with recorded outcome')
                audit_points = [*measured['operating_points'], *measured['recall_operating_points']]
                if partition == 'evaluation':
                    audit_points.append(measured['hindsight_full_recall_diagnostic'])
                leaf.reference_audit.audit_operating_points(labels, scores, audit_points)
                point_checks += len(audit_points)
                new_vectors += 1
            record['models'][name] = saved
        record['validation_recommendation'] = min(record['models'], key=lambda candidate: (
            -temporal.primary(record['models'][candidate]['validation'], protocol['primary_false_positive_target'])['recall'],
            temporal.primary(record['models'][candidate]['validation'], protocol['primary_false_positive_target'])['fp']))
    combined['summary'] = temporal.summarize(combined['windows'], protocol['primary_false_positive_target'])
    combined['recall_target_summary'] = summarize_recall(combined['windows'], list(combined['summary']['models']), protocol['recall_targets'])
    combined['verification'] = {'new_score_vectors_reconciled': new_vectors, 'reference_vectors_checked': reference_vectors,
        'new_operating_points_independently_checked': point_checks,
        'reference_operating_points_independently_checked': reference_point_checks,
        'new_model_fits': protocol['fit_budget'], 'reference_fits_reused': len(windows),
        'all_new_thresholds_frozen_before_new_evaluation_predictions': True,
        'original_final_evaluator_invoked': False}
    return combined


def export(report, prefix='forest-leaf-experiment', title='Weighted forest leaf-size comparison', model_labels=None):
    base.write_json(leaf.ROOT / f'docs/{prefix}-results.json', report)
    windows = list(report['windows'])
    names = list(report['summary']['models'])
    labels = model_labels or {names[0]: 'Leaf 1, reference', 'forest_leaf_5': 'Leaf 5', 'forest_leaf_20': 'Leaf 20'}
    target = report['identity']['protocol']['primary_false_positive_target']
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for offset, name, color, marker in zip([-.24, 0, .24], names, ['#3366cc', '#dc7633', '#2e8b57'], ['o', 's', '^']):
        outcomes = [report['windows'][window]['models'][name]['evaluation'] for window in windows]
        primary = [temporal.primary(outcome, target) for outcome in outcomes]
        axes[0, 0].plot(range(3), [100 * p['recall'] for p in primary], marker=marker, color=color, label=labels[name])
        axes[0, 1].plot(range(3), [100 * p['false_positive_rate'] for p in primary], marker=marker, color=color, label=labels[name])
        full = [next(p for p in outcome['recall_operating_points'] if p['target_recall'] == 1) for outcome in outcomes]
        axes[1, 0].plot(range(3), [100 * p['recall'] for p in full], marker=marker, color=color, label=labels[name])
        hindsight = [100 * outcome['hindsight_full_recall_diagnostic']['false_positive_rate'] for outcome in outcomes]
        bars = axes[1, 1].bar(np.arange(3) + offset, hindsight, .23, label=labels[name], color=color)
        axes[1, 1].bar_label(bars, fmt='%.1f', fontsize=8)
    axes[0, 0].set(title='Recall at validation 0.1% FPR ceiling', ylabel='Fraud caught (%)', ylim=(0, 100))
    axes[0, 1].set(title='Actual FPR at those frozen thresholds', ylabel='Genuine payments flagged (%)', ylim=(0, None))
    axes[0, 1].axhline(100 * target, color='#a00000', linestyle='--', label='Validation ceiling')
    highest_fpr = max(temporal.primary(report['windows'][window]['models'][name]['evaluation'], target)['false_positive_rate']
                      for window in windows for name in names)
    axes[0, 1].set_ylim(0, 125 * max(target, highest_fpr))
    axes[1, 0].set(title='Does validation 100% recall transfer?', ylabel='Later fraud caught (%)', ylim=(0, 105))
    full_fprs = [p['false_positive_rate'] for window in report['windows'].values() for model in window['models'].values()
                 for p in model['evaluation']['recall_operating_points'] if p['target_recall'] == 1]
    note = ('All genuine payments also flagged\n(actual FPR = 100% for every model/window)' if all(rate == 1 for rate in full_fprs)
            else f'Actual FPR at these thresholds: {100 * min(full_fprs):.1f}% to {100 * max(full_fprs):.1f}%')
    axes[1, 0].text(.5, .65, note, transform=axes[1, 0].transAxes, ha='center', fontsize=10, color='#a00000')
    axes[1, 1].set(title='Hindsight FPR for full evaluation recall', ylabel='Genuine payments flagged (%)', ylim=(0, 115))
    axes[0, 0].legend(fontsize=8, loc='lower left')
    axes[0, 1].legend(fontsize=8)
    for axis in axes.flat:
        axis.set(xticks=range(3), xticklabels=['Window 1', 'Window 2', 'Window 3'])
        axis.grid(alpha=.2)
    fig.suptitle(title + ' | explored original data | no label delay\n'
                 'Bottom-right values use evaluation labels: diagnostics only, not eligible thresholds', fontsize=12)
    fig.savefig(leaf.ROOT / f'docs/{prefix}.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=leaf.OUTPUT)
    args = parser.parse_args()
    report = reconcile(args.output)
    export(report)
    print(json.dumps(report['verification']))


if __name__ == '__main__':
    main()
