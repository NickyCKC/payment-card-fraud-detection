"""Audit all eighteen saved vectors and export aggregate temporal benchmark evidence."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from scripts import run_temporal_common_benchmark as runner

base = runner.base


def audit_operating_points(labels, scores, points):
    """Independent sklearn count/rate check in addition to runner helper reconciliation."""
    for point in points:
        predicted = np.zeros(len(labels), dtype=bool) if point['threshold'] is None else scores >= point['threshold']
        tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        if [int(tn), int(fp), int(fn), int(tp)] != [point[key] for key in ['tn', 'fp', 'fn', 'tp']]:
            raise ValueError('Independent confusion-matrix audit failed')
        np.testing.assert_allclose([recall_score(labels, predicted), f1_score(labels, predicted), fp / (fp + tn)],
            [point[key] for key in ['recall', 'f1', 'false_positive_rate']], rtol=1e-13, atol=0)
        if tp + fp:
            np.testing.assert_allclose(precision_score(labels, predicted), point['precision'], rtol=1e-13, atol=0)
        elif point['precision'] is not None:
            raise ValueError('No-alert precision should be undefined')


def reconcile(output):
    config, settings, frame, _, windows, current = runner.load_inputs()
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    if result.get('complete') is not True:
        raise ValueError('Incomplete temporal evaluation')
    freeze = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    base.require_identity(result['identity'], current)
    base.require_identity(freeze['identity'], current)
    if result['freeze_sha256'] != base.digest(output / 'freeze.json'):
        raise ValueError('Freeze fingerprint changed')
    vectors, points_checked, unique_evaluation = 0, 0, set()
    for window, parts in windows.items():
        if unique_evaluation.intersection(parts['evaluation']):
            raise ValueError('Evaluation rows were double counted')
        unique_evaluation.update(parts['evaluation'])
        record = result['windows'][window]
        checkpoints = {}
        for candidate in settings['candidates']:
            name = candidate['name']
            directory = output / window
            saved = record['models'][name]
            expected_checkpoint_hash = freeze['windows'][window]['checkpoint_hashes'][name]
            if saved['checkpoint_sha256'] != expected_checkpoint_hash or base.digest(directory / f'{name}.json') != expected_checkpoint_hash:
                raise ValueError('Frozen checkpoint metadata changed')
            checkpoint = base.checked_checkpoint(directory, name, runner.checkpoint_identity(current, window))
            checkpoints[name] = checkpoint
            if saved['training'] != checkpoint['training'] or saved['fitted_artifact_hashes'] != checkpoint['artifact_hashes']:
                raise ValueError('Checkpoint metadata disagrees with results')
            for partition, suffix in [('validation', '.npz'), ('evaluation', '-evaluation.npz')]:
                path = directory / f'{name}{suffix}'
                expected_hash = (checkpoint['artifact_hashes'][suffix] if partition == 'validation'
                                 else saved['evaluation_scores_sha256'])
                if base.digest(path) != expected_hash:
                    raise ValueError('Saved score fingerprint changed')
                with np.load(path) as data:
                    indices, labels, scores = (data[key] for key in ['indices', 'labels', 'scores'])
                np.testing.assert_array_equal(indices, parts[partition])
                np.testing.assert_array_equal(labels, frame['Class'].to_numpy()[indices])
                points = (base.validation_points(labels, scores, config['false_positive_targets'])
                          if partition == 'validation' else base.apply_frozen_points(labels, scores,
                              checkpoint['validation']['operating_points']))
                measured = {**base.quality(labels, scores), 'operating_points': points}
                if measured != saved[partition] or (partition == 'validation' and measured != checkpoint['validation']):
                    raise ValueError('Saved scores disagree with recorded metrics')
                audit_operating_points(labels, scores, points)
                vectors += 1
                points_checked += len(points)
        selected = min(checkpoints, key=lambda name: (-runner.primary(checkpoints[name]['validation'],
            config['primary_false_positive_target'])['recall'], runner.primary(checkpoints[name]['validation'],
            config['primary_false_positive_target'])['fp']))
        if selected != record['validation_recommendation'] or selected != freeze['windows'][window]['validation_recommendation']:
            raise ValueError('Validation recommendation disagrees with frozen decision rule')
    if runner.summarize(result['windows'], config['primary_false_positive_target']) != result['summary']:
        raise ValueError('Aggregate count/rate summary disagrees')
    result['verification'] = {'score_vectors_reconciled': vectors, 'operating_points_independently_checked': points_checked,
        'unique_evaluation_rows': len(unique_evaluation), 'evaluation_rows_disjoint': True,
        'all_thresholds_frozen_before_evaluation': True, 'original_final_evaluator_invoked': False}
    return result


def export(result):
    base.write_json(runner.ROOT / 'docs/temporal-common-benchmark-results.json', result)
    window_names = list(result['windows'])
    model_names = list(result['summary']['models'])
    target = result['identity']['window_protocol']['primary_false_positive_target']
    labels = {'gradient_boosting': 'Gradient boosting', 'balanced_random_forest': 'Class-weighted forest',
              'smote_random_forest': 'SMOTE forest'}
    colors = ['#3366cc', '#dc7633', '#2e8b57']
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for name, color, marker in zip(model_names, colors, ['o', 's', '^']):
        outcomes = [result['windows'][window]['models'][name]['evaluation'] for window in window_names]
        points = [runner.primary(outcome, target) for outcome in outcomes]
        for axis, metric in [(axes[0, 0], 'recall'), (axes[0, 1], 'precision'), (axes[1, 1], 'false_positive_rate')]:
            axis.plot(range(len(window_names)), [100 * point[metric] for point in points], marker=marker,
                      color=color, label=labels[name])
        for position, point in enumerate(points):
            if point['false_positive_rate'] > target:
                axes[1, 1].annotate(f'{labels[name]}: {100 * point["false_positive_rate"]:.5f}%',
                    xy=(position, 100 * point['false_positive_rate']), xytext=(8, 12),
                    textcoords='offset points', fontsize=8, color=color)
        axes[1, 0].plot(range(len(window_names)), [outcome['average_precision'] for outcome in outcomes],
                        marker=marker, color=color, label=labels[name])
    axes[0, 0].set(title='Fraud caught', ylabel='Recall (%)', ylim=(0, 100))
    axes[0, 1].set(title='Alerts that were fraud', ylabel='Precision (%)', ylim=(0, 100))
    axes[1, 0].set(title='Ranking quality across thresholds', ylabel='Average precision', ylim=(0, 1))
    axes[1, 1].set(title='Actual false-positive rate', ylabel='Genuine payments flagged (%)', ylim=(0, None))
    ceiling = axes[1, 1].axhline(target * 100, color='#a00000', linestyle='--', label='Validation ceiling: 0.1%')
    highest_fpr = max(runner.primary(result['windows'][window]['models'][name]['evaluation'], target)['false_positive_rate']
                      for window in window_names for name in model_names)
    axes[1, 1].set_ylim(0, max(target, highest_fpr) * 125)
    for axis in axes.flat:
        axis.set(xticks=range(len(window_names)), xticklabels=['Window 1', 'Window 2', 'Window 3'])
        axis.grid(alpha=.2)
    axes[0, 0].legend(loc='lower left', fontsize=8)
    axes[1, 1].legend(handles=[ceiling], loc='lower left', fontsize=8)
    fig.suptitle('Three chronological development windows | original card data | no label delay\n'
                 'Primary thresholds selected only on each validation block and frozen before evaluation', fontsize=12)
    fig.savefig(runner.ROOT / 'docs/temporal-common-benchmark.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=runner.OUTPUT)
    args = parser.parse_args()
    result = reconcile(args.output)
    export(result)
    print(json.dumps(result['verification']))


if __name__ == '__main__':
    main()
