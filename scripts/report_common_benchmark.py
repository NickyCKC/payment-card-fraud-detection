"""Reconcile saved common-benchmark predictions and export reviewed aggregates."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_common_benchmark import (ROOT, OUTPUT, CONFIG, read_data, identity, require_identity,
    checked_checkpoint, digest, quality, validation_points, apply_frozen_points, write_json)


def reconcile(output):
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    if result.get('complete') is not True:
        raise ValueError('Evaluation or latency run incomplete')
    freeze = json.loads((output / 'freeze.json').read_text(encoding='utf-8'))
    if digest(output / 'freeze.json') != result['freeze_sha256']:
        raise ValueError('Freeze metadata changed')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    frame, _, splits, manifest = read_data(config)
    require_identity(result['identity'], identity(config, manifest))
    require_identity(freeze['identity'], result['identity'])
    previous = {}
    vectors = 0
    for candidate in config['candidates']:
        name = candidate['name']
        if digest(output / f'{name}.json') != freeze['checkpoint_hashes'][name]:
            raise ValueError('Frozen checkpoint changed')
        checkpoint = checked_checkpoint(output, name, result['identity'])
        result['models'][name]['checkpoint_sha256'] = digest(output / f'{name}.json')
        result['models'][name]['fitted_artifact_hashes'] = checkpoint['artifact_hashes']
        for partition, suffix in [('validation', '.npz'), ('evaluation', '-evaluation.npz')]:
            path = output / f'{name}{suffix}'
            expected = (checkpoint['artifact_hashes'][suffix] if partition == 'validation'
                        else result['models'][name]['evaluation_scores_sha256'])
            if digest(path) != expected:
                raise ValueError('Saved score fingerprint changed')
            with np.load(path) as saved:
                indices, labels, scores = (saved[key] for key in ['indices', 'labels', 'scores'])
            np.testing.assert_array_equal(indices, splits[partition])
            np.testing.assert_array_equal(labels, frame['Class'].to_numpy()[indices])
            if partition in previous:
                np.testing.assert_array_equal(indices, previous[partition])
            previous[partition] = indices
            points = (validation_points(labels, scores, config['false_positive_targets'])
                      if partition == 'validation' else apply_frozen_points(labels, scores,
                          checkpoint['validation']['operating_points']))
            expected_metrics = {**quality(labels, scores), 'operating_points': points}
            if expected_metrics != result['models'][name][partition]:
                raise ValueError(f'Saved scores disagree with metrics: {name} {partition}')
            if partition == 'validation' and expected_metrics != checkpoint['validation']:
                raise ValueError('Checkpoint validation metrics disagree')
            vectors += 1
    result['reconciled_score_vectors'] = vectors
    return result


def export(result):
    write_json(ROOT / 'docs/common-benchmark-results.json', result)
    names = list(result['models'])
    labels = ['Gradient boosting', 'Balanced random forest', 'SMOTE random forest']
    target = result['identity']['config']['primary_false_positive_target']
    def primary(name, partition):
        return next(p for p in result['models'][name][partition]['operating_points']
                    if p['target_false_positive_rate'] == target)
    points = [primary(name, 'evaluation') for name in names]
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for offset, metric, color in [(-0.24, 'recall', '#3366cc'), (0, 'precision', '#dc7633'), (0.24, 'f1', '#2e8b57')]:
        values = [p[metric] * 100 for p in points]
        bars = axes[0].bar(positions + offset, values, 0.23, label=metric.title(), color=color)
        axes[0].bar_label(bars, fmt='%.1f', fontsize=8)
    axes[0].set(ylim=(0, 110), ylabel='Percent', title='Later-block detection at frozen thresholds', xticks=positions, xticklabels=labels)
    axes[0].legend(loc='upper right', fontsize=8)
    rates = [p['false_positive_rate'] * 100 for p in points]
    bars = axes[1].bar(positions, rates, color=['#3366cc', '#dc7633', '#2e8b57'])
    axes[1].bar_label(bars, labels=[f'{p["fp"]} false alarms\n{rate:.3f}%' for p, rate in zip(points, rates)], padding=4, fontsize=9)
    axes[1].axhline(target * 100, linestyle='--', color='#a00000', label='Validation limit: 0.1%')
    axes[1].set(ylabel='Genuine payments flagged (%)', title='Actual later-block false-positive rate', xticks=positions, xticklabels=labels,
                ylim=(0, max([*rates, target * 100]) * 1.4))
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.tick_params(axis='x', labelsize=8)
    fig.suptitle('Shared chronological development benchmark • original card data • no label delay', fontsize=12)
    fig.savefig(ROOT / 'docs/common-benchmark.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Existing benchmark runtime directory')
    args = parser.parse_args()
    result = reconcile(args.output)
    export(result)
    print(f'Reconciled {result["reconciled_score_vectors"]} score vectors; exported reviewed aggregate JSON and figure.')


if __name__ == '__main__':
    main()
