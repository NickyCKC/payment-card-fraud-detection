"""Describe saved temporal benchmark errors; no fitting, predictions, or policy changes."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import report_temporal_common_benchmark as audit

runner, base = audit.runner, audit.base
ROOT = runner.ROOT
CONFIG = ROOT / 'configs/temporal_error_analysis.json'
OUTPUT = ROOT / 'reports/temporal-error-analysis'


def checked_flags(scores, threshold):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Expected finite one-dimensional scores')
    if threshold is None:
        return np.zeros(len(scores), dtype=bool)
    if not np.isfinite(threshold):
        raise ValueError('Invalid frozen threshold')
    return scores >= threshold


def amount_bands(amounts, cuts):
    amounts = np.asarray(amounts)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError('Expected finite nonnegative amounts')
    if not cuts or any(not np.isfinite(x) or x <= 0 for x in cuts) or cuts != sorted(set(cuts)):
        raise ValueError('Amount boundaries must be positive and increasing')
    return np.searchsorted(cuts, amounts, side='right')


def time_segments(times, count):
    times = np.asarray(times)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or count <= 0:
        raise ValueError('Invalid timestamps or segment count')
    # Dataset timestamps are seconds. Including the final second avoids a special final-bin rule.
    edges = np.linspace(float(times.min()), float(times.max()) + 1, count + 1)
    return np.searchsorted(edges[1:-1], times, side='right'), edges.tolist()


def describe(labels, flagged, amounts):
    labels, flagged, amounts = np.asarray(labels), np.asarray(flagged), np.asarray(amounts)
    if not (labels.ndim == flagged.ndim == amounts.ndim == 1 and len(labels) == len(flagged) == len(amounts)):
        raise ValueError('Diagnostic rows are not aligned')
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError('Expected binary labels')
    fraud = labels == 1
    tp = int(np.sum(fraud & flagged))
    fp = int(np.sum(~fraud & flagged))
    fn = int(np.sum(fraud & ~flagged))
    tn = int(np.sum(~fraud & ~flagged))
    total_amount = float(amounts[fraud].sum())
    caught_amount = float(amounts[fraud & flagged].sum())
    return {'rows': len(labels), 'frauds': tp + fn, 'genuine': fp + tn,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'false_positive_rate': fp / (fp + tn) if fp + tn else None,
        'fraud_amount': total_amount, 'caught_fraud_amount': caught_amount,
        'missed_fraud_amount': float(amounts[fraud & ~flagged].sum()),
        'fraud_amount_coverage': caught_amount / total_amount if total_amount else None}


def grouped(labels, flagged, amounts, groups, names):
    return [{'group': name, **describe(labels[groups == index], flagged[groups == index], amounts[groups == index])}
            for index, name in enumerate(names)]


def verify_groups(reference, groups):
    for key in ['rows', 'frauds', 'genuine', 'tp', 'fp', 'fn', 'tn']:
        if sum(group[key] for group in groups) != reference[key]:
            raise ValueError(f'Cohort accounting does not reconcile: {key}')
    for key in ['fraud_amount', 'caught_fraud_amount', 'missed_fraud_amount']:
        np.testing.assert_allclose(sum(group[key] for group in groups), reference[key], rtol=1e-12, atol=1e-9)


def paired_fraud(labels, focus, other):
    fraud = np.asarray(labels) == 1
    return {'both_catch': int(np.sum(fraud & focus & other)),
            'focus_only': int(np.sum(fraud & focus & ~other)),
            'other_only': int(np.sum(fraud & ~focus & other)),
            'neither_catches': int(np.sum(fraud & ~focus & ~other))}


def detection_patterns(labels, model_flags):
    names = list(model_flags)
    rows = []
    for pattern in range(2 ** len(names)):
        mask = np.ones(len(labels), dtype=bool)
        state = {}
        for position, name in enumerate(names):
            state[name] = bool(pattern & (1 << position))
            mask &= model_flags[name] == state[name]
        rows.append({'flags': state, 'fraud': int(np.sum(mask & (labels == 1))),
                     'genuine': int(np.sum(mask & (labels == 0)))})
    return rows


def score_bands(scores, threshold):
    scores = np.asarray(scores)
    if threshold is None or threshold <= 0 or (scores < 0).any() or (scores > 1).any() or not np.isfinite(scores).all():
        raise ValueError('Score-band analysis needs probabilities and a positive threshold')
    return np.select([scores == 0, scores < threshold / 2, scores < threshold], [0, 1, 2], default=3)


def boundary_diagnostics(labels, scores, threshold, amounts):
    flagged = checked_flags(scores, threshold)
    equal = np.zeros(len(scores), dtype=bool) if threshold is None else scores == threshold
    result = describe(labels, flagged, amounts)
    result['equal_threshold_fraud'] = int(np.sum(equal & (labels == 1)))
    result['equal_threshold_genuine'] = int(np.sum(equal & (labels == 0)))
    result['genuine_above_threshold'] = int(np.sum(flagged & ~equal & (labels == 0)))
    return result


def load_scores(directory, name, partition, indices, labels):
    suffix = '.npz' if partition == 'validation' else '-evaluation.npz'
    with np.load(directory / f'{name}{suffix}') as saved:
        np.testing.assert_array_equal(saved['indices'], indices)
        np.testing.assert_array_equal(saved['labels'], labels)
        scores = saved['scores'].copy()
    return scores


def analyze(source, output):
    if source.resolve() == output.resolve():
        raise ValueError('Diagnostic output must not overwrite the source benchmark directory')
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    reviewed = audit.reconcile(source)  # Reads and verifies existing artifacts; never exports or retrains.
    _, _, frame, _, windows, current = runner.load_inputs()
    base.require_identity(reviewed['identity'], current)
    focus, comparisons = config['focus_model'], config['comparison_models']
    names = [focus, *comparisons]
    if len(set(names)) != len(names) or not set(names) <= set(reviewed['summary']['models']):
        raise ValueError('Unexpected diagnostic candidate names')
    if config['primary_false_positive_target'] != current['window_protocol']['primary_false_positive_target']:
        raise ValueError('Primary diagnostic setting differs from frozen benchmark')
    cuts = config['amount_cut_points']
    amount_names = [f'[{left},{right})' for left, right in zip([0, *cuts[:-1]], cuts)] + [f'>={cuts[-1]}']
    score_names = ['zero', 'positive_below_half_threshold', 'half_to_below_threshold', 'at_or_above_threshold']
    result = {'scope': 'Post-evaluation descriptive diagnosis on previously explored public data; zero delay; no new performance estimate',
        'config': config, 'source_results_sha256': base.digest(source / 'results.json'),
        'source_freeze_sha256': reviewed['freeze_sha256'], 'source_identity': current,
        'analysis_source_sha256': {name: base.digest(ROOT / name) for name in [
            'scripts/analyze_temporal_errors.py', 'scripts/report_temporal_common_benchmark.py',
            'configs/temporal_error_analysis.json']},
        'versions': {'matplotlib': audit.matplotlib.__version__}, 'upstream_verification': reviewed['verification'],
        'windows': {}}
    pooled_labels, pooled_amounts, pooled_groups, pooled_scores = [], [], [], []
    pooled_flags = {name: [] for name in names}
    cases = []
    for window, parts in windows.items():
        indices = parts['evaluation']
        labels = frame['Class'].to_numpy()[indices]
        amounts = frame['Amount'].to_numpy()[indices]
        times = frame['Time'].to_numpy()[indices]
        models = reviewed['windows'][window]['models']
        thresholds = {name: runner.primary(models[name]['validation'], config['primary_false_positive_target'])['threshold'] for name in names}
        scores = {name: load_scores(source / window, name, 'evaluation', indices, labels) for name in names}
        flags = {name: checked_flags(scores[name], thresholds[name]) for name in names}
        summary = describe(labels, flags[focus], amounts)
        recorded = runner.primary(models[focus]['evaluation'], config['primary_false_positive_target'])
        if any(summary[key] != recorded[key] for key in ['tp', 'fp', 'fn', 'tn']):
            raise ValueError('Focus diagnostic counts disagree with benchmark')
        bands = amount_bands(amounts, cuts)
        segments, time_edges = time_segments(times, config['time_segments'])
        score_groups = score_bands(scores[focus], thresholds[focus])
        result['windows'][window] = {'threshold': thresholds[focus], 'summary': summary,
            'amount_bands': grouped(labels, flags[focus], amounts, bands, amount_names),
            'time_edges_seconds': time_edges,
            'time_segments': grouped(labels, flags[focus], amounts, segments,
                                     [f'segment_{i + 1}' for i in range(config['time_segments'])]),
            'score_bands': grouped(labels, flags[focus], amounts, score_groups, score_names),
            'paired_fraud': {name: paired_fraud(labels, flags[focus], flags[name]) for name in comparisons},
            'detection_patterns': detection_patterns(labels, flags)}
        for cohort in ['amount_bands', 'time_segments', 'score_bands']:
            verify_groups(summary, result['windows'][window][cohort])
        error = ((labels == 1) & ~flags[focus]) | ((labels == 0) & flags[focus])
        case_frame = pd.DataFrame({'window': window, 'source_row_index': indices[error], 'Time': times[error],
            'Amount': amounts[error], 'Class': labels[error], 'score': scores[focus][error],
            'threshold': thresholds[focus], 'error': np.where(labels[error] == 1, 'missed_fraud', 'false_alarm')})
        for name in comparisons:
            case_frame[name + '_flagged'] = flags[name][error]
        cases.append(case_frame)
        pooled_labels.append(labels)
        pooled_amounts.append(amounts)
        pooled_groups.append(bands)
        pooled_scores.append(score_groups)
        for name in names:
            pooled_flags[name].append(flags[name])
    labels, amounts, groups, score_groups = map(np.concatenate, [pooled_labels, pooled_amounts, pooled_groups, pooled_scores])
    flags = {name: np.concatenate(values) for name, values in pooled_flags.items()}
    result['pooled'] = {'summary': describe(labels, flags[focus], amounts),
        'amount_bands': grouped(labels, flags[focus], amounts, groups, amount_names),
        'score_bands': grouped(labels, flags[focus], amounts, score_groups, score_names),
        'paired_fraud': {name: paired_fraud(labels, flags[focus], flags[name]) for name in comparisons},
        'detection_patterns': detection_patterns(labels, flags),
        'union_of_existing_alerts': describe(labels, np.logical_or.reduce(list(flags.values())), amounts)}
    for cohort in ['amount_bands', 'score_bands']:
        verify_groups(result['pooled']['summary'], result['pooled'][cohort])
    secondary = config['secondary_focus_window']
    secondary_threshold = runner.primary(reviewed['windows'][secondary]['models'][focus]['validation'],
                                          config['secondary_false_positive_target'])['threshold']
    diagnostic = {'window': secondary, 'target_false_positive_rate': config['secondary_false_positive_target'],
                  'unchanged_threshold': secondary_threshold, 'partitions': {}}
    for partition in ['validation', 'evaluation']:
        indices = windows[secondary][partition]
        y = frame['Class'].to_numpy()[indices]
        a = frame['Amount'].to_numpy()[indices]
        scores = load_scores(source / secondary, focus, partition, indices, y)
        diagnostic['partitions'][partition] = boundary_diagnostics(y, scores, secondary_threshold, a)
        recorded = runner.primary(reviewed['windows'][secondary]['models'][focus][partition],
                                  config['secondary_false_positive_target'])
        if any(diagnostic['partitions'][partition][key] != recorded[key] for key in ['tp', 'fp', 'fn', 'tn']):
            raise ValueError('Secondary diagnostic counts disagree with benchmark')
        if partition == 'evaluation':
            segments, edges = time_segments(frame['Time'].to_numpy()[indices], config['time_segments'])
            diagnostic['time_edges_seconds'] = edges
            diagnostic['evaluation_time_segments'] = grouped(y, checked_flags(scores, secondary_threshold), a,
                segments, [f'segment_{i + 1}' for i in range(config['time_segments'])])
    result['secondary_threshold_diagnostic'] = diagnostic
    output.mkdir(parents=True, exist_ok=True)
    case_frame = pd.concat(cases, ignore_index=True)
    case_frame.to_csv(output / 'error_cases.csv', index=False, float_format='%.17g')
    if len(case_frame) != result['pooled']['summary']['fn'] + result['pooled']['summary']['fp']:
        raise ValueError('Local error-case listing does not match confusion counts')
    result['local_case_file'] = {'rows': len(case_frame), 'sha256': base.digest(output / 'error_cases.csv'),
                                'scope': 'Ignored local error cases; not exported to reviewed aggregates'}
    if (base.digest(source / 'results.json') != result['source_results_sha256'] or
            base.digest(source / 'freeze.json') != result['source_freeze_sha256']):
        raise ValueError('Source benchmark metadata changed during diagnosis')
    base.write_json(output / 'results.json', result)
    base.write_json(ROOT / 'docs/temporal-error-analysis-results.json', result)
    plot(result)
    print(json.dumps({'focus_counts': result['pooled']['summary'], 'paired_fraud': result['pooled']['paired_fraud'],
                      'local_error_cases': len(case_frame)}))


def plot(result):
    import matplotlib.pyplot as plt
    groups = result['pooled']['amount_bands']
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    bars = axes[0, 0].bar(range(len(groups)), [group['fn'] for group in groups], color='#3366cc')
    axes[0, 0].bar_label(bars)
    axes[0, 0].set(title='Missed fraud by transaction amount', ylabel='Missed fraud count',
                    xticks=range(len(groups)), xticklabels=[group['group'] for group in groups])
    score_groups = result['pooled']['score_bands'][:3]
    bars = axes[0, 1].bar(range(3), [group['fn'] for group in score_groups], color='#dc7633')
    axes[0, 1].bar_label(bars)
    axes[0, 1].set(title='Missed fraud relative to frozen threshold', ylabel='Missed fraud count',
                    xticks=range(3), xticklabels=['Score = 0', '0 < score < half', 'Half to below threshold'])
    pairs = result['pooled']['paired_fraud']
    categories = ['both_catch', 'focus_only', 'other_only', 'neither_catches']
    for offset, (name, color) in zip([-.18, .18], [('gradient_boosting', '#3366cc'), ('smote_random_forest', '#2e8b57')]):
        bars = axes[1, 0].bar(np.arange(4) + offset, [pairs[name][key] for key in categories], .35,
                              label='vs ' + ('boosting' if name == 'gradient_boosting' else 'SMOTE'), color=color)
        axes[1, 0].bar_label(bars, fontsize=8)
    axes[1, 0].set(title='Paired fraud detection (focus = weighted forest)', ylabel='Fraud count',
                    xticks=range(4), xticklabels=['Both catch', 'Focus only', 'Other only', 'Neither'])
    axes[1, 0].legend(fontsize=8)
    diagnostic = result['secondary_threshold_diagnostic']
    points = [diagnostic['partitions']['validation'], *diagnostic['evaluation_time_segments']]
    rates = [point['false_positive_rate'] * 100 for point in points]
    bars = axes[1, 1].bar(range(len(points)), rates, color=['#3366cc', *['#dc7633'] * 4])
    axes[1, 1].bar_label(bars, fmt='%.2f%%', fontsize=8)
    axes[1, 1].axhline(100 * diagnostic['target_false_positive_rate'], color='#a00000', linestyle='--', label='Validation ceiling: 1%')
    axes[1, 1].set(title='Secondary threshold failure: Window 1', ylabel='Genuine payments flagged (%)',
                    xticks=range(5), xticklabels=['Validation', 'Eval quarter 1', 'Eval quarter 2', 'Eval quarter 3', 'Eval quarter 4'])
    axes[1, 1].legend(loc='upper left', fontsize=8)
    for axis in axes.flat:
        axis.tick_params(axis='x', labelsize=8)
        axis.margins(y=.2)
    fig.suptitle('Weighted forest error diagnosis | saved predictions | no retraining or threshold changes', fontsize=12)
    fig.savefig(ROOT / 'docs/temporal-error-analysis.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=runner.OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    analyze(args.source, args.output)


if __name__ == '__main__':
    main()
