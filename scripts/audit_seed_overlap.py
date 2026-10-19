"""Read-only overlap diagnosis for already audited, frozen seed policies."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import numpy as np

from scripts import run_forest_seed_stability as seed


def overlap(labels, flags):
    y, alerts = np.asarray(labels), np.asarray(flags)
    if (y.ndim != 1 or alerts.ndim != 2 or alerts.shape[1] != len(y) or
            alerts.shape[0] < 2 or alerts.dtype != bool or set(np.unique(y)) != {0, 1}):
        raise ValueError('Require aligned binary labels and at least two boolean policy rows')
    all_alerts, any_alert = np.all(alerts, axis=0), np.any(alerts, axis=0)
    return {'frauds': int(np.sum(y == 1)), 'genuine': int(np.sum(y == 0)),
        'frauds_caught_by_all': int(np.sum(all_alerts & (y == 1))),
        'frauds_caught_by_any': int(np.sum(any_alert & (y == 1))),
        'frauds_missed_by_all': int(np.sum(~any_alert & (y == 1))),
        'genuine_flagged_by_all': int(np.sum(all_alerts & (y == 0))),
        'genuine_flagged_by_any': int(np.sum(any_alert & (y == 0)))}


def main():
    path = seed.ROOT / 'docs/forest-seed-stability-results.json'
    reviewed = json.loads(path.read_text(encoding='utf-8'))
    _, _, frame, _, windows, current = seed.temporal.load_inputs()
    seed.base.require_identity(reviewed['identity']['temporal_identity'], current)
    seed.checked_freezes(seed.OUTPUT, reviewed['identity'])
    for name, fingerprint in reviewed['identity']['source_hashes'].items():
        if seed.base.digest(seed.ROOT / name) != fingerprint:
            raise ValueError('Seed experiment implementation changed')
    config = reviewed['identity']['protocol']
    names = [*config['mean_member_order'], config['mean_name']]
    mean_result = json.loads((seed.OUTPUT / 'mean-results.json').read_text(encoding='utf-8'))
    result = {'scope': 'Diagnostic alert overlap; union/intersection are not eligible operating policies',
        'reviewed_seed_report_sha256': seed.base.digest(path), 'member_order': names, 'windows': {}}
    for window, parts in windows.items():
        labels = frame.Class.to_numpy()[parts['evaluation']]
        alerts, member_vectors = [], []
        for name in names:
            record = reviewed['windows'][window]['models'][name]
            directory = seed.ROOT / config['reference_run'] if name == config['reference_model'] else seed.OUTPUT
            fingerprint = (mean_result['windows'][window]['scores_sha256'] if name == config['mean_name']
                           else record['evaluation_scores_sha256'])
            scores = seed.reporter.checked_vector(directory / window, name, 'evaluation', parts['evaluation'], labels, fingerprint)
            if name == config['mean_name']:
                np.testing.assert_array_equal(scores, seed.equal_mean(member_vectors))
            else:
                member_vectors.append(scores)
            point = seed.temporal.primary(record['evaluation'], config['primary_false_positive_target'])
            threshold = seed.temporal.primary(record['validation'], config['primary_false_positive_target'])['threshold']
            measured = seed.base.add_f1(seed.base.measurements(labels, scores, threshold))
            if any(measured[k] != point[k] for k in ['tp', 'fp', 'fn', 'tn', 'threshold']):
                raise ValueError('Frozen seed operating point changed')
            alerts.append(np.zeros(len(labels), dtype=bool) if threshold is None else scores >= threshold)
        result['windows'][window] = overlap(labels, np.stack(alerts))
    result['total'] = {k: sum(v[k] for v in result['windows'].values()) for k in next(iter(result['windows'].values()))}
    seed.base.write_json(seed.ROOT / 'docs/forest-seed-overlap-results.json', result)
    print(json.dumps(result['total']))


if __name__ == '__main__':
    main()
