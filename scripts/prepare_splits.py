"""Prepare fixed chronological evaluation data without fitting any model."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

try:
    from scripts.prepare_data import validate_transactions
except ModuleNotFoundError:
    from prepare_data import validate_transactions

ROOT = Path(__file__).resolve().parents[1]
# Labels, simulator scenarios, elapsed counters, and record IDs are not predictors.
DECISION_FIELDS = ['TX_DATETIME', 'CUSTOMER_ID', 'TERMINAL_ID', 'TX_AMOUNT']


def validate_protocol(config):
    keys = ['start', 'fit_at', 'validation_end', 'test_start', 'end']
    times = {key: pd.Timestamp(config[key]) for key in keys}
    if any(pd.isna(t) or t.tzinfo is not None or t != t.normalize() for t in times.values()):
        raise ValueError('Protocol boundaries must be timezone-free calendar dates')
    delay = config['label_delay_days']
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
        raise ValueError('Label delay must be a nonnegative integer number of days')
    if not all(times[a] < times[b] for a, b in zip(keys, keys[1:])):
        raise ValueError('Protocol boundaries must be strictly increasing')
    if times['fit_at'] - times['start'] <= pd.Timedelta(days=delay):
        raise ValueError('Label delay leaves no training period')
    if times['test_start'] < times['validation_end'] + pd.Timedelta(days=delay):
        raise ValueError('Validation labels must mature before final testing')
    return times, pd.Timedelta(days=delay)


def split_transactions(frame, config):
    times, delay = validate_protocol(config)
    work = frame.drop(columns=['TX_FRAUD_SCENARIO'], errors='ignore').copy()
    work['TX_DATETIME'] = pd.to_datetime(work['TX_DATETIME'])
    t = work['TX_DATETIME']
    if work.empty or t.isna().any() or not t.is_monotonic_increasing:
        raise ValueError('Require nonempty, valid, chronologically ordered transactions')
    if t.min() < times['start'] or t.max() >= times['end']:
        raise ValueError('Dataset lies outside the declared evaluation period')
    if work['TRANSACTION_ID'].duplicated().any():
        raise ValueError('Duplicate transaction identifiers')
    work['LABEL_AVAILABLE_AT'] = t + delay
    # Fitting at a fixed instant may use labels already available at that instant.
    masks = {
        'train': (t < times['fit_at']) & (work['LABEL_AVAILABLE_AT'] <= times['fit_at']),
        'pending_before_fit': (t < times['fit_at']) & (work['LABEL_AVAILABLE_AT'] > times['fit_at']),
        'validation': (t >= times['fit_at']) & (t < times['validation_end']),
        'label_wait': (t >= times['validation_end']) & (t < times['test_start']),
        'test': (t >= times['test_start']) & (t < times['end'])
    }
    membership = sum(mask.astype(int) for mask in masks.values())
    if not (membership == 1).all():
        raise ValueError('Every transaction must belong to exactly one partition')
    parts = {name: work.loc[mask].copy() for name, mask in masks.items()}
    for name in ['train', 'validation', 'test']:
        if parts[name].empty or parts[name]['TX_FRAUD'].nunique() != 2:
            raise ValueError(f'{name} must contain genuine and fraudulent examples')
    return parts


def history_before(frame, decision_at, label_delay_days):
    """Return past observations and separately the labels usable before a decision.

    This is a reference filter, not a production feature store. Simultaneous and
    current transactions are excluded regardless of their transaction IDs.
    """
    if isinstance(label_delay_days, bool) or not isinstance(label_delay_days, int) or label_delay_days < 0:
        raise ValueError('Label delay must be a nonnegative integer')
    time = pd.Timestamp(decision_at)
    timestamps = pd.to_datetime(frame['TX_DATETIME'])
    if pd.isna(time) or timestamps.isna().any():
        raise ValueError('Invalid history timestamp')
    prior = timestamps < time
    mature = prior & (timestamps + pd.Timedelta(days=label_delay_days) < time)
    observations = frame.loc[prior, ['TRANSACTION_ID'] + DECISION_FIELDS].copy()
    labels = frame.loc[mature, ['TRANSACTION_ID', 'TX_FRAUD']].copy()
    return observations, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/raw/transactions.csv')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/evaluation.json')
    parser.add_argument('--output', type=Path, default=ROOT/'data/splits')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if digest != config['dataset_sha256']:
        raise ValueError('Dataset hash differs from the fixed evaluation protocol')
    frame = pd.read_csv(args.input)
    validate_transactions(frame)
    parts = split_transactions(frame, config)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'protocol': config, 'dataset_sha256': digest, 'partitions': {}}
    for name, part in parts.items():
        output = args.output/f'{name}.csv'
        part.to_csv(output, index=False, date_format='%Y-%m-%dT%H:%M:%S', float_format='%.2f', lineterminator='\n')
        summary['partitions'][name] = {
            'rows':len(part), 'frauds':int(part['TX_FRAUD'].sum()),
            'fraud_rate':float(part['TX_FRAUD'].mean()),
            'first':str(part['TX_DATETIME'].min()), 'last':str(part['TX_DATETIME'].max()),
            'csv_sha256':hashlib.sha256(output.read_bytes()).hexdigest()
        }
    (args.output/'manifest.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Splits prepared. No model trained or final-test predictions evaluated.')


if __name__ == '__main__':
    main()
