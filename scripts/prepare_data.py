"""Generate, validate, and summarize a reproducible synthetic dataset."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ['TRANSACTION_ID', 'TX_DATETIME', 'CUSTOMER_ID', 'TERMINAL_ID',
            'TX_AMOUNT', 'TX_TIME_SECONDS', 'TX_TIME_DAYS', 'TX_FRAUD', 'TX_FRAUD_SCENARIO']

def validate_transactions(frame):
    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if frame.empty or frame[REQUIRED].isna().any().any():
        raise ValueError('Transactions must be nonempty with no missing values')
    timestamps = pd.to_datetime(frame['TX_DATETIME'], errors='coerce')
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError('Timestamps must be valid and chronologically ordered')
    for col in [c for c in REQUIRED if c != 'TX_DATETIME']:
        numbers = pd.to_numeric(frame[col], errors='coerce')
        if not np.isfinite(numbers).all() or (numbers < 0).any():
            raise ValueError(f'{col} must contain finite, nonnegative numbers')
        if col != 'TX_AMOUNT' and not (numbers == np.floor(numbers)).all():
            raise ValueError(f'{col} must contain whole numbers')
    if frame['TRANSACTION_ID'].duplicated().any():
        raise ValueError('Transaction identifiers must be unique')
    if not frame['TX_FRAUD'].isin([0, 1]).all():
        raise ValueError('Fraud labels must be 0 or 1')
    if not frame['TX_FRAUD_SCENARIO'].isin([0, 1, 2, 3]).all():
        raise ValueError('Unknown simulator scenario')
    if not ((frame['TX_FRAUD'] == 0) == (frame['TX_FRAUD_SCENARIO'] == 0)).all():
        raise ValueError('Fraud labels and simulator scenarios disagree')
    elapsed = (timestamps - timestamps.iloc[0].normalize()).dt.total_seconds()
    if not np.array_equal(elapsed.to_numpy(), frame['TX_TIME_SECONDS'].to_numpy()):
        raise ValueError('Timestamp and elapsed seconds disagree')
    if not np.array_equal((frame['TX_TIME_SECONDS']//86400).to_numpy(), frame['TX_TIME_DAYS'].to_numpy()):
        raise ValueError('Elapsed day and seconds disagree')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--customers', type=int, default=1000)
    parser.add_argument('--terminals', type=int, default=5000)
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--start-date', default='2026-01-01')
    parser.add_argument('--radius', type=float, default=5)
    parser.add_argument('--output', type=Path, default=ROOT/'data/raw')
    args = parser.parse_args()
    if args.customers < 3 or args.terminals < 2 or args.days < 2 or not np.isfinite(args.radius) or args.radius <= 0:
        parser.error('Need >=3 customers, >=2 terminals, >=2 days, and positive finite radius')
    try:
        start = pd.Timestamp(args.start_date)
        if pd.isna(start) or start.tzinfo is not None or start != start.normalize():
            raise ValueError()
    except (ValueError, TypeError):
        parser.error('start-date must be a valid timezone-free calendar date')
    source = ROOT/'third_party/handbook/simulator.py'
    spec = importlib.util.spec_from_file_location('handbook_simulator', source)
    simulator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulator)
    customers, terminals, frame = simulator.generate_dataset(
        n_customers=args.customers, n_terminals=args.terminals, nb_days=args.days,
        start_date=start.strftime('%Y-%m-%d'), r=args.radius)
    frame = simulator.add_frauds(customers, terminals, frame)
    validate_transactions(frame)
    if frame['TX_FRAUD'].nunique() != 2:
        raise ValueError('This configuration must generate both genuine and fraudulent records')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'transactions.csv'
    frame[REQUIRED].to_csv(path, index=False, date_format='%Y-%m-%dT%H:%M:%S', float_format='%.2f', lineterminator='\n')
    # Validate the persisted representation, not only the in-memory frame.
    saved = pd.read_csv(path)
    validate_transactions(saved)
    daily = frame.groupby('TX_TIME_DAYS')['TX_FRAUD'].agg(['count', 'sum'])
    metadata = {
        'synthetic': True,
        'configuration': {'customers':args.customers, 'terminals':args.terminals,
                          'days':args.days, 'start_date':start.strftime('%Y-%m-%d'), 'radius':args.radius},
        'randomness': 'Upstream fixed seeds: customer profiles 0, terminal profiles 1; transaction seeds by customer ID; fraud seeds by day.',
        'versions': {'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__},
        'source': json.loads((ROOT/'third_party/handbook/provenance.json').read_text()),
        'rows':len(frame), 'fraud_count':int(frame['TX_FRAUD'].sum()),
        'fraud_rate':float(frame['TX_FRAUD'].mean()),
        'observed_customers':int(frame['CUSTOMER_ID'].nunique()),
        'observed_terminals':int(frame['TERMINAL_ID'].nunique()),
        'time_range':[str(frame['TX_DATETIME'].min()),str(frame['TX_DATETIME'].max())],
        'amount_quantiles': {str(k):float(v) for k,v in frame['TX_AMOUNT'].quantile([0,.5,.95,.99,1]).items()},
        'fraud_scenario_counts':{str(k):int(v) for k,v in frame['TX_FRAUD_SCENARIO'].value_counts().sort_index().items()},
        'daily_counts': [{'day':int(i),'transactions':int(row['count']),'frauds':int(row['sum'])} for i,row in daily.iterrows()],
        'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'model_input_warning':'TX_FRAUD is a target; TX_FRAUD_SCENARIO is diagnostic only, never a feature.'
    }
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:metadata[k] for k in ['rows','fraud_count','fraud_rate','time_range','csv_sha256']},indent=2))
    print('Saved transactions.csv and metadata.json; data stays outside Git.')

if __name__ == '__main__':
    main()
