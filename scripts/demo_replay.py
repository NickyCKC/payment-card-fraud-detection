"""Replay a separate synthetic fixture through the API; never reads final data."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import heapq
import json
import time
from pathlib import Path
import platform
import os

import httpx
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

from scripts.decision_policy import ROOT,verify_policy,digest
from scripts.history_features import replay_features
from scripts.run_baselines import features


def fixture(groups=240,seed=71):
    """Deterministic demo events, not a fraud-performance benchmark dataset."""
    rng = np.random.default_rng(seed)
    output = []
    identifier = 1_000_000
    for i in range(groups):
        stamp = pd.Timestamp('2026-04-01')+pd.Timedelta(hours=i*3)
        for j in range(2 if i%20==0 else 1):
            output.append({'TRANSACTION_ID':identifier,'TX_DATETIME':stamp,
                'CUSTOMER_ID':int(rng.integers(0,12)),'TERMINAL_ID':int(rng.integers(0,5)),
                'TX_AMOUNT':float(round(rng.uniform(5,200)*(4 if i%17==0 else 1),2)),
                'TX_FRAUD':int((i%17==0) or (i%7==0))})
            identifier += 1
    return pd.DataFrame(output)


def requests_for(frame):
    """Interleave explicit label arrivals and full transaction timestamp groups."""
    pending = []
    for stamp,group in frame.groupby('TX_DATETIME',sort=False):
        while pending and pending[0][0] <= stamp:
            available,identifier,label = heapq.heappop(pending)
            yield '/labels',{'request_id':f'label-{identifier}','observed_at':available.isoformat(),
                'outcomes':[{'transaction_id':identifier,'is_fraud':label}]}
        records = [{'transaction_id':int(row.TRANSACTION_ID),'timestamp':stamp.isoformat(),
                    'customer_id':int(row.CUSTOMER_ID),'terminal_id':int(row.TERMINAL_ID),
                    'amount':float(row.TX_AMOUNT)} for row in group.itertuples(index=False)]
        yield '/score',{'request_id':f'group-{int(group.iloc[0].TRANSACTION_ID)}','transactions':records}
        for row in group.itertuples(index=False):
            heapq.heappush(pending,(stamp+pd.Timedelta(days=7),int(row.TRANSACTION_ID),int(row.TX_FRAUD)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8000')
    parser.add_argument('--groups',type=int,default=240)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/api-demo')
    args = parser.parse_args()
    if not 1 <= args.groups <= 1000:
        parser.error('groups must be between 1 and 1000')
    latencies,processing,predictions = [],[],[]
    frame = fixture(args.groups)
    with httpx.Client(base_url=args.url,timeout=30,trust_env=False) as client:
        status = client.get('/status').raise_for_status().json()
        if status['transactions']:
            raise SystemExit('Use an empty demo database; choose a new FRAUD_DB_PATH and restart the service.')
        for route,payload in requests_for(frame):
            before = time.perf_counter_ns()
            response = client.post(route,json=payload)
            elapsed = (time.perf_counter_ns()-before)/1_000_000
            response.raise_for_status()
            result = response.json()
            if route=='/score':
                latencies.append(elapsed)
                processing.append(result['processing_ms'])
                predictions.extend(result['results'])
                if len(latencies)%40==0:
                    print(f"{len(latencies)} groups scored; last decision: {result['results'][-1]['decision']}",flush=True)
        summary = {'status':client.get('/status').json(),
            'score_request_calls':len(latencies),'warmup_calls_excluded':min(20,len(latencies)),
            'client_score_request_p50_ms':float(np.percentile(latencies[20:] or latencies,50)),
            'client_score_request_p95_ms':float(np.percentile(latencies[20:] or latencies,95)),
            'server_processing_p50_ms':float(np.percentile(processing[20:] or processing,50)),
            'server_processing_p95_ms':float(np.percentile(processing[20:] or processing,95)),
            'scope':'loopback HTTP scoring through receipt of response body; excludes client JSON decoding; includes feature/state work and SQLite commit; occasional simultaneous groups; descriptive demo only',
            'fixture':{'groups':args.groups,'seed':71,'interval_hours':3,'simultaneous_every_groups':20},
            'hardware':{'processor':platform.processor(),'logical_cpus':os.cpu_count(),
                        'os':platform.system()+' '+platform.release()},
            'service_versions':{name:__import__('importlib.metadata',fromlist=['version']).version(name)
                                for name in ['fastapi','uvicorn','pydantic','starlette','httpx']}}
    policy = verify_policy()
    base = features(frame)
    base.index = frame['TRANSACTION_ID']
    matrix = base.join(replay_features(frame)).loc[:,policy['features']]
    for row in predictions:
        np.testing.assert_allclose([row['features'][key] for key in matrix.columns],
                                   matrix.loc[row['transaction_id']].to_numpy(),rtol=0,atol=1e-10)
    with threadpool_limits(limits=1):
        scores = joblib.load(ROOT/policy['model_path']).predict_proba(matrix.to_numpy())[:,1]
    np.testing.assert_array_equal(scores,[row['score'] for row in predictions])
    summary['online_offline_features_match'] = True
    summary['online_offline_scores_identical'] = True
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'predictions.json').write_text(json.dumps(predictions,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    summary['prediction_sha256'] = digest(args.output/'predictions.json')
    (args.output/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
