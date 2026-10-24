"""Measure validated scorer calls and real loopback HTTP with durable writes; verify restart/retry."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time
import httpx
import numpy as np
from threadpoolctl import threadpool_limits
from scripts import ensemble_candidate as scoring
from scripts.run_temporal_common_benchmark import load_inputs

ROOT = scoring.ROOT


def stop(process):
    if process.poll() is None:
        if os.name=='nt':
            # The Windows venv interpreter may be a launcher with a real Python child.
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,check=False)
        else:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def start(port, database, log):
    environment = dict(os.environ, FRAUD_ENSEMBLE_DB_PATH=str(database))
    process = subprocess.Popen([sys.executable,'-m','uvicorn','service.ensemble_api:app',
        '--host','127.0.0.1','--port',str(port),'--workers','1','--no-access-log'],cwd=ROOT,
        env=environment,stdout=log,stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    started = time.perf_counter()
    try:
        while time.perf_counter()-started < 60:
            if process.poll() is not None:
                raise RuntimeError('Ensemble server exited; inspect reports/ensemble-http-server.log')
            try:
                response = httpx.get(f'http://127.0.0.1:{port}/health',timeout=.5)
                if response.status_code==200 and response.json().get('policy')=='original-card-unanimous-v1':
                    return process, time.perf_counter()-started, response.json()['process_id']
            except (httpx.HTTPError,ValueError):
                pass
            time.sleep(.1)
        raise TimeoutError('Server startup or response restoration exceeded 60 seconds')
    except Exception:
        stop(process)
        raise


def main():
    candidate = scoring.load_ensemble()
    _,_,_,matrix,windows,_ = load_inputs()
    rng = np.random.default_rng(42)
    indices = rng.choice(windows['window_3']['validation'],100,replace=False)
    payments = [{c:float(v) for c,v in zip(scoring.INPUT_COLUMNS,matrix[i])} for i in indices]
    with socket.socket() as allocated:
        allocated.bind(('127.0.0.1',0))
        port = allocated.getsockname()[1]
    parent = (ROOT/'reports').resolve()
    samples = {'validated_scorer_call':[], 'full_loopback_http':[], 'server_processing':[]}
    process = None
    with tempfile.TemporaryDirectory(prefix='ensemble-http-benchmark-',dir=parent) as folder:
        directory = Path(folder).resolve()
        if not directory.is_relative_to(parent):
            raise ValueError('Temporary benchmark escaped reports')
        with (parent/'ensemble-http-server.log').open('w',encoding='utf-8') as log:
            try:
                process, first_startup, initial_pid = start(port,directory/'state.sqlite',log)
                with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=20) as client, threadpool_limits(limits=1):
                    for i,payment in enumerate(payments[:10]):
                        candidate.score(payment)
                        client.post('/score',json={'request_id':f'warmup-{i}','payments':[payment]}).raise_for_status()
                    first_response = None
                    for round_number in range(3):
                        for i in range(10+round_number*30,40+round_number*30):
                            payload = {'request_id':f'measured-{i}','payments':[payments[i]]}
                            for kind in (['validated_scorer_call','full_loopback_http'] if i%2 else ['full_loopback_http','validated_scorer_call']):
                                started = time.perf_counter_ns()
                                if kind=='validated_scorer_call':
                                    expected = candidate.score(payments[i])
                                else:
                                    response = client.post('/score',json=payload)
                                    response.raise_for_status()
                                    result = response.json()
                                samples[kind].append((time.perf_counter_ns()-started)/1e6)
                            if result['results'] != expected or result['replayed']:
                                raise ValueError('HTTP output differs from offline scoring or was unexpectedly cached')
                            samples['server_processing'].append(result['processing_ms'])
                            if i==10:
                                first_response = result
                        print(f'Completed latency round {round_number+1}/3',flush=True)
                    before_restart = client.get('/status').json()
                stop(process)
                process, restart_seconds, restarted_pid = start(port,directory/'state.sqlite',log)
                if restarted_pid == initial_pid:
                    raise ValueError('Restart did not create a new server process')
                with httpx.Client(base_url=f'http://127.0.0.1:{port}',timeout=20) as client:
                    if client.get('/status').json()!=before_restart:
                        raise ValueError('Restart changed persisted totals')
                    retry = client.post('/score',json={'request_id':'measured-10','payments':[payments[10]]})
                    retry.raise_for_status()
                    if not retry.json()['replayed'] or retry.json()['results']!=first_response['results']:
                        raise ValueError('Restart retry changed the saved decision')
                    if client.get('/status').json()!=before_restart or before_restart['payments']!=100:
                        raise ValueError('Retry duplicated a persisted payment')
            finally:
                if process is not None:
                    stop(process)
    measurements = {kind:{'calls':len(values),'p50_ms':float(np.percentile(values,50)),
        'p95_ms':float(np.percentile(values,95))} for kind,values in samples.items()}
    output = {'candidate_id':candidate.policy['candidate_id'],'policy_sha256':scoring.digest(ROOT/scoring.POLICY),
        'source_code_sha256':scoring.digest(ROOT/'scripts/benchmark_ensemble_service.py'),
        'conditions':{'system':platform.platform(),'versions':scoring.versions(),'forests':3,'catboost_models':1,
            'forest_jobs':1,'catboost_threads':1,'numerical_threads':1,'rows_per_call':1,'rounds':3,
            'warmup_calls_per_kind':10,'calls_per_round_per_kind':30,'sequential_http_keepalive':True,
            'data':'Previously observed window-3 validation inputs; not new accuracy evidence'},
        'measurements':measurements,'startup_seconds':first_startup,'restart_and_100_response_replays_seconds':restart_seconds,
        'verification':{'all_90_measured_http_outputs_match_offline':True,'sqlite_writes_included':True,
            'fresh_request_ids_for_latency_samples':True,'restart_restored_100_payments':True,
            'retry_after_restart_cached_without_duplicate':True,'restart_used_new_server_process':True},
        'exclusions':'No TLS, remote network, production load, feature generation from raw card details or fresh accuracy assessment; model load excluded from per-call timings'}
    (ROOT/'docs/ensemble-serving-benchmark-results.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__ == '__main__':
    main()
