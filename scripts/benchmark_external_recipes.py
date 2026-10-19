"""Read-only single-row pipeline timing for the retained reference and new source recipes."""
# SPDX-License-Identifier: GPL-3.0-only
import importlib.metadata
import json
import platform
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import run_external_recipe_transfer as transfer

base, temporal, ROOT = transfer.base, transfer.temporal, transfer.ROOT


def main():
    reviewed_path = ROOT / 'docs/external-recipe-transfer-results.json'
    reviewed = json.loads(reviewed_path.read_text(encoding='utf-8'))
    portability_path = ROOT / 'docs/external-model-portability-results.json'
    portability = json.loads(portability_path.read_text(encoding='utf-8'))
    if portability['source_report_sha256'] != base.digest(reviewed_path):
        raise ValueError('Portable model source report changed')
    _, _, _, matrix, windows, current = temporal.load_inputs()
    base.require_identity(reviewed['identity']['temporal_identity'], current)
    for name, fingerprint in reviewed['identity']['source_hashes'].items():
        if base.digest(ROOT / name) != fingerprint:
            raise ValueError('Recipe implementation changed after evaluation')
    for name, version in reviewed['identity']['external_versions'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('External library version changed')
    window = 'window_3'
    models, hashes = {}, {}
    for name, record in reviewed['windows'][window]['models'].items():
        directory = (ROOT / reviewed['identity']['protocol']['reference_run'] if name == 'forest_time_cycle'
                     else transfer.OUTPUT)
        expected = record['fitted_artifact_hashes']['.joblib']
        path = directory / window / f'{name}.joblib'
        if name != 'forest_time_cycle':
            portable = portability['models'][window][name]
            if portable['source_sha256'] != expected:
                raise ValueError('Portable model differs from reviewed source')
            path = ROOT / portable['portable_path']
            expected = portable['portable_sha256']
        if base.digest(path) != expected:
            raise ValueError('Model differs from the audited recipe')
        models[name] = joblib.load(path)
        hashes[name] = expected
    validation = matrix[windows[window]['validation']]
    rng = np.random.default_rng(42)
    batches = [np.ascontiguousarray(validation[[i]]) for i in rng.integers(0, len(validation), size=100)]
    samples = {name: [] for name in models}
    with threadpool_limits(limits=1):
        for model in models.values():
            for batch in batches[:10]:
                model.predict_proba(batch)
        for batch in batches:
            for name in rng.permutation(list(models)):
                started = time.perf_counter_ns()
                models[name].predict_proba(batch)
                samples[name].append((time.perf_counter_ns() - started) / 1_000_000)
    result = {'scope': 'Local inference feasibility; no HTTP or production latency claim',
        'source_report_sha256': base.digest(reviewed_path), 'model_sha256': hashes,
        'portability_evidence_sha256': base.digest(portability_path),
        'conditions': {'system': platform.platform(), 'processor': platform.processor(),
            'python': platform.python_version(), 'external_versions': reviewed['identity']['external_versions'],
            'single_row_numeric_inputs': True, 'forest_prediction_jobs': 1, 'catboost_prediction_threads': 1,
            'numerical_threads': 1, 'warmups_per_model': 10, 'timed_calls_per_model': 100,
            'input_source': 'existing window_3 validation numeric matrices, sampled with seed 42',
            'ordering': 'same inputs per model, interleaved randomized model order',
            'includes': 'Recipe-specific row statistics, selected-column/scaler or daily-phase transform plus classifier',
            'excludes': 'Loading, checksum verification, JSON handling, HTTP/network, history/state and durable writes'},
        'measurements': {name: {'calls': len(values), 'p50_ms': float(np.percentile(values, 50)),
                              'p95_ms': float(np.percentile(values, 95))} for name, values in samples.items()},
        'source_code_sha256': base.digest(ROOT / 'scripts/benchmark_external_recipes.py')}
    base.write_json(ROOT / 'docs/external-recipe-latency-results.json', result)
    print(json.dumps(result['measurements']))


if __name__ == '__main__':
    main()
