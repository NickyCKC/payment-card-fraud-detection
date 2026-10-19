"""Retain the selected existing model, verify score consistency, and measure local inference."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import platform
import shutil
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import select_original_card_solution as selection
from scripts import original_card_candidate as scoring
from scripts.report_forest_leaf_experiment import checked_vector

base, temporal, ROOT = selection.base, selection.temporal, selection.ROOT


def main():
    recommendation = ROOT / 'docs/solution-selection-results.json'
    chosen = json.loads(recommendation.read_text(encoding='utf-8'))
    if (chosen['selected'] != selection.rank_candidates(chosen['candidates'])[0] or
            chosen['selected'] != 'forest_time_cycle' or chosen['source_code_sha256'] !=
            base.digest(ROOT / 'scripts/select_original_card_solution.py')):
        raise ValueError('Recommendation changed')
    for relative, fingerprint in chosen['input_files_sha256'].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or base.digest(path) != fingerprint:
            raise ValueError(f'Comparison source changed: {relative}')
    _, _, frame, matrix, windows, current = temporal.load_inputs()
    source = ROOT / 'reports/forest-time-views'
    report = json.loads((source / 'results.json').read_text(encoding='utf-8'))
    base.require_identity(report['identity']['temporal_identity'], current)
    selection.verify_bound_sources(report['identity'])
    window, name = 'window_3', chosen['selected']
    parts = windows[window]
    record = report['windows'][window]['models'][name]
    checkpoint = base.checked_checkpoint(source / window, name, temporal.checkpoint_identity(report['identity'], window))
    threshold = temporal.primary(checkpoint['validation'], selection.TARGET)['threshold']
    if threshold is None:
        raise ValueError('Selected candidate has no alerts')
    source_model = source / window / f'{name}.joblib'
    relative_model = 'models/original-card-candidate-v1/model.joblib'
    destination = ROOT / relative_model
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_hash = checkpoint['artifact_hashes']['.joblib']
    if destination.exists():
        if scoring.digest(destination) != expected_hash:
            raise ValueError('Retained candidate already exists with different content')
    else:
        shutil.copy2(source_model, destination)
    policy = {'candidate_id': 'original-card-candidate-v1', 'scope': 'Explored original-card benchmark candidate; no live-payment deployment',
        'model_path': relative_model, 'threshold': threshold, 'comparison': '>=',
        'ordered_inputs': scoring.INPUT_COLUMNS, 'versions': scoring.versions(),
        'score_semantics': 'Uncalibrated class-weighted forest score; review flag is simulated',
        'time_semantics': 'Seconds since dataset start; 86400-second phase is not verified local hour-of-day',
        'source': {'run': 'reports/forest-time-views', 'window': window, 'model': name,
            'checkpoint_sha256': base.digest(source / window / f'{name}.json'),
            'selection_sha256': base.digest(recommendation)},
        'rows': {partition: len(indices) for partition, indices in parts.items()},
        'files_sha256': {relative_model: expected_hash, **{relative: scoring.digest(ROOT / relative) for relative in
            ['scripts/time_representation.py', 'scripts/original_card_candidate.py']}}}
    policy_path = ROOT / scoring.POLICY
    if policy_path.exists() and json.loads(policy_path.read_text(encoding='utf-8')) != policy:
        raise ValueError('Retained policy already exists with different metadata; version changes explicitly')
    if not policy_path.exists():
        base.write_json(policy_path, policy)
    candidate = scoring.load_candidate()
    y = frame.Class.to_numpy()[parts['evaluation']]
    saved_scores = checked_vector(source / window, name, 'evaluation', parts['evaluation'], y,
        record['evaluation_scores_sha256'])
    with threadpool_limits(limits=1):
        predicted = candidate.model.predict_proba(matrix[parts['evaluation']])[:, 1]
    np.testing.assert_array_equal(predicted, saved_scores)
    np.testing.assert_array_equal(predicted >= threshold, saved_scores >= threshold)

    rng = np.random.default_rng(42)
    validation = matrix[parts['validation']]
    batches = [np.ascontiguousarray(validation[[i]]) for i in rng.integers(0, len(validation), size=300)]
    payloads = [{column: float(value) for column, value in zip(scoring.INPUT_COLUMNS, batch[0])} for batch in batches]
    samples = {'pipeline': [], 'validated_scoring_call': []}
    with threadpool_limits(limits=1):
        for batch, payload in zip(batches[:20], payloads[:20]):
            candidate.model.predict_proba(batch)
            candidate.score(payload)
        for round_number in range(3):
            for index in range(round_number * 100, (round_number + 1) * 100):
                # Alternate order to avoid systematically giving one measurement the warmer cache.
                for kind in (['pipeline', 'validated_scoring_call'] if index % 2 else ['validated_scoring_call', 'pipeline']):
                    started = time.perf_counter_ns()
                    if kind == 'pipeline':
                        candidate.model.predict_proba(batches[index])
                    else:
                        candidate.score(payloads[index])
                    samples[kind].append((time.perf_counter_ns() - started) / 1_000_000)
    timings = {kind: {'calls': len(values), 'p50_ms': float(np.percentile(values, 50)),
        'p95_ms': float(np.percentile(values, 95))} for kind, values in samples.items()}
    bundle = ROOT / 'models/exports/original-card-candidate-v1.zip'
    bundle.parent.mkdir(parents=True, exist_ok=True)
    members = [relative_model, scoring.POLICY, 'scripts/original_card_candidate.py', 'scripts/time_representation.py',
        'requirements.txt', 'LICENSE', 'THIRD_PARTY_NOTICES.md']
    if not bundle.exists():
        with zipfile.ZipFile(bundle, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for relative in members:
                archive.write(ROOT / relative, relative)
    with zipfile.ZipFile(bundle) as archive:
        if set(archive.namelist()) != set(members) or archive.testzip() is not None:
            raise ValueError('Candidate bundle contents disagree')
        for relative in members:
            archived, current_bytes = archive.read(relative), (ROOT / relative).read_bytes()
            if relative != relative_model:
                archived, current_bytes = archived.replace(b'\r\n', b'\n'), current_bytes.replace(b'\r\n', b'\n')
            if archived != current_bytes:
                raise ValueError(f'Candidate bundle content changed: {relative}')
    output = {'candidate_id': policy['candidate_id'],
        'preparation_source_sha256': base.digest(ROOT / 'scripts/prepare_original_card_candidate.py'),
        'policy_sha256': base.digest(policy_path),
        'model_sha256': expected_hash, 'bundle_path': str(bundle.relative_to(ROOT)), 'bundle_sha256': base.digest(bundle),
        'consistency_replay': {'scope': 'Previously observed window_3 scores only; not a new accuracy assessment',
            'rows': len(y), 'all_scores_bit_identical': True, 'all_review_flags_identical': True},
        'single_retained_model_observed_result': temporal.primary(record['evaluation'], selection.TARGET),
        'recipe_three_refit_observed_result': chosen['candidates'][name],
        'timing': {'system': platform.platform(), 'processor': platform.processor(), 'versions': scoring.versions(),
            'forest_jobs': 1, 'numerical_threads': 1, 'rows_per_call': 1, 'rounds': 3, 'warmup_calls_per_kind': 20,
            'samples_from': 'existing window_3 validation numeric inputs', 'measurements': timings,
            'exclusions': 'Model/checksum loading, JSON parsing/serialization, HTTP, networking, history/state, and durable writes'},
        'new_training': False, 'original_final_evaluator_invoked': False}
    base.write_json(ROOT / 'docs/retained-candidate-results.json', output)
    print(json.dumps({'consistency_replay': output['consistency_replay'], 'timing': timings}))


if __name__ == '__main__':
    main()
