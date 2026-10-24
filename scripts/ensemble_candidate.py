"""Score the retained unanimous ensemble with its unchanged last-window member cutoffs."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import joblib
import numpy as np
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from scripts.original_card_candidate import digest as core_digest, input_matrix, versions as core_versions
from scripts.time_representation import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
POLICY = 'configs/ensemble_candidate.json'
SEEDS = [42, 7, 19]
BOUND_SOURCE = ['scripts/ensemble_candidate.py', 'scripts/original_card_candidate.py',
    'scripts/time_representation.py', 'requirements-ensemble.txt']


def digest(path):
    path = Path(path)
    if path.suffix == '.txt':
        return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return core_digest(path)


def versions():
    return {**core_versions(), 'catboost': importlib.metadata.version('catboost')}


class EnsembleCandidate:
    def __init__(self, policy, forests, catboost):
        self.policy, self.forests, self.catboost = policy, forests, catboost

    def score(self, rows):
        matrix = input_matrix(rows)
        with threadpool_limits(limits=1):
            forest = np.stack([m.predict_proba(matrix)[:, 1] for m in self.forests])
            cat = self.catboost.predict_proba(matrix, thread_count=1)[:, 1]
        if (forest.shape != (3, len(matrix)) or cat.shape != (len(matrix),) or
                not np.isfinite(forest).all() or not np.isfinite(cat).all() or
                np.any((forest < 0) | (forest > 1)) or np.any((cat < 0) | (cat > 1))):
            raise ValueError('Model produced invalid ranking scores')
        members = .75 * forest + .25 * cat
        thresholds = self.policy['member_thresholds']
        flags = np.stack([np.zeros(len(matrix), dtype=bool) if t is None else s >= t
            for s,t in zip(members, thresholds)])
        return [{'policy': self.policy['candidate_id'], 'forest_seeds': SEEDS,
            'member_scores': [float(v) for v in members[:, i]], 'member_thresholds': thresholds,
            'member_votes': [bool(v) for v in flags[:, i]], 'votes': int(flags[:, i].sum()),
            'votes_required': 3, 'decision': 'review' if flags[:, i].all() else 'approve',
            'score_semantics': 'Uncalibrated member ranking scores; votes are counts, not probabilities'}
            for i in range(len(matrix))]


def load_ensemble(root=ROOT):
    root = Path(root).resolve()
    policy = json.loads((root / POLICY).read_text(encoding='utf-8'))
    expected_models = [f'models/ensemble-candidate-v1/forest_{s}.joblib' for s in SEEDS]
    cat_path = 'models/ensemble-candidate-v1/catboost.cbm'
    thresholds = policy.get('member_thresholds', [])
    if (policy.get('candidate_id') != 'original-card-unanimous-v1' or policy.get('versions') != versions() or
            policy.get('ordered_inputs') != INPUT_COLUMNS or policy.get('forest_seeds') != SEEDS or
            policy.get('forest_models') != expected_models or policy.get('catboost_model') != cat_path or
            policy.get('weights') != [.75, .25] or policy.get('votes_required') != 3 or
            policy.get('comparison') != '>=' or len(thresholds) != 3 or
            any(t is not None and (isinstance(t, bool) or not isinstance(t, (int, float)) or
                not math.isfinite(t) or not 0 <= t <= 1) for t in thresholds)):
        raise ValueError('Ensemble policy, schema, model order, thresholds or runtime changed')
    required = set(BOUND_SOURCE + expected_models + [cat_path])
    if set(policy.get('files_sha256', {})) != required:
        raise ValueError('Incomplete ensemble integrity manifest')
    for relative, fingerprint in policy['files_sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or digest(path) != fingerprint:
            raise ValueError(f'Ensemble artifact changed: {relative}')
    forests = [joblib.load(root / path) for path in expected_models]
    for seed, model in zip(SEEDS, forests):
        view, classifier = model.named_steps['time_view'], model.named_steps['classifier']
        expected = {'n_estimators': 300, 'min_samples_leaf': 5, 'class_weight': 'balanced',
            'random_state': seed, 'max_features': 'sqrt', 'n_jobs': 1, 'bootstrap': True}
        if (model.n_features_in_ != 30 or list(model.classes_) != [0, 1] or view.mode != 'cycle' or
                view.period_seconds != 86400 or any(classifier.get_params()[k] != v for k,v in expected.items())):
            raise ValueError('Forest does not match the retained ensemble recipe')
    cat = CatBoostClassifier()
    cat.load_model(str(root / cat_path))
    params = cat.get_all_params()
    if cat.tree_count_ != 500 or params['depth'] != 12 or params['random_seed'] != 2018 or list(cat.classes_) != [0, 1]:
        raise ValueError('CatBoost does not match the retained ensemble recipe')
    return EnsembleCandidate(policy, forests, cat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = load_ensemble().score(json.loads(args.input.read_text(encoding='utf-8')))
    content = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    else:
        print(content, end='')


if __name__ == '__main__':
    main()
