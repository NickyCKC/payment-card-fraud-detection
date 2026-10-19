"""Load and score the separately retained original-card candidate; no training or service mutation."""
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import hashlib
import json
import math
import numbers
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn

from scripts.time_representation import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
POLICY = 'configs/original_card_candidate.json'


def digest(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix in {'.py', '.json'}:
        content = content.replace(b'\r\n', b'\n')
    return hashlib.sha256(content).hexdigest()


def versions():
    return {'python': platform.python_version(), 'numpy': np.__version__,
        'scikit-learn': sklearn.__version__, 'joblib': joblib.__version__}


def input_matrix(rows):
    records = [rows] if isinstance(rows, dict) else rows
    if not isinstance(records, list) or not records:
        raise ValueError('Provide a payment feature object or a nonempty list of objects')
    values = []
    for record in records:
        if not isinstance(record, dict) or set(record) != set(INPUT_COLUMNS):
            raise ValueError('Require exactly Time, V1 through V28, and Amount; no labels or IDs')
        row = []
        for column in INPUT_COLUMNS:
            value = record[column]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
                raise ValueError(f'{column} must be a finite number')
            try:
                value = float(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f'{column} must be a finite number') from error
            if not math.isfinite(value):
                raise ValueError(f'{column} must be a finite number')
            row.append(value)
        if row[0] < 0 or row[-1] < 0:
            raise ValueError('Time and Amount must be nonnegative')
        values.append(row)
    return np.asarray(values, dtype=np.float64)


class Candidate:
    def __init__(self, policy, model):
        self.policy = policy
        self.model = model

    def score(self, rows):
        matrix = input_matrix(rows)
        scores = self.model.predict_proba(matrix)[:, 1]
        return [{'policy': self.policy['candidate_id'], 'risk_score': float(score),
            'threshold': self.policy['threshold'], 'flagged_for_review': bool(score >= self.policy['threshold'])}
            for score in scores]


def load_candidate(root=ROOT):
    root = Path(root).resolve()
    policy = json.loads((root / POLICY).read_text(encoding='utf-8'))
    if (policy['candidate_id'] != 'original-card-candidate-v1' or policy['comparison'] != '>=' or
            policy['ordered_inputs'] != INPUT_COLUMNS or policy['versions'] != versions() or
            not isinstance(policy['threshold'], (float, int)) or isinstance(policy['threshold'], bool) or
            not math.isfinite(policy['threshold']) or not 0 <= policy['threshold'] <= 1):
        raise ValueError('Candidate policy, input schema, threshold, or runtime changed')
    required = {policy['model_path'], 'scripts/time_representation.py', 'scripts/original_card_candidate.py'}
    if set(policy['files_sha256']) != required:
        raise ValueError('Incomplete candidate integrity manifest')
    for relative, fingerprint in policy['files_sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or digest(path) != fingerprint:
            raise ValueError(f'Candidate artifact changed: {relative}')
    model = joblib.load(root / policy['model_path'])
    classifier = model.named_steps['classifier']
    view = model.named_steps['time_view']
    expected = {'n_estimators': 300, 'min_samples_leaf': 5, 'class_weight': 'balanced',
        'random_state': 42, 'max_features': 'sqrt', 'n_jobs': 1}
    if (model.n_features_in_ != 30 or list(model.classes_) != [0, 1] or view.mode != 'cycle' or
            view.period_seconds != 86400 or any(classifier.get_params()[k] != v for k, v in expected.items())):
        raise ValueError('Retained model does not match the selected recipe')
    return Candidate(policy, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='JSON object or array with the 30 original numeric inputs')
    parser.add_argument('--output', type=Path, help='Optional JSON output; defaults to stdout')
    args = parser.parse_args()
    result = load_candidate().score(json.loads(args.input.read_text(encoding='utf-8')))
    content = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    else:
        print(content, end='')


if __name__ == '__main__':
    main()
