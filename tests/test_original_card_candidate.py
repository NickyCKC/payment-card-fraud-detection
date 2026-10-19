"""Strict input semantics, inclusive frozen thresholds, and pre-load integrity guards."""
# SPDX-License-Identifier: GPL-3.0-only
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts import original_card_candidate as subject


class OriginalCardCandidateTests(unittest.TestCase):
    def payment(self):
        return {name: float(index) for index, name in enumerate(subject.INPUT_COLUMNS)}

    def test_json_key_order_is_reordered_to_frozen_feature_order(self):
        payment = dict(reversed(list(self.payment().items())))
        np.testing.assert_array_equal(subject.input_matrix(payment), np.arange(30).reshape(1, -1))

    def test_rejects_labels_missing_inputs_strings_booleans_nonfinite_and_negative_values(self):
        for updates in [{'Class': 1}, {'V1': '1'}, {'V1': True}, {'Amount': -1}, {'Time': -1}, {'V1': float('nan')}]:
            with self.assertRaises(ValueError):
                subject.input_matrix({**self.payment(), **updates})
        missing = self.payment()
        missing.pop('Time')
        for payload in [missing, [], 'invalid']:
            with self.assertRaises(ValueError):
                subject.input_matrix(payload)

    def test_threshold_equality_flags_for_review(self):
        class Model:
            def predict_proba(self, matrix):
                return np.array([[.75, .25], [.751, .249]])
        candidate = subject.Candidate({'candidate_id': 'test', 'threshold': .25}, Model())
        result = candidate.score([self.payment(), self.payment()])
        self.assertEqual([row['flagged_for_review'] for row in result], [True, False])

    def test_changed_model_is_rejected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'configs').mkdir()
            model = root / 'model.joblib'
            model.write_bytes(b'original')
            for name in ['time_representation.py', 'original_card_candidate.py']:
                (root / 'scripts').mkdir(exist_ok=True)
                (root / 'scripts' / name).write_text('fixture', encoding='utf-8')
            policy = {'candidate_id': 'original-card-candidate-v1', 'comparison': '>=', 'threshold': .25,
                'ordered_inputs': subject.INPUT_COLUMNS, 'versions': subject.versions(), 'model_path': 'model.joblib',
                'files_sha256': {name: subject.digest(root / name) for name in
                    ['model.joblib', 'scripts/time_representation.py', 'scripts/original_card_candidate.py']}}
            (root / subject.POLICY).write_text(json.dumps(policy), encoding='utf-8')
            model.write_bytes(b'changed')
            with patch.object(subject.joblib, 'load') as load:
                with self.assertRaises(ValueError):
                    subject.load_candidate(root)
                load.assert_not_called()
