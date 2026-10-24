"""Meaningful boundary checks for independent member votes and strict original-feature inputs."""
# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
try:
    from scripts import ensemble_candidate as subject
except ModuleNotFoundError:
    subject = None


class FixedScores:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def predict_proba(self, matrix, **kwargs):
        scores = np.broadcast_to(self.scores, (len(matrix),))
        return np.column_stack([1-scores, scores])


@unittest.skipIf(subject is None, 'Optional ensemble dependencies not installed')
class EnsembleCandidateTests(unittest.TestCase):
    def payload(self):
        return {c: 0.0 for c in subject.INPUT_COLUMNS}

    def test_inclusive_independent_votes_and_unanimity(self):
        policy = {'candidate_id': 'test', 'member_thresholds': [.75*.8]*3}
        forests = [FixedScores([.8,.4,.8]), FixedScores([.8,.8,.4]), FixedScores([.8,.8,.8])]
        candidate = subject.EnsembleCandidate(policy, forests, FixedScores(0))
        rows = candidate.score([self.payload() for _ in range(3)])
        self.assertEqual([r['votes'] for r in rows], [3,2,2])
        self.assertEqual([r['decision'] for r in rows], ['review','approve','approve'])
        candidate.policy['member_thresholds'][0] = None
        self.assertTrue(all(r['decision']=='approve' for r in candidate.score([self.payload()]*3)))

    def test_labels_bad_numbers_missing_fields_and_empty_input_are_rejected(self):
        good = self.payload()
        candidate = subject.EnsembleCandidate({'candidate_id':'test','member_thresholds':[.5]*3}, [FixedScores(.5)]*3, FixedScores(.5))
        for value in [[], {**good,'Class':1}, {**good,'V1':True}, {**good,'V2':float('nan')},
                {**good,'Amount':-1}, {**good,'Time':-1}, {k:v for k,v in good.items() if k!='V28'}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                candidate.score(value)

    def test_nonfinite_model_output_is_not_returned_as_a_decision(self):
        candidate = subject.EnsembleCandidate({'candidate_id':'test','member_thresholds':[.5]*3}, [FixedScores(.5)]*3, FixedScores(float('nan')))
        with self.assertRaises(ValueError):
            candidate.score(self.payload())

    def test_bad_manifest_fails_before_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'configs').mkdir()
            (root/subject.POLICY).write_text(json.dumps({'candidate_id':'other'}), encoding='utf-8')
            with patch.object(subject.joblib,'load') as load:
                with self.assertRaises(ValueError):
                    subject.load_ensemble(root)
                load.assert_not_called()
