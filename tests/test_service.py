# SPDX-License-Identifier: GPL-3.0-only
import tempfile
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from scripts.demo_replay import fixture,requests_for
from scripts.history_features import replay_features
from scripts.run_baselines import features
from service.api import create_app
from service.engine import ScoringService,Conflict
from service.schemas import ScoreRequest,LabelRequest


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name)/'state.sqlite'
        self.client = TestClient(create_app(self.path))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.folder.cleanup()

    def score(self,identifier=1,stamp='2026-04-01T12:00:00',request_id='one'):
        return {'request_id':request_id,'transactions':[{'transaction_id':identifier,
            'timestamp':stamp,'customer_id':0,'terminal_id':0,'amount':50.}]}

    def test_api_replay_features_and_scores_match_frozen_offline_semantics(self):
        frame = fixture(180)
        observed = {}
        for route,payload in requests_for(frame):
            result = self.client.post(route,json=payload)
            self.assertEqual(result.status_code,200,result.text)
            for row in result.json().get('results',[]):
                observed[row['transaction_id']] = row
        expected_history = replay_features(frame)
        base = features(frame)
        base.index = frame['TRANSACTION_ID']
        service = self.client.app.state.service
        matrix = base.join(expected_history).loc[:,service.policy['features']]
        for identifier,row in matrix.iterrows():
            np.testing.assert_allclose([observed[identifier]['features'][k] for k in matrix.columns],row,rtol=0,atol=1e-10)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            scores = service.model.predict_proba(matrix.to_numpy())[:,1]
        np.testing.assert_array_equal([observed[i]['score'] for i in frame['TRANSACTION_ID']],scores)

    def test_identical_retry_is_cached_and_changed_payload_is_conflict(self):
        payload = self.score()
        first = self.client.post('/score',json=payload).json()
        retry = self.client.post('/score',json=payload).json()
        self.assertEqual(first['results'],retry['results'])
        self.assertTrue(retry['replayed'])
        self.assertEqual(self.client.get('/status').json()['transactions'],1)
        payload['transactions'][0]['amount'] = 99.
        self.assertEqual(self.client.post('/score',json=payload).status_code,409)

    def test_score_rejects_labels_invalid_numbers_and_unknown_fields(self):
        for change in [{'is_fraud':1},{'amount':-1},{'amount':'50'},{'transaction_id':True},
                       {'timestamp':'2026-04-01T12:00:00Z'},{'timestamp':'9999-01-01'}]:
            payload = self.score()
            payload['transactions'][0].update(change)
            self.assertEqual(self.client.post('/score',json=payload).status_code,422)
        self.assertEqual(self.client.get('/status').json()['transactions'],0)

    def test_out_of_order_and_separate_simultaneous_payments_rejected(self):
        self.assertEqual(self.client.post('/score',json=self.score()).status_code,200)
        self.assertEqual(self.client.post('/score',json=self.score(2,request_id='two')).status_code,409)
        self.assertEqual(self.client.post('/score',json=self.score(3,'2026-03-31T12:00:00','three')).status_code,409)

    def test_unknown_outcomes_do_not_become_genuine_labels(self):
        self.client.post('/score',json=self.score())
        response = self.client.post('/score',json=self.score(2,'2026-04-10T12:00:00','two')).json()
        self.assertEqual(response['results'][0]['features']['terminal_known_count_14d'],0)

    def test_delayed_label_boundary_and_conflicting_outcome(self):
        self.client.post('/score',json=self.score())
        payload = {'request_id':'label','observed_at':'2026-04-08T12:00:00',
                   'outcomes':[{'transaction_id':1,'is_fraud':1}]}
        early = {**payload,'observed_at':'2026-04-07T12:00:00'}
        self.assertEqual(self.client.post('/labels',json=early).status_code,409)
        self.assertEqual(self.client.post('/labels',json=payload).status_code,200)
        exact = self.client.post('/score',json=self.score(2,'2026-04-08T12:00:00','two')).json()
        self.assertEqual(exact['results'][0]['features']['terminal_known_count_14d'],0)
        next_result = self.client.post('/score',json=self.score(3,'2026-04-08T12:00:01','three')).json()
        self.assertEqual(next_result['results'][0]['features']['terminal_known_fraud_rate_14d'],1)
        changed = {**payload,'request_id':'changed','outcomes':[{'transaction_id':1,'is_fraud':0}]}
        self.assertEqual(self.client.post('/labels',json=changed).status_code,409)

    def test_restart_recovers_history_and_original_retry_response(self):
        payload = self.score()
        first = self.client.post('/score',json=payload).json()
        self.client.__exit__(None,None,None)
        self.client = TestClient(create_app(self.path))
        self.client.__enter__()
        retry = self.client.post('/score',json=payload).json()
        self.assertEqual(retry['results'],first['results'])
        self.assertTrue(retry['replayed'])
        second = self.client.post('/score',json=self.score(2,'2026-04-02T12:00:00','two')).json()
        self.assertEqual(second['results'][0]['features']['customer_count_1d'],1)

    def test_prediction_and_database_failures_leave_state_unchanged(self):
        service = self.client.app.state.service
        request = ScoreRequest.model_validate(self.score())
        with patch.object(service.model,'predict_proba',side_effect=RuntimeError('injected prediction failure')):
            with self.assertRaises(RuntimeError): service.execute('score',request)
        self.assertEqual(service.status()['transactions'],0)
        with patch.object(service.store,'append',side_effect=sqlite3.OperationalError('injected commit failure')):
            with self.assertRaises(sqlite3.OperationalError): service.execute('score',request)
        self.assertEqual(service.status()['transactions'],0)
        result = service.execute('score',request)
        self.assertFalse(result['replayed'])

    def test_second_process_owner_is_rejected(self):
        with self.assertRaises((OSError,ValueError)):
            ScoringService(self.path)

    def test_restart_preserves_reported_outcomes_and_delay_queue(self):
        self.client.post('/score',json=self.score())
        payload = {'request_id':'label','observed_at':'2026-04-08T12:00:00',
                   'outcomes':[{'transaction_id':1,'is_fraud':1}]}
        self.client.post('/labels',json=payload).raise_for_status()
        self.client.__exit__(None,None,None)
        self.client = TestClient(create_app(self.path))
        self.client.__enter__()
        retry = self.client.post('/labels',json=payload).json()
        self.assertTrue(retry['replayed'])
        result = self.client.post('/score',json=self.score(2,'2026-04-08T12:00:01','two')).json()
        self.assertEqual(result['results'][0]['features']['terminal_known_fraud_rate_14d'],1)
        self.assertEqual(self.client.get('/status').json()['reported_outcomes'],1)

    def test_dashboard_and_recent_decisions_are_available(self):
        page = self.client.get('/')
        self.assertEqual(page.status_code,200)
        self.assertIn('Payment Card Fraud Detection',page.text)
        self.assertIn('Report an outcome',page.text)
        self.client.post('/score',json=self.score()).raise_for_status()
        recent = self.client.get('/recent').json()
        self.assertEqual(recent[0]['transaction_id'],1)
        self.assertIsNone(recent[0]['reported_outcome'])

    def test_unavailable_storage_returns_503_and_can_retry(self):
        service = self.client.app.state.service
        with patch.object(service.store,'append',side_effect=sqlite3.OperationalError('injected')):
            self.assertEqual(self.client.post('/score',json=self.score()).status_code,503)
        self.assertEqual(self.client.get('/status').json()['transactions'],0)
        self.assertEqual(self.client.post('/score',json=self.score()).status_code,200)

    def test_sqlite_insert_failure_rolls_back_event_and_memory(self):
        service = self.client.app.state.service
        service.store.db.execute("CREATE TRIGGER reject_event BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT,'injected write failure'); END")
        self.assertEqual(self.client.post('/score',json=self.score()).status_code,503)
        self.assertEqual(service.store.db.execute('SELECT count(*) FROM events').fetchone()[0],0)
        self.assertEqual(service.status()['transactions'],0)
        service.store.db.execute('DROP TRIGGER reject_event')
        self.assertEqual(self.client.post('/score',json=self.score()).status_code,200)

    def test_concurrent_identical_requests_commit_once(self):
        service = self.client.app.state.service
        payload = ScoreRequest.model_validate(self.score())
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _:service.execute('score',payload),range(2)))
        self.assertEqual(sorted(row['replayed'] for row in responses),[False,True])
        self.assertEqual(responses[0]['results'],responses[1]['results'])
        self.assertEqual(service.status()['transactions'],1)


if __name__ == '__main__':
    unittest.main()
