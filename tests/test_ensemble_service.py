"""Real retained-model API, persistence, retry and failure-recovery integration checks."""
# SPDX-License-Identifier: GPL-3.0-only
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
try:
    from scripts import ensemble_candidate as scoring
    from service.ensemble_api import create_app
except ModuleNotFoundError:
    scoring = None


@unittest.skipUnless(scoring is not None and (Path(__file__).resolve().parents[1]/'models/ensemble-candidate-v1/catboost.cbm').exists(),
    'Retained ensemble and optional runtime required')
class EnsembleServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidate = scoring.load_ensemble()

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name)/'ensemble.sqlite'
        self.client = TestClient(create_app(self.path,candidate=self.candidate))
        self.client.__enter__()

    def tearDown(self):
        if self.client is not None:
            self.client.__exit__(None,None,None)
        self.folder.cleanup()

    def payload(self):
        payment = {column:0.0 for column in scoring.INPUT_COLUMNS}
        payment.update(Time=86400.0,Amount=50.0)
        return {'request_id':'one','payments':[payment]}

    def test_batch_matches_offline_and_dashboard_example_are_available(self):
        payload = self.payload()
        payload['payments'].append({**payload['payments'][0],'V14':-12.0,'V12':-10.0,'V4':8.0})
        result = self.client.post('/score',json=payload)
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(result.json()['results'],self.candidate.score(payload['payments']))
        self.assertEqual([r['decision'] for r in result.json()['results']],['approve','review'])
        self.assertEqual(self.client.get('/status').json()['payments'],2)
        self.assertEqual(len(self.client.get('/recent').json()),2)
        self.assertEqual(self.client.get('/example').status_code,200)
        self.assertIn('Decision and member votes',self.client.get('/').text)

    def test_identical_retry_conflict_and_restart_recovery(self):
        payload = self.payload()
        first = self.client.post('/score',json=payload).json()
        self.assertFalse(first['replayed'])
        self.assertTrue(self.client.post('/score',json=payload).json()['replayed'])
        changed = {**payload,'payments':[{**payload['payments'][0],'Amount':51.0}]}
        self.assertEqual(self.client.post('/score',json=changed).status_code,409)
        self.client.__exit__(None,None,None)
        self.client = TestClient(create_app(self.path,candidate=self.candidate))
        self.client.__enter__()
        retry = self.client.post('/score',json=payload).json()
        self.assertTrue(retry['replayed'])
        self.assertEqual(retry['results'],first['results'])
        self.assertEqual(self.client.get('/status').json()['payments'],1)

    def test_invalid_features_are_rejected_without_persisting(self):
        payload = self.payload()
        for payment in [{**payload['payments'][0],'Class':1}, {**payload['payments'][0],'V1':True},
                {**payload['payments'][0],'Amount':-1}, {'Time':1}]:
            result = self.client.post('/score',json={**payload,'payments':[payment]})
            self.assertEqual(result.status_code,422,result.text)
        self.assertEqual(self.client.post('/score',json={**payload,'other':1}).status_code,422)
        self.assertEqual(self.client.get('/status').json()['requests'],0)

    def test_storage_failure_does_not_create_a_result_and_retry_succeeds(self):
        with patch.object(self.client.app.state.service.store,'append',side_effect=sqlite3.OperationalError('injected')):
            self.assertEqual(self.client.post('/score',json=self.payload()).status_code,503)
        self.assertEqual(self.client.get('/status').json()['payments'],0)
        self.assertEqual(self.client.post('/score',json=self.payload()).status_code,200)

    def test_prediction_failure_does_not_persist_and_recovery_succeeds(self):
        with patch.object(self.candidate,'score',side_effect=RuntimeError('injected')):
            self.assertEqual(self.client.post('/score',json=self.payload()).status_code,503)
        self.assertEqual(self.client.get('/status').json()['requests'],0)
        self.assertEqual(self.client.post('/score',json=self.payload()).status_code,200)

    def test_concurrent_identical_requests_score_once(self):
        with patch.object(self.candidate,'score',wraps=self.candidate.score) as score:
            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(pool.map(lambda _:self.client.post('/score',json=self.payload()),range(4)))
            self.assertTrue(all(r.status_code==200 for r in responses))
            self.assertEqual(score.call_count,1)
        self.assertEqual(self.client.get('/status').json()['payments'],1)

    def test_corrupt_stored_result_is_detected_on_restart(self):
        self.client.post('/score',json=self.payload()).raise_for_status()
        self.client.__exit__(None,None,None)
        self.client = None
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("UPDATE events SET response='{}'")
            connection.commit()
        with self.assertRaises(ValueError):
            with TestClient(create_app(self.path,candidate=self.candidate)):
                pass

    def test_existing_entrypoint_selects_ensemble_profile_explicitly(self):
        from service.api import create_app as entrypoint
        with patch.dict('os.environ',{'FRAUD_MODEL':'ensemble'}):
            with TestClient(entrypoint(Path(self.folder.name)/'profile.sqlite')) as client:
                self.assertEqual(client.get('/health').json()['profile'],'ensemble')
