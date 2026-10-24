"""Durable, idempotent local scoring for the retained original-card ensemble."""
# SPDX-License-Identifier: GPL-3.0-only
import json
from pathlib import Path
import threading
import time
from typing import Annotated, Any
from pydantic import BaseModel, ConfigDict, Field
from scripts.ensemble_candidate import ROOT, POLICY, digest, input_matrix, load_ensemble
from service.store import EventStore


class EnsembleRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: Annotated[str, Field(min_length=1, max_length=100)]
    payments: Annotated[list[dict[str, Any]], Field(min_length=1, max_length=128)]


class InvalidPayment(ValueError):
    pass


class RequestConflict(ValueError):
    pass


class EnsembleService:
    def __init__(self, path, *, candidate=None):
        self.candidate = candidate if candidate is not None else load_ensemble()
        self.policy_hash = digest(ROOT/POLICY)
        self.lock = threading.RLock()
        self.store = EventStore(path, self.policy_hash)
        try:
            # Reproduce stored responses before accepting more requests after restart.
            for kind, payload, response in self.store.events():
                if kind != 'ensemble_score':
                    raise ValueError('Unexpected event kind in ensemble database')
                request = EnsembleRequest.model_validate_json(payload)
                if self._score(request) != json.loads(response):
                    raise ValueError('Stored ensemble response does not reproduce')
        except Exception:
            self.store.close()
            raise

    def _score(self, request):
        return {'request_id':request.request_id, 'policy_sha256':self.policy_hash,
            'results':self.candidate.score(request.payments)}

    def execute(self, request):
        started = time.perf_counter_ns()
        try:
            input_matrix(request.payments)
        except ValueError as error:
            raise InvalidPayment(str(error)) from error
        payload = json.dumps(request.model_dump(mode='json'), sort_keys=True, allow_nan=False)
        with self.lock:
            cached = self.store.cached('ensemble_score', request.request_id)
            if cached:
                if cached[0] != payload:
                    raise RequestConflict('request_id was already used with a different payload')
                response, replayed = json.loads(cached[1]), True
            else:
                response = self._score(request)
                self.store.append('ensemble_score', request.request_id, payload, response)
                replayed = False
        return {**response, 'replayed':replayed, 'processing_ms':(time.perf_counter_ns()-started)/1e6}

    def status(self):
        with self.lock:
            events = self.store.events()
            results = [r for _,_,response in events for r in json.loads(response)['results']]
            reviewed = sum(r['decision']=='review' for r in results)
            return {'profile':'ensemble', 'policy':self.candidate.policy['candidate_id'],
                'policy_sha256':self.policy_hash, 'requests':len(events), 'payments':len(results),
                'reviewed':reviewed, 'approved':len(results)-reviewed, 'votes_required':3,
                'observed_last_window':{'frauds_caught':61,'frauds':75,'false_alarms':33,'genuine':56887},
                'evaluation_scope':'Previously observed development window; not new or live accuracy'}

    def recent(self):
        with self.lock:
            events = self.store.db.execute("SELECT request_id,payload,response FROM events ORDER BY seq DESC LIMIT 12").fetchall()
            return [{'request_id':identifier, 'payment_index':i, 'Time':payment['Time'], 'Amount':payment['Amount'], **result}
                for identifier,payload,response in events
                for i,(payment,result) in enumerate(zip(json.loads(payload)['payments'],json.loads(response)['results']))][:20]

    def close(self):
        self.store.close()
