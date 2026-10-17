"""Explicit outcome ingestion around the unchanged frozen history calculation."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import heapq
import json
import threading
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.decision_policy import ROOT, decisions, digest, verify_policy
from scripts.history_features import HistoryState
from scripts.run_baselines import features
from service.schemas import ScoreRequest, LabelRequest
from service.store import EventStore


class Conflict(ValueError):
    pass


class ScoringService:
    def __init__(self,db_path,root=ROOT):
        self.policy = verify_policy(root)
        self.policy_hash = digest(root/'configs/policy_v1.json')
        self.model = joblib.load(root/self.policy['model_path'])
        self.lock = threading.RLock()
        self.core = HistoryState(self.policy['protocol']['label_delay_days'])
        self.transactions, self.outcomes = {}, {}
        self.watermark = None
        self.reviewed = 0
        self.store = EventStore(db_path,self.policy_hash)
        try:
            for kind,payload,saved in self.store.events():
                request = (ScoreRequest if kind=='score' else LabelRequest).model_validate_json(payload)
                transition = self._transition(kind,request)
                if transition[-1] != json.loads(saved):
                    raise ValueError('Stored event does not reproduce its original response')
                self._adopt(transition)
        except Exception:
            self.store.close()
            raise

    def _transition(self,kind,request):
        if kind=='score':
            items = request.transactions
            timestamps = {pd.Timestamp(item.timestamp).value for item in items}
            if len(timestamps)!=1:
                raise Conflict('Send one complete group sharing a timestamp per request')
            now = next(iter(timestamps))
            if (self.watermark is not None and now < self.watermark) or (self.core.last_group is not None and now <= self.core.last_group):
                raise Conflict('Payments must advance in time; simultaneous payments belong in one request')
            ids = [item.transaction_id for item in items]
            if len(set(ids))!=len(ids) or set(ids)&self.transactions.keys():
                raise Conflict('Transaction IDs must be new; retry the original request_id')
            work = copy.deepcopy(self.core)
            frame = pd.DataFrame([{'TRANSACTION_ID':item.transaction_id,'TX_DATETIME':item.timestamp,
                'CUSTOMER_ID':item.customer_id,'TERMINAL_ID':item.terminal_id,'TX_AMOUNT':item.amount,
                'TX_FRAUD':0} for item in items])
            history = work.process_group(frame)
            # The frozen simulator helper queues supplied labels automatically.
            # Discard these placeholders: only explicitly reported outcomes count.
            work.pending_labels = [event for event in work.pending_labels if event[1] not in set(ids)]
            heapq.heapify(work.pending_labels)
            base = features(frame)
            base.index = frame['TRANSACTION_ID']
            matrix = base.join(history).loc[ids,self.policy['features']]
            if not np.isfinite(matrix.to_numpy()).all():
                raise ValueError('Nonfinite serving features')
            with threadpool_limits(limits=1):
                scores = self.model.predict_proba(matrix.to_numpy())[:,1]
            actions = decisions(scores,self.policy['threshold'])
            response = {'policy_version':1,'policy_sha256':self.policy_hash,
                'score_semantics':'uncalibrated ranking score','threshold':self.policy['threshold'],
                'results':[{'transaction_id':identifier,'score':float(score),'decision':str(action),
                            'features':{key:float(value) for key,value in matrix.loc[identifier].items()}}
                           for identifier,score,action in zip(ids,scores,actions)]}
            transactions = dict(self.transactions)
            transactions.update({item.transaction_id:item for item in items})
            return work,transactions,self.outcomes,now,response

        now = pd.Timestamp(request.observed_at).value
        if self.watermark is not None and now < self.watermark:
            raise Conflict('Outcome events cannot move simulated time backwards')
        ids = [item.transaction_id for item in request.outcomes]
        if len(set(ids))!=len(ids):
            raise Conflict('Duplicate outcome IDs in one request')
        for item in request.outcomes:
            transaction = self.transactions.get(item.transaction_id)
            if transaction is None:
                raise Conflict('Report an outcome only for an accepted transaction')
            expected = pd.Timestamp(transaction.timestamp)+pd.Timedelta(days=self.policy['protocol']['label_delay_days'])
            if pd.Timestamp(request.observed_at)!=expected:
                raise Conflict('Policy v1 outcomes must arrive exactly seven days after the payment')
            if item.transaction_id in self.outcomes and self.outcomes[item.transaction_id]!=item.is_fraud:
                raise Conflict('A reported outcome cannot be changed')
        work, outcomes = copy.deepcopy(self.core),dict(self.outcomes)
        added = 0
        for item in request.outcomes:
            if item.transaction_id not in outcomes:
                transaction = self.transactions[item.transaction_id]
                heapq.heappush(work.pending_labels,(now,item.transaction_id,transaction.terminal_id,item.is_fraud))
                outcomes[item.transaction_id] = item.is_fraud
                added += 1
        return work,self.transactions,outcomes,now,{'policy_version':1,'accepted_outcomes':added}

    def _adopt(self,transition):
        self.core,self.transactions,self.outcomes,self.watermark,response = transition
        self.reviewed += sum(row['decision']=='review' for row in response.get('results',[]))

    def execute(self,kind,request):
        started = time.perf_counter_ns()
        payload = json.dumps(request.model_dump(mode='json'),sort_keys=True,allow_nan=False)
        with self.lock:
            cached = self.store.cached(kind,request.request_id)
            if cached:
                if cached[0]!=payload:
                    raise Conflict('request_id was already used with a different payload')
                response,replayed = json.loads(cached[1]),True
            else:
                transition = self._transition(kind,request)
                response = transition[-1]
                self.store.append(kind,request.request_id,payload,response)
                self._adopt(transition)
                replayed = False
        return {**response,'replayed':replayed,'processing_ms':(time.perf_counter_ns()-started)/1_000_000}

    def status(self):
        with self.lock:
            return {'policy_version':1,'policy_sha256':self.policy_hash,
                    'transactions':len(self.transactions),'reported_outcomes':len(self.outcomes),
                    'reviewed':self.reviewed,'approved':len(self.transactions)-self.reviewed,
                    'event_time':pd.Timestamp(self.watermark).isoformat() if self.watermark is not None else None}

    def recent(self):
        with self.lock:
            rows = self.store.db.execute("SELECT payload,response FROM events WHERE kind='score' ORDER BY seq DESC LIMIT 12").fetchall()
            output = []
            for payload,response in rows:
                transactions = {t['transaction_id']:t for t in json.loads(payload)['transactions']}
                for result in json.loads(response)['results']:
                    transaction = transactions[result['transaction_id']]
                    output.append({**transaction,**result,'reported_outcome':self.outcomes.get(result['transaction_id'])})
            return output

    def close(self):
        self.store.close()
