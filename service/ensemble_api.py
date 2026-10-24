"""Loopback ensemble application; also selected by FRAUD_MODEL=ensemble in service.api."""
# SPDX-License-Identifier: GPL-3.0-only
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sqlite3
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from scripts.ensemble_candidate import ROOT
from service.ensemble_engine import EnsembleRequest, EnsembleService, InvalidPayment, RequestConflict


def create_app(db_path=None, *, candidate=None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(db_path or os.environ.get('FRAUD_ENSEMBLE_DB_PATH',ROOT/'data/service/ensemble.sqlite'))
        app.state.service = EnsembleService(path, candidate=candidate)
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(title='Payment Card Fraud Detection — Ensemble',version='2.0',lifespan=lifespan)

    @app.get('/')
    def dashboard():
        return FileResponse(ROOT/'service/ensemble_dashboard.html')

    @app.get('/health')
    def health():
        return {'status':'ready','profile':'ensemble','policy':app.state.service.candidate.policy['candidate_id'],
            'process_id':os.getpid()}

    @app.get('/status')
    def status():
        return app.state.service.status()

    @app.get('/recent')
    def recent():
        return app.state.service.recent()

    @app.get('/example')
    def example():
        return {'description':'Artificial anonymized feature values, not a real transaction or accuracy example',
            'payment':json.loads((ROOT/'examples/original_card_payment.json').read_text(encoding='utf-8'))}

    @app.post('/score')
    def score(request:EnsembleRequest):
        try:
            return app.state.service.execute(request)
        except InvalidPayment as error:
            raise HTTPException(status_code=422,detail=str(error)) from error
        except RequestConflict as error:
            raise HTTPException(status_code=409,detail=str(error)) from error
        except sqlite3.Error as error:
            raise HTTPException(status_code=503,detail='State write failed; retry with the same request_id') from error
        except (ValueError, RuntimeError) as error:
            raise HTTPException(status_code=503,detail='Scoring failed; no result saved. Retry with the same request_id') from error

    return app


app = create_app()
