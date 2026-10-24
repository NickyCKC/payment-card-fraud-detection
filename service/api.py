"""Run with one Uvicorn worker, bound to loopback."""
# SPDX-License-Identifier: GPL-3.0-only
from contextlib import asynccontextmanager
import os
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from scripts.decision_policy import ROOT
from service.engine import Conflict, ScoringService
from service.schemas import ScoreRequest, LabelRequest


def create_app(db_path=None):
    profile = os.environ.get('FRAUD_MODEL','synthetic')
    if profile == 'ensemble':
        from service.ensemble_api import create_app as ensemble_app
        return ensemble_app(db_path)
    if profile != 'synthetic':
        raise ValueError('FRAUD_MODEL must be synthetic or ensemble')
    @asynccontextmanager
    async def lifespan(app):
        path = Path(db_path or os.environ.get('FRAUD_DB_PATH',ROOT/'data/service/state.sqlite'))
        app.state.service = ScoringService(path)
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(title='Payment Card Fraud Detection',version='1.0',lifespan=lifespan)

    @app.get('/')
    async def dashboard():
        return FileResponse(ROOT/'service/dashboard.html')

    @app.get('/health')
    async def health():
        return {'status':'ready','policy_version':1}

    @app.get('/status')
    async def status():
        return app.state.service.status()

    @app.get('/recent')
    async def recent():
        return app.state.service.recent()

    @app.post('/score')
    async def score(request:ScoreRequest):
        try:
            return app.state.service.execute('score',request)
        except Conflict as exc:
            raise HTTPException(status_code=409,detail=str(exc)) from exc
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503,detail='State write failed; retry with the same request_id') from exc

    @app.post('/labels')
    async def labels(request:LabelRequest):
        try:
            return app.state.service.execute('labels',request)
        except Conflict as exc:
            raise HTTPException(status_code=409,detail=str(exc)) from exc
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503,detail='State write failed; retry with the same request_id') from exc

    return app


app = create_app()
