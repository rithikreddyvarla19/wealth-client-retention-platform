from __future__ import annotations

from fastapi import FastAPI

from api.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    ClientScoreRequest,
    ClientScoreResponse,
)
from api.scoring import RetentionScoringService

app = FastAPI(
    title="Wealth Client Retention Platform",
    version="0.1.0",
    description="Real-time retention risk and asset consolidation scoring service.",
)
scoring_service = RetentionScoringService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "wealth-client-retention-platform"}


@app.post("/score", response_model=ClientScoreResponse)
def score_client(payload: ClientScoreRequest) -> dict:
    return scoring_service.score(payload.client_id, payload.features)


@app.post("/score-batch", response_model=BatchScoreResponse)
def score_batch(payload: BatchScoreRequest) -> dict:
    return {
        "scores": [
            scoring_service.score(client.client_id, client.features)
            for client in payload.clients
        ]
    }

