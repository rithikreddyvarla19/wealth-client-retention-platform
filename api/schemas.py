from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ClientScoreRequest(BaseModel):
    client_id: str
    features: dict[str, Any] = Field(default_factory=dict)


class BatchScoreRequest(BaseModel):
    clients: list[ClientScoreRequest]


class ClientScoreResponse(BaseModel):
    client_id: str
    retention_risk_score: float
    risk_tier: str
    consolidation_opportunity_score: float
    top_drivers: list[dict[str, float | str]]
    recommended_actions: list[str]


class BatchScoreResponse(BaseModel):
    scores: list[ClientScoreResponse]

