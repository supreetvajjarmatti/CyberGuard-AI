
from pydantic import BaseModel, Field
from typing import Dict, List


class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(
        ..., description="Network traffic features"
    )


class PredictionResponse(BaseModel):
    prediction: str
    target: int
    confidence: float
    risk_level: str
    message: str


class BatchPredictionRequest(BaseModel):
    records: List[Dict[str, float]] = Field(
        ..., description="Multiple network traffic records"
    )


class AttackRecord(BaseModel):
    record_number: int
    prediction: str
    target: int
    confidence: float
    risk_level: str
    features: Dict[str, float]


class BatchPredictionResponse(BaseModel):
    total_records: int
    benign_count: int
    attack_count: int
    attack_records: List[AttackRecord] = Field(default_factory=list)
    attack_details_truncated: bool = False
