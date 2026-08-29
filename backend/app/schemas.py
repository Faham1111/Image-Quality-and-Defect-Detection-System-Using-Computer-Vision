import datetime as dt
from typing import List, Optional

from pydantic import BaseModel


class Issue(BaseModel):
    type: str
    severity: str
    confidence: float
    explanation: List[str] = []


class AnalysisResponse(BaseModel):
    id: int
    original_filename: str
    image_url: str
    width: Optional[int] = None
    height: Optional[int] = None
    file_size_bytes: Optional[int] = None
    quality_score: float
    quality_label: str
    issues: List[Issue]
    features: dict
    anomaly_score: Optional[float] = None
    is_anomalous: bool = False
    created_at: dt.datetime

    class Config:
        from_attributes = True


class AnalysisListItem(BaseModel):
    id: int
    original_filename: str
    image_url: str
    quality_score: float
    quality_label: str
    issue_count: int
    created_at: dt.datetime


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db_connected: bool
    version: str
