import datetime as dt

from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean

from .database import Base


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    original_filename = Column(String, nullable=False)
    stored_filename = Column(String, nullable=False, unique=True)
    content_type = Column(String, nullable=True)
    file_size_bytes = Column(Integer, nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)

    quality_score = Column(Float, nullable=False)
    quality_label = Column(String, nullable=False)
    issues_json = Column(Text, nullable=False)     # JSON-serialized list of issues
    features_json = Column(Text, nullable=False)   # JSON-serialized feature dict
    anomaly_score = Column(Float, nullable=True)
    is_anomalous = Column(Boolean, default=False)

    created_at = Column(DateTime, default=dt.datetime.utcnow, index=True)
