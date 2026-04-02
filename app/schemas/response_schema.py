from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class HealthResponse(BaseModel):
    status: str
    model_load_status: str
    uptime: float

class DatasetSummaryResponse(BaseModel):
    id: int
    filename: str
    rows: int
    columns: int
    missing_values: dict
    column_names: List[str]

class TrainResponse(BaseModel):
    status: str
    training_time: float
    models_saved_path: str
    version_tag: str
    metrics: Dict[str, Any]

class PredictionResult(BaseModel):
    record_index: int
    prediction: bool
    anomaly_score: float
    risk_level: str
    ensemble_votes: int
    explanation: Optional[List[str]] = None

class BatchPredictResponse(BaseModel):
    status: str
    processing_time: float
    total_records: int
    anomalies_found: int
    results: List[PredictionResult]

class ModelInfoResponse(BaseModel):
    available_models: List[str]
    training_timestamp: Optional[datetime]
    active_version: Optional[str]
    features_used: int
    details: Dict[str, Any]

class FeatureExplanationResponse(BaseModel):
    top_features: List[Dict[str, float]]
