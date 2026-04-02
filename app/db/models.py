from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, JSON, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from app.db.session import Base

class DatasetMetadata(Base):
    __tablename__ = "datasets"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    rows = Column(Integer)
    columns = Column(Integer)
    file_path = Column(String)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    summary = Column(JSON)  # Store basic summary (missing vals, column names)

class TrainingHistory(Base):
    __tablename__ = "training_history"
    
    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"))
    trained_at = Column(DateTime, default=datetime.utcnow)
    training_time_seconds = Column(Float)
    status = Column(String) # 'SUCCESS', 'FAILED'
    metrics = Column(JSON)  # Test errors, thresholds, etc.
    
    dataset = relationship("DatasetMetadata")

class ModelVersion(Base):
    __tablename__ = "model_versions"
    
    id = Column(Integer, primary_key=True, index=True)
    training_id = Column(Integer, ForeignKey("training_history.id"))
    version_tag = Column(String, index=True)
    models_saved_path = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=False)
    
    training = relationship("TrainingHistory")

class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    prediction_time = Column(DateTime, default=datetime.utcnow)
    model_version_id = Column(Integer, ForeignKey("model_versions.id"))
    is_batch = Column(Boolean, default=False)
    num_records = Column(Integer)
    processing_time_seconds = Column(Float)

class AnomalyResult(Base):
    __tablename__ = "anomaly_results"
    
    id = Column(Integer, primary_key=True, index=True)
    prediction_log_id = Column(Integer, ForeignKey("prediction_logs.id"))
    record_identifier = Column(String, nullable=True) # row index or ID
    anomaly_score = Column(Float)
    is_anomaly = Column(Boolean)
    risk_level = Column(String)
    explanation = Column(JSON)
