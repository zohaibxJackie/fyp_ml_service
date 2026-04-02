import pandas as pd
from sqlalchemy.orm import Session
from fastapi import HTTPException
from app.db.models import DatasetMetadata, TrainingHistory, ModelVersion
from app.models.train_models import train_anomaly_models
from app.core.config import settings
import time
import os

def run_training_pipeline(db: Session, dataset_id: int = None, epochs: int = 50, contamination: float = 0.05, test_size: float = 0.2):
    # Fetch dataset metadata
    dataset = None
    if dataset_id:
        dataset = db.query(DatasetMetadata).filter(DatasetMetadata.id == dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
            
    # If no dataset_id is provided, try to find the latest dataset
    if not dataset:
        dataset = db.query(DatasetMetadata).order_by(DatasetMetadata.id.desc()).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="No datasets available for training")
            
    if not os.path.exists(dataset.file_path):
        raise HTTPException(status_code=404, detail=f"Dataset file {dataset.filename} is missing on disk")
        
    try:
        df = pd.read_csv(dataset.file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read dataset: {str(e)}")
        
    # Start training
    start_time = time.time()
    
    try:
        metrics = train_anomaly_models(df, epochs, contamination, test_size)
        status = "SUCCESS"
    except Exception as e:
        status = "FAILED"
        print(f"Training failed: {e}")
        # Could log this to db as failed
        training_history = TrainingHistory(
            dataset_id=dataset.id,
            training_time_seconds=time.time() - start_time,
            status=status,
            metrics={"error": str(e)}
        )
        db.add(training_history)
        db.commit()
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")
        
    training_time = time.time() - start_time
    
    # Save training history
    training_history = TrainingHistory(
        dataset_id=dataset.id,
        training_time_seconds=training_time,
        status=status,
        metrics=metrics
    )
    db.add(training_history)
    db.commit()
    db.refresh(training_history)
    
    # Create new model version
    v_tag = f"v_{training_history.id}"
    
    # Mark old active models inactive
    db.query(ModelVersion).filter(ModelVersion.is_active == True).update({"is_active": False})
    
    model_ver = ModelVersion(
        training_id=training_history.id,
        version_tag=v_tag,
        models_saved_path=settings.MODEL_DIR,
        is_active=True
    )
    db.add(model_ver)
    db.commit()
    db.refresh(model_ver)
    
    return {
        "status": status,
        "training_time": training_time,
        "models_saved_path": settings.MODEL_DIR,
        "version_tag": v_tag,
        "metrics": metrics
    }
