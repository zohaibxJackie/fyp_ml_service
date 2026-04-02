from sqlalchemy.orm import Session
from fastapi import HTTPException
import pandas as pd
import time
from typing import List, Dict, Any
from app.db.models import DatasetMetadata, PredictionLog, AnomalyResult, ModelVersion
from app.models.predict import predict_anomalies

def process_batch_prediction(db: Session, dataset_id: int):
    dataset = db.query(DatasetMetadata).filter(DatasetMetadata.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
        
    try:
        df = pd.read_csv(dataset.file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {str(e)}")
        
    start_time = time.time()
    
    try:
        results = predict_anomalies(df, include_explanations=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
        
    processing_time = time.time() - start_time
    
    active_version = db.query(ModelVersion).filter(ModelVersion.is_active == True).first()
    v_id = active_version.id if active_version else None
    
    # Log prediction
    log = PredictionLog(
        model_version_id=v_id,
        is_batch=True,
        num_records=len(df),
        processing_time_seconds=processing_time
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    
    # Save anomaly results (only save anomalies to save space, or all if preferred. Let's save all)
    anomalies_found = sum(1 for r in results if r['prediction'])
    
    db_results = [
        AnomalyResult(
            prediction_log_id=log.id,
            record_identifier=str(res['record_index']),
            anomaly_score=res['anomaly_score'],
            is_anomaly=res['prediction'],
            risk_level=res['risk_level'],
            explanation=res['explanation']
        ) for res in results if res['prediction'] # Only saving anomalies to DB
    ]
    if db_results:
        db.bulk_save_objects(db_results)
        db.commit()
    
    return {
        "status": "success",
        "processing_time": processing_time,
        "total_records": len(df),
        "anomalies_found": anomalies_found,
        "results": results
    }

def process_single_prediction(db: Session, data: List[Dict[str, Any]]):
    df = pd.DataFrame(data)
    
    start_time = time.time()
    try:
        results = predict_anomalies(df, include_explanations=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
        
    processing_time = time.time() - start_time
    
    active_version = db.query(ModelVersion).filter(ModelVersion.is_active == True).first()
    v_id = active_version.id if active_version else None
    
    log = PredictionLog(
        model_version_id=v_id,
        is_batch=False,
        num_records=len(df),
        processing_time_seconds=processing_time
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    
    # For single predictions, we might want to log everything
    db_results = [
        AnomalyResult(
            prediction_log_id=log.id,
            record_identifier=str(res['record_index']),
            anomaly_score=res['anomaly_score'],
            is_anomaly=res['prediction'],
            risk_level=res['risk_level'],
            explanation=res['explanation']
        ) for res in results
    ]
    db.bulk_save_objects(db_results)
    db.commit()
    
    return {
        "status": "success",
        "processing_time": processing_time,
        "total_records": len(df),
        "anomalies_found": sum(1 for r in results if r['prediction']),
        "results": results
    }
