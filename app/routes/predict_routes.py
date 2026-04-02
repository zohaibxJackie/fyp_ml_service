from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.schemas.request_schema import PredictRequest, BatchPredictRequest
from app.schemas.response_schema import BatchPredictResponse
from app.services.prediction_service import process_single_prediction, process_batch_prediction

router = APIRouter()

@router.post("/", response_model=BatchPredictResponse, summary="Predict Anomalies")
def predict(request: PredictRequest, db: Session = Depends(get_db)):
    """Predict anomalies for single or multiple records passed in JSON body."""
    result = process_single_prediction(db, request.data)
    return BatchPredictResponse(**result)

@router.post("/batch", response_model=BatchPredictResponse, summary="Batch Prediction")
def predict_batch(request: BatchPredictRequest, db: Session = Depends(get_db)):
    """Run anomaly detection for an entire previously uploaded dataset."""
    result = process_batch_prediction(db, request.dataset_id)
    return BatchPredictResponse(**result)
