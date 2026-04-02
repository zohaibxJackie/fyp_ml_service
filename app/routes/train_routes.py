from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.schemas.request_schema import TrainRequest
from app.schemas.response_schema import TrainResponse, ModelInfoResponse
from app.services.training_service import run_training_pipeline
from app.models.model_loader import get_models
import datetime

router = APIRouter()

@router.post("/", response_model=TrainResponse, summary="Train Models")
def train_models(request: TrainRequest, db: Session = Depends(get_db)):
    """Runs the training pipeline and stores trained models."""
    result = run_training_pipeline(
        db=db,
        dataset_id=request.dataset_id,
        epochs=request.epochs,
        contamination=request.contamination,
        test_size=request.test_size
    )
    return TrainResponse(
        status=result["status"],
        training_time=result["training_time"],
        models_saved_path=result["models_saved_path"],
        version_tag=result["version_tag"],
        metrics=result["metrics"]
    )

@router.get("/info", response_model=ModelInfoResponse, summary="Model Info Endpoint")
def get_model_info(db: Session = Depends(get_db)):
    """Returns information about available models, features, and active version."""
    from app.db.models import ModelVersion
    try:
        models, preprocessor, metadata = get_models()
    except Exception:
        return ModelInfoResponse(
            available_models=[],
            training_timestamp=None,
            active_version=None,
            features_used=0,
            details={"error": "Models not loaded"}
        )
        
    active_version = db.query(ModelVersion).filter(ModelVersion.is_active == True).first()
    
    return ModelInfoResponse(
        available_models=['autoencoder', 'isolation_forest', 'oneclass_svm'],
        training_timestamp=active_version.created_at if active_version else datetime.datetime.utcnow(),
        active_version=active_version.version_tag if active_version else "v_unknown",
        features_used=metadata.get("n_features", 0),
        details={"threshold": metadata.get("threshold")}
    )
