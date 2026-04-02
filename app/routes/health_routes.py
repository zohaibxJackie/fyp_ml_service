import time
from fastapi import APIRouter
from app.models.model_loader import get_models
from app.schemas.response_schema import HealthResponse

router = APIRouter()
START_TIME = time.time()

@router.get("/health", response_model=HealthResponse, summary="Health Check")
def health_check():
    """Returns the service status, model loading state, and uptime."""
    uptime = time.time() - START_TIME
    try:
        models, preprocessor, metadata = get_models()
        model_status = "loaded"
    except Exception:
        model_status = "not loaded or missing"
        
    return HealthResponse(
        status="ok",
        model_load_status=model_status,
        uptime=uptime
    )
