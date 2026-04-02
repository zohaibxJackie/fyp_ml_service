import os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.core.config import settings
from app.core.logger import logger
from app.db.session import engine, Base
from app.models.model_loader import load_models
from app.routes import health_routes, dataset_routes, train_routes, predict_routes
from starlette.middleware.cors import CORSMiddleware

# Initialize DB tables (for a real prod app, use alembic, but we do this here to ensure it works instantly)
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Backend microservice for Anomaly Detection in Public Procurement",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("Initializing ML Service...")
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
    loaded = load_models()
    if loaded:
        logger.info("Models loaded successfully at startup.")
    else:
        logger.warning("Models not found or failed to load. Please train them via API first.")

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    import traceback
    from datetime import datetime
    logger.error(f"Global Error: {str(exc)}\n{traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": str(exc),
            "error_type": type(exc).__name__,
            "timestamp": datetime.utcnow().isoformat()
        }
    )

app.include_router(health_routes.router, tags=["Health"])
app.include_router(dataset_routes.router, prefix="/dataset", tags=["Dataset"])
app.include_router(train_routes.router, prefix="/train", tags=["Training"])
app.include_router(predict_routes.router, prefix="/predict", tags=["Prediction"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
