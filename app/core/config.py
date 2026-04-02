import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Anomaly Detection Service"
    API_V1_STR: str = "/api/v1"
    
    # DB config
    DATABASE_URL: str = "sqlite:///./ml_service.db"
    
    # Model config
    MODEL_DIR: str = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "saved_models")
    
    # Upload config
    UPLOAD_FOLDER: str = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploads")
    MAX_FILE_SIZE_MB: int = 50
    
    # Logging
    LOG_LEVEL: str = "INFO"
    DEBUG_MODE: bool = False
    
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True)

settings = Settings()

# Create directories if they don't exist
os.makedirs(settings.MODEL_DIR, exist_ok=True)
os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
