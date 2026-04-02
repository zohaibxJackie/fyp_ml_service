import logging
import sys
from .config import settings

def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    
    # Check if we already have handlers to prevent duplication
    if not logger.handlers:
        logger.setLevel(settings.LOG_LEVEL)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        # file_handler = logging.FileHandler('app.log')
        # file_handler.setFormatter(formatter)
        # logger.addHandler(file_handler)
        
    return logger

logger = setup_logger("ml_service")
