import os
import joblib
from fastapi import HTTPException
from app.core.config import settings

class ModelCache:
    def __init__(self):
        self.models = {}
        self.preprocessor = None
        self.metadata = {}

model_cache = ModelCache()

def load_models():
    """Load models at startup or reload."""
    try:
        # Expected files in MODEL_DIR
        ae_path = os.path.join(settings.MODEL_DIR, "autoencoder.pkl")
        if_path = os.path.join(settings.MODEL_DIR, "isolation_forest.pkl")
        svm_path = os.path.join(settings.MODEL_DIR, "oneclass_svm.pkl")
        prep_path = os.path.join(settings.MODEL_DIR, "preprocessor.pkl")
        meta_path = os.path.join(settings.MODEL_DIR, "model_metadata.pkl")
        
        if all(os.path.exists(p) for p in [ae_path, if_path, svm_path, prep_path, meta_path]):
            model_cache.models['autoencoder'] = joblib.load(ae_path)
            model_cache.models['isolation_forest'] = joblib.load(if_path)
            model_cache.models['oneclass_svm'] = joblib.load(svm_path)
            model_cache.preprocessor = joblib.load(prep_path)
            model_cache.metadata = joblib.load(meta_path)
            return True
        else:
            # Models not yet trained
            return False
            
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def get_models():
    """Return cached models. Raise error if not loaded."""
    if not model_cache.models or not model_cache.preprocessor:
        loaded = load_models()
        if not loaded:
            raise HTTPException(status_code=503, detail="Models missing or not trained yet.")
            
    return model_cache.models, model_cache.preprocessor, model_cache.metadata
