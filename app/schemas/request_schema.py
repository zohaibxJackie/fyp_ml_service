from pydantic import BaseModel, Field
from typing import Optional, List, Any, Dict

class TrainRequest(BaseModel):
    dataset_id: Optional[int] = Field(None, description="ID of the previously uploaded dataset to train on")
    epochs: int = Field(50, description="Number of training epochs")
    batch_size: int = Field(32, description="Batch size for training")
    test_size: float = Field(0.2, description="Train/test split ratio")
    contamination: float = Field(0.05, description="Expected proportion of anomalies")

class PredictRequest(BaseModel):
    # Depending on input methods, we can accept a dict of features for single prediction
    data: List[Dict[str, Any]] = Field(..., description="List of records to predict")

class BatchPredictRequest(BaseModel):
    dataset_id: int = Field(..., description="ID of the previously uploaded dataset to run batch prediction on")
