from fastapi import APIRouter, UploadFile, File, Depends
from sqlalchemy.orm import Session
from typing import List, Dict, Any
from app.db.session import get_db
from app.utils.file_handler import save_uploaded_file
from app.services.dataset_service import save_dataset_metadata, get_all_datasets
from app.schemas.response_schema import DatasetSummaryResponse

router = APIRouter()

@router.post("/upload", response_model=DatasetSummaryResponse, summary="Upload Dataset")
def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Accepts a CSV file, saves it locally, and returns a summary of the dataset."""
    file_path = save_uploaded_file(file)
    summary = save_dataset_metadata(db, file_path, file.filename)
    return summary

@router.get("/", response_model=List[Dict[str, Any]], summary="List all datasets")
def list_datasets(db: Session = Depends(get_db)):
    return get_all_datasets(db)
