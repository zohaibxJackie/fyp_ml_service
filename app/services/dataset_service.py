from sqlalchemy.orm import Session
from app.db.models import DatasetMetadata
from app.utils.file_handler import examine_csv
import os

def save_dataset_metadata(db: Session, file_path: str, filename: str):
    summary = examine_csv(file_path)
    
    dataset_meta = DatasetMetadata(
        filename=filename,
        rows=summary["rows"],
        columns=summary["columns"],
        file_path=file_path,
        summary=summary
    )
    
    db.add(dataset_meta)
    db.commit()
    db.refresh(dataset_meta)
    
    return {
        "id": dataset_meta.id,
        "filename": filename,
        "rows": summary["rows"],
        "columns": summary["columns"],
        "missing_values": summary["missing_values"],
        "column_names": summary["column_names"]
    }

def get_all_datasets(db: Session):
    datasets = db.query(DatasetMetadata).all()
    return [{"id": d.id, "filename": d.filename, "uploaded_at": d.uploaded_at} for d in datasets]
