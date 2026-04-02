import os
import shutil
import uuid
import pandas as pd
from fastapi import UploadFile, HTTPException
from app.core.config import settings

def save_uploaded_file(upload_file: UploadFile) -> str:
    if not upload_file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    
    # Check simple size logic by reading chunks if necessary, but fastapi limits usually handled via middleware/Config
    file_id = str(uuid.uuid4())
    filename = f"{file_id}_{upload_file.filename}"
    file_path = os.path.join(settings.UPLOAD_FOLDER, filename)
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
        
    return file_path

def examine_csv(file_path: str) -> dict:
    try:
        df = pd.read_csv(file_path)
        summary = {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "column_names": df.columns.tolist()
        }
        return summary
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {str(e)}")
