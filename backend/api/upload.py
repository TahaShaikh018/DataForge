import os
import json
import uuid
from typing import Optional
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status, Query
from backend.config import STORAGE_DIR, METADATA_DIR, ENGINE_VERSION
from backend.ingestion.file_validator import validate_file_metadata, FileValidationError
from backend.ingestion.reader import load_dataset
from backend.profiling.profiler import profile_dataset, sanitize_val
from backend.versioning.manager import load_version_dataframe

router = APIRouter(prefix="/api", tags=["ingestion"])

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    filename = file.filename or "uploaded_file.csv"
    
    # Read file bytes
    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file stream: {str(e)}"
        )
        
    # Validate metadata
    try:
        ext = validate_file_metadata(filename, len(content))
    except FileValidationError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=ve.message)

    # Generate safe dataset ID
    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    safe_filename = f"{dataset_id}_{Path(filename).name}"
    raw_file_path = STORAGE_DIR / safe_filename

    # Save immutable raw copy
    try:
        with open(raw_file_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to store raw file: {str(e)}")

    # Load dataset
    try:
        df, ingestion_meta = load_dataset(content, filename, dataset_id=dataset_id)
        ingestion_meta["raw_file_path"] = str(raw_file_path)
        ingestion_meta["engine_version"] = ENGINE_VERSION
    except FileValidationError as ve:
        # Cleanup raw file if validation/ingestion failed
        if raw_file_path.exists():
            raw_file_path.unlink()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=ve.message)

    # Initialize lineage tree v1
    from backend.versioning.manager import init_version_tree
    init_version_tree(
        dataset_id=dataset_id,
        raw_file_path=str(raw_file_path),
        file_bytes=content,
        rows=ingestion_meta["rows_count"],
        cols=ingestion_meta["columns_count"]
    )

    # Profile dataset
    try:
        profile_results = profile_dataset(df, ingestion_meta)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Profiling failed: {str(e)}")

    # Save profile metadata JSON
    meta_path = METADATA_DIR / f"{dataset_id}.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(profile_results, f, indent=2)

    return profile_results

@router.get("/datasets")
async def list_datasets():
    """Lists summary profiles of all uploaded datasets."""
    datasets = []
    if METADATA_DIR.exists():
        for p in METADATA_DIR.glob("ds_*.json"):
            if p.name.endswith("_plan.json") or p.name.endswith("_pipeline.json") or p.name.endswith("_eda.json") or p.name.endswith("_lineage.json"):
                continue
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    meta = data.get("dataset_metadata", {})
                    summary = data.get("dataset_summary", {})
                    datasets.append({
                        "dataset_id": meta.get("dataset_id"),
                        "original_filename": meta.get("original_filename"),
                        "ingestion_timestamp": meta.get("ingestion_timestamp"),
                        "total_rows": summary.get("total_rows"),
                        "total_columns": summary.get("total_columns"),
                        "file_size_bytes": summary.get("file_size_bytes")
                    })
            except Exception:
                continue
    return sorted(datasets, key=lambda x: x.get("ingestion_timestamp") or "", reverse=True)

@router.get("/datasets/{dataset_id}")
async def get_dataset_profile(dataset_id: str):
    meta_path = METADATA_DIR / f"{dataset_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Dataset '{dataset_id}' not found.")
    
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

@router.get("/datasets/{dataset_id}/preview")
async def get_dataset_preview(dataset_id: str, limit: int = 10, version_id: Optional[str] = Query(None)):
    meta_path = METADATA_DIR / f"{dataset_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Dataset '{dataset_id}' not found.")
    
    with open(meta_path, "r", encoding="utf-8") as f:
        profile_data = json.load(f)

    try:
        df, ver = load_version_dataframe(dataset_id, version_id)
    except Exception:
        raw_path_str = profile_data["dataset_metadata"]["raw_file_path"]
        raw_path = Path(raw_path_str)
        if not raw_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Raw dataset file missing.")
        with open(raw_path, "rb") as f:
            content = f.read()
        filename = profile_data["dataset_metadata"]["original_filename"]
        df, _ = load_dataset(content, filename, dataset_id=dataset_id)
        
    head_df = df.head(limit)
    records = json.loads(head_df.to_json(orient="records", date_format="iso"))
    
    return {
        "dataset_id": dataset_id,
        "preview_rows_count": len(records),
        "total_rows": len(df),
        "columns": [str(c) for c in df.columns],
        "data": records
    }
