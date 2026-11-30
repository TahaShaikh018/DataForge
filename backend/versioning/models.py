from enum import Enum
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from datetime import datetime

class DatasetVersionKind(str, Enum):
    RAW_DATASET = "RAW_DATASET"
    COMPLETE_CLEANED_DATASET = "COMPLETE_CLEANED_DATASET"
    COMPLETE_TRANSFORMED_DATASET = "COMPLETE_TRANSFORMED_DATASET"

class DatasetVersion(BaseModel):
    version_id: str
    version_name: str
    version_kind: str = DatasetVersionKind.RAW_DATASET.value
    is_complete_dataset: bool = True
    is_ml_artifact: bool = False
    parent_version_id: Optional[str] = None
    preparation_id: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    file_path: str
    file_hash: str
    schema_hash: Optional[str] = None
    rows_count: int
    columns_count: int
    status: str = "VALID"  # VALID, DEPRECATED, INVALID_ARTIFACT_VERSION, SUPERSEDED
    applied_transformation: Optional[Dict[str, Any]] = None
    removed_rows_info: Optional[Dict[str, Any]] = None

class LineageTree(BaseModel):
    dataset_id: str
    current_version_id: str
    latest_preparation_id: Optional[str] = None
    versions: List[DatasetVersion] = []

