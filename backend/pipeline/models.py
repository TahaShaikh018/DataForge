from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class PipelineStep(BaseModel):
    step_id: str
    step_type: str  # "selection", "datetime", "imputation", "feature_engineering", "encoding", "scaling"
    target_columns: List[str]
    parameters: Dict[str, Any]
    learned_parameters: Dict[str, Any] = Field(default_factory=dict)
    lineage_info: Dict[str, Any] = Field(default_factory=dict)

class PipelineManifest(BaseModel):
    pipeline_version: str = "1.0.0"
    engine_version: str = "0.1.0-phase3"
    dataset_id: str
    dataset_version: str
    parent_version: str
    created_at: str
    random_seed: int
    target: Dict[str, Any]
    split_configuration: Dict[str, Any]
    feature_columns: List[str]
    excluded_columns: List[Dict[str, Any]]
    steps: List[PipelineStep]
    fitted_parameters: Dict[str, Any]
    feature_lineage: Dict[str, Any]
    leakage_report: Optional[Dict[str, Any]] = None
