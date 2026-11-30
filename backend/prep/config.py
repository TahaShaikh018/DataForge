from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class AnalyticsReadyQualityPolicy(BaseModel):
    min_completeness_rate: float = 1.0  # 1.0 means 100% complete required for clean ANALYTICS_READY
    max_allowed_col_missingness: float = 0.0  # max missingness rate (e.g. 0.0 = 0%) allowed per column
    allow_unresolved_missingness: bool = False  # If False, unresolved missing values fail quality contract
    require_user_approval: bool = False

class PreparationConfig(BaseModel):
    source_dataset_id: str
    source_version_id: Optional[str] = None
    preparation_mode: str = "ANALYTICS_READY"  # ANALYTICS_READY | ML_TRAINING | ML_TESTING | ML_INFERENCE
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    excluded_columns: Optional[List[str]] = None
    split_strategy: str = "random"  # random | stratified | chronological | group
    split_ratios: Dict[str, float] = Field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})
    random_seed: int = 42
    datetime_column: Optional[str] = None
    group_column: Optional[str] = None
    pipeline_id: Optional[str] = None
    pipeline_version: Optional[str] = None
    training_preparation_id: Optional[str] = None
    training_source_version_id: Optional[str] = None
    requested_transformations: Optional[Dict[str, Any]] = None
    output_format: str = "csv"  # csv | parquet | json
    analytics_ready_policy: Optional[AnalyticsReadyQualityPolicy] = Field(default_factory=AnalyticsReadyQualityPolicy)

    model_config = {
        "json_schema_extra": {
            "example": {
                "source_dataset_id": "ds_12345",
                "preparation_mode": "ML_TRAINING",
                "target_column": "churned",
                "split_strategy": "random",
                "output_format": "csv"
            }
        }
    }
