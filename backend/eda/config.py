from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class EDAConfig(BaseModel):
    target_column: Optional[str] = None
    datetime_column: Optional[str] = None
    group_column: Optional[str] = None
    correlation_method: str = "pearson"  # "pearson" | "spearman"
    significance_threshold: float = 0.05
    fdr_alpha: float = 0.05
    fdr_correction: bool = True
    min_group_size: int = 5
    max_correlation_features: int = 50
    max_findings_count: int = 100
    visualization_sample_size: int = 5000
    max_visualization_samples: int = 5000
    random_seed: int = 42
    enabled_modules: List[str] = Field(default_factory=lambda: [
        "overview", "numerical", "categorical", "missingness",
        "outliers", "correlations", "statistics", "relationships",
        "group_analysis", "time_series", "findings", "visualization"
    ])


    model_config = {
        "json_schema_extra": {
            "example": {
                "target_column": "Runs_Scored",
                "datetime_column": "Year",
                "correlation_method": "pearson",
                "significance_threshold": 0.05,
                "fdr_correction": True,
                "random_seed": 42
            }
        }
    }
