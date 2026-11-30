from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, model_validator

class SplitStrategyEnum(str, Enum):
    RANDOM = "random"
    STRATIFIED = "stratified"
    CHRONOLOGICAL = "chronological"
    GROUPED = "grouped"

class TargetTypeEnum(str, Enum):
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"
    DATETIME_TARGET = "datetime_target"

class SplitRatios(BaseModel):
    train: float = Field(default=0.7, ge=0.1, le=0.95)
    val: float = Field(default=0.15, ge=0.0, le=0.5)
    test: float = Field(default=0.15, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def validate_ratios(self) -> "SplitRatios":
        total = round(self.train + self.val + self.test, 4)
        if total != 1.0:
            raise ValueError(f"Split ratios must sum to 1.0. Current sum: {total}")
        return self

class FeatureEngineeringSpec(BaseModel):
    name: str
    operation: str  # "ratio", "difference", "product", "date_diff"
    col1: str
    col2: str
    parameters: Dict[str, Any] = Field(default_factory=dict)

class TransformationsConfig(BaseModel):
    imputation: Dict[str, str] = Field(default_factory=dict)  # col -> "mean"|"median"|"mode"|"constant"
    encoding: Dict[str, str] = Field(default_factory=dict)    # col -> "one_hot"|"ordinal"|"frequency"
    scaling: Dict[str, str] = Field(default_factory=dict)     # col -> "standard"|"minmax"|"robust"
    datetime_extraction: List[str] = Field(default_factory=list) # cols to extract year/month/day/weekday/etc.
    feature_engineering: List[FeatureEngineeringSpec] = Field(default_factory=list)

class MLPrepRequest(BaseModel):
    target_column: str
    problem_type: Optional[TargetTypeEnum] = None
    split_strategy: SplitStrategyEnum = SplitStrategyEnum.RANDOM
    split_ratios: SplitRatios = Field(default_factory=SplitRatios)
    random_seed: int = 42
    group_column: Optional[str] = None
    timestamp_column: Optional[str] = None
    excluded_columns: List[str] = Field(default_factory=list)
    transformations: TransformationsConfig = Field(default_factory=TransformationsConfig)

    model_config = {
        "json_schema_extra": {
            "example": {
                "target_column": "Runs_Scored",
                "problem_type": "regression",
                "split_strategy": "random",
                "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
                "random_seed": 42,
                "excluded_columns": ["Player_Name"],
                "transformations": {
                    "imputation": {"Batting_Average": "median"},
                    "encoding": {},
                    "scaling": {"Balls_Faced": "standard"}
                }
            }
        }
    }
