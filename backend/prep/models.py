from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ReadinessStatus(str, Enum):
    DRAFT = "DRAFT"
    VALIDATING = "VALIDATING"
    READY = "READY"
    ANALYTICS_READY = "ANALYTICS_READY"
    CLEANED_DATASET = "CLEANED_DATASET"
    READY_WITH_WARNINGS = "READY_WITH_WARNINGS"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    INCOMPLETE_ANALYTICS_READY = "INCOMPLETE_ANALYTICS_READY"
    BLOCKED = "BLOCKED"
    FAILED_VALIDATION = "FAILED_VALIDATION"

class PreparationWarning(BaseModel):
    warning_id: str
    category: str
    severity: str  # HIGH | MEDIUM | LOW
    message: str
    affected_columns: List[str]
    evidence: Dict[str, Any]
    recommendation: str
    diagnostic_stage: Optional[str] = None  # PRE_TRANSFORM | POST_TRANSFORM

class ValidationReport(BaseModel):
    preparation_id: Optional[str] = None
    status: ReadinessStatus
    is_valid: bool
    checks_passed: List[str]
    checks_failed: List[str]
    warnings: List[PreparationWarning]
    failure_reasons: List[str]
    total_missing_cells: int = 0
    col_missing_percentages: Dict[str, float] = Field(default_factory=dict)
    quality_summary: Dict[str, Any] = Field(default_factory=dict)

class PreparationPlanModel(BaseModel):
    plan_id: str
    dataset_id: str
    source_version_id: str
    plan_hash: str
    approval_status: str = "PENDING"  # PENDING | APPROVED | REJECTED | INVALIDATED
    created_at: str
    config: Dict[str, Any]

class PreparationManifest(BaseModel):
    dataset_id: str
    preparation_id: str
    source_version_id: str
    preparation_mode: str
    created_at: str
    target_column: Optional[str] = None
    source_feature_columns: List[str] = Field(default_factory=list)
    selected_raw_feature_columns: List[str] = Field(default_factory=list)
    feature_columns: List[str] = Field(default_factory=list)  # Backwards compatibility alias for selected_raw_feature_columns
    excluded_columns: List[str] = Field(default_factory=list)
    transformed_feature_columns: List[str] = Field(default_factory=list)
    feature_lineage: Dict[str, Any] = Field(default_factory=dict)
    input_column_count: int = 0
    output_column_count: int = 0
    source_row_count: int = 0
    prepared_row_count: int = 0
    removed_row_count: int = 0
    train_row_count: int = 0
    val_row_count: int = 0
    validation_row_count: int = 0
    test_row_count: int = 0
    transformations: Dict[str, Any]
    fitted_parameters: Dict[str, Any] = Field(default_factory=dict)
    pipeline_id: Optional[str] = None
    pipeline_version: Optional[str] = None
    pipeline_step_count: Optional[int] = None
    training_preparation_id: Optional[str] = None
    training_source_version_id: Optional[str] = None
    source_training_artifact: Optional[str] = None
    fit_status: Optional[str] = None
    refit_performed: Optional[bool] = None
    transform_only: Optional[bool] = None
    fit_scope: Optional[str] = None
    preprocessing_fit_scope: Optional[str] = None
    test_transform_only: Optional[bool] = None
    input_rows: Optional[int] = None
    output_rows: Optional[int] = None
    target_excluded_from_features: Optional[bool] = None
    schema_compatible: Optional[bool] = None
    transformed_schema_matches_training: Optional[bool] = None
    transformed_dtypes_match_training: Optional[bool] = None
    row_conservation_passed: Optional[bool] = None
    split_provenance_verified: Optional[bool] = None
    split_hash: Optional[str] = None
    source_dataset_content_hash: Optional[str] = None
    partition_membership_hash: Optional[str] = None
    test_partition_verified: Optional[bool] = None
    train_test_overlap_count: Optional[int] = None
    train_test_overlap_percentage: Optional[float] = None
    overlap_with_train_count: Optional[int] = None
    overlap_with_train_percentage: Optional[float] = None
    overlap_with_validation_count: Optional[int] = None
    overlap_with_validation_percentage: Optional[float] = None
    test_partition_match_count: Optional[int] = None
    test_partition_match_percentage: Optional[float] = None
    row_id_generation_method: Optional[str] = None
    incoming_test_row_count: Optional[int] = None
    expected_test_row_count: Optional[int] = None
    stored_test_row_count: Optional[int] = None
    verification_executed: Optional[bool] = None
    verification_status: Optional[str] = None
    verification_reason: Optional[str] = None
    actual_transform_executed: Optional[bool] = None
    post_transform_validation_executed: Optional[bool] = None
    split_strategy: Optional[str] = None
    split_ratios: Optional[Dict[str, float]] = None
    split_provenance: Dict[str, Any] = Field(default_factory=dict)
    row_counts: Dict[str, int]
    column_counts: Dict[str, int]
    schema_info: Dict[str, Any]
    validation_status: ReadinessStatus
    warnings: List[PreparationWarning]
    leakage_status: str  # PASS | BLOCKED | NOT_APPLICABLE
    artifacts: Dict[str, str]
    checksums: Dict[str, str]
    total_missing_cells: int = 0
    col_missing_percentages: Dict[str, float] = Field(default_factory=dict)
    quality_summary: Dict[str, Any] = Field(default_factory=dict)
