from typing import Dict, Any, List, Tuple
import pandas as pd
from backend.rules.models import ActionItem

class ValidationResult:
    def __init__(self, is_valid: bool, errors: List[str], warnings: List[str]):
        self.is_valid = is_valid
        self.errors = errors
        self.warnings = warnings

def validate_post_transformation(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    actions_executed: List[ActionItem]
) -> ValidationResult:
    """Rigorous post-transformation validation verifying row count deltas, null invariants, and schema integrity."""
    errors = []
    warnings = []
    
    # 1. Expected row count calculation
    expected_rows = len(df_before)
    for act in actions_executed:
        if act.operation == "remove_exact_duplicates":
            dups = int(act.evidence.get("duplicate_rows_count", 0))
            expected_rows -= dups
        elif act.operation == "drop_rows_invalid":
            dropped = int(act.evidence.get("dropped_rows", 0))
            expected_rows -= dropped
            
    actual_rows = len(df_after)
    if actual_rows != expected_rows:
        errors.append(f"Row count mismatch: expected {expected_rows} rows after transformations, but got {actual_rows} rows.")

    # 2. Column drop checks & schema consistency
    expected_dropped_cols = {
        act.column for act in actions_executed 
        if act.column and (act.operation in ["drop_column", "one_hot_encoding", "one_hot", "encoding", "datetime_extraction", "datetime"])
    }
    actual_cols = set(df_after.columns)
    before_cols = set(df_before.columns)
    
    unexpected_dropped = (before_cols - expected_dropped_cols) - actual_cols
    if unexpected_dropped:
        errors.append(f"Unexpected dropped columns detected: {unexpected_dropped}")


    # 3. Missing value invariants for imputed columns
    for act in actions_executed:
        if act.operation in ["mean_imputation", "median_imputation", "mode_imputation", "constant_imputation"]:
            col = act.column
            if col in df_after.columns:
                remaining_nulls = int(df_after[col].isna().sum())
                if remaining_nulls > 0:
                    errors.append(f"Imputation validation failed for column '{col}': {remaining_nulls} null values remain after imputation.")

    # 4. Untouched columns null invariant check (no new nulls introduced in untouched columns)
    modified_cols = {act.column for act in actions_executed if act.column}
    for col in before_cols:
        if col not in modified_cols and col in df_after.columns:
            before_nulls = int(df_before[col].isna().sum())
            after_nulls = int(df_after[col].isna().sum())
            if after_nulls > before_nulls:
                errors.append(f"New null values introduced in untouched column '{col}': before={before_nulls}, after={after_nulls}.")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings
    )
