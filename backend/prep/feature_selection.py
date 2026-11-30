from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

def resolve_and_validate_features(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
    excluded_columns: Optional[List[str]] = None
) -> Tuple[List[str], List[str]]:
    """
    Resolves the final list of feature columns and excluded columns.
    Ensures target is not included in X, all requested features exist, and feature set is non-empty.
    Excludes identifiers (e.g. customerID), constant, and all-null features by default unless overridden.
    """
    from backend.ml.exclusion import analyze_feature_exclusions

    all_cols = list(df.columns)
    excluded = set(excluded_columns) if excluded_columns else set()

    if target_column:
        excluded.add(target_column)

    if feature_columns:
        # User explicit override
        missing_requested = [c for c in feature_columns if c not in all_cols]
        if missing_requested:
            raise ValueError(f"Requested feature columns not found in dataset: {missing_requested}")
        final_features = [c for c in feature_columns if c not in excluded]
    else:
        # Default automatic exclusion (identifiers, constant, all-null)
        df_x = df[[c for c in all_cols if c not in excluded]].copy()
        ex_report = analyze_feature_exclusions(df_x, user_excluded_columns=list(excluded))
        final_features = ex_report.retained_features
        for ef in ex_report.excluded_features:
            excluded.add(ef.column)

    if not final_features:
        raise ValueError("Resolved feature set is empty after exclusions.")

    # Duplicate check
    if len(final_features) != len(set(final_features)):
        raise ValueError("Duplicate feature names detected in feature set.")

    return final_features, list(excluded)


def build_feature_lineage(
    df: pd.DataFrame,
    target_column: Optional[str],
    selected_raw_features: List[str],
    excluded_columns: List[str],
    exclusion_reasons: Optional[Dict[str, str]] = None,
    transformed_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Constructs canonical feature lineage structure:
    source_column -> role -> selected/excluded -> exclusion_reason -> transformations -> generated_output_columns
    """
    from backend.profiling.schema_detector import classify_column

    lineage = {}
    ex_reasons = exclusion_reasons or {}

    for col in df.columns:
        col_str = str(col)
        cls = classify_column(df[col], col_str)

        is_target = col_str == target_column
        is_selected = col_str in selected_raw_features
        is_excluded = col_str in excluded_columns or (is_target and not is_selected)

        reason = None
        if is_target:
            reason = "Target column separated from feature matrix"
        elif is_excluded:
            reason = ex_reasons.get(col_str, "User configuration exclusion or high-cardinality ID classification")

        output_cols = []
        if transformed_df is not None:
            for t_col in transformed_df.columns:
                t_str = str(t_col)
                if t_str == col_str or t_str.startswith(f"{col_str}_"):
                    output_cols.append(t_str)

        lineage[col_str] = {
            "source_column": col_str,
            "original_dtype": cls.get("original_dtype", "unknown"),
            "semantic_role": cls.get("semantic_role", cls.get("feature_role", "unknown")),
            "is_target": is_target,
            "is_selected": is_selected,
            "is_excluded": is_excluded,
            "exclusion_reason": reason,
            "generated_output_columns": output_cols
        }

    return lineage


def validate_inference_schema_compatibility(
    df: pd.DataFrame,
    expected_training_features: List[str]
) -> Dict[str, Any]:
    """
    Validates an incoming testing/inference dataset against the expected training pipeline feature schema.
    """
    current_cols = list(df.columns)
    missing_required = [c for c in expected_training_features if c not in current_cols]
    unexpected_features = [c for c in current_cols if c not in expected_training_features]

    is_compatible = len(missing_required) == 0

    return {
        "is_compatible": is_compatible,
        "expected_features_count": len(expected_training_features),
        "received_features_count": len(current_cols),
        "missing_required_features": missing_required,
        "unexpected_features": unexpected_features
    }
