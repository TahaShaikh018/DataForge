from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

def validate_and_separate_target(
    df: pd.DataFrame,
    target_column: Optional[str],
    require_target: bool = False
) -> Tuple[pd.DataFrame, Optional[pd.Series], Dict[str, Any]]:
    """
    Validates target existence, protects target from accidental deletion/transformation,
    and cleanly separates feature matrix X and target vector y.
    """
    if require_target and not target_column:
        raise ValueError("Target column is required for supervised ML preparation modes.")

    if target_column:
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in dataset.")

        y = df[target_column].copy()
        X = df.drop(columns=[target_column]).copy()

        info = {
            "target_configured": True,
            "target_column": target_column,
            "target_missing_count": int(y.isna().sum()),
            "target_dtype": str(y.dtype),
            "feature_matrix_columns": list(X.columns)
        }
        return X, y, info
    else:
        return df.copy(), None, {
            "target_configured": False,
            "target_column": None,
            "feature_matrix_columns": list(df.columns)
        }
