from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from pydantic import BaseModel
from backend.ml.config import TargetTypeEnum

class TargetAnalysisResult(BaseModel):
    target_column: str
    target_type: TargetTypeEnum
    confidence: float
    is_ambiguous: bool
    requires_review: bool
    evidence: Dict[str, Any]

def analyze_target(df: pd.DataFrame, target_column: str) -> TargetAnalysisResult:
    """Validates target column presence, isolates target series, and deterministically detects target type with evidence."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in dataset.")
        
    s = df[target_column]
    non_null_s = s.dropna()
    total_count = len(df)
    missing_count = int(s.isna().sum())
    unique_count = int(non_null_s.nunique())
    
    if len(non_null_s) == 0:
        raise ValueError(f"Target column '{target_column}' contains only null values.")

    dtype_str = str(s.dtype)
    cardinality_ratio = round(unique_count / len(non_null_s), 4) if len(non_null_s) > 0 else 0.0

    target_type: TargetTypeEnum
    confidence: float = 1.0
    is_ambiguous: bool = False
    requires_review: bool = False
    
    # 1. Binary Classification
    if unique_count == 2:
        target_type = TargetTypeEnum.BINARY_CLASSIFICATION
        confidence = 1.0
        
    # 2. Datetime Target
    elif pd.api.types.is_datetime64_any_dtype(s):
        target_type = TargetTypeEnum.DATETIME_TARGET
        confidence = 0.95
        
    # 3. Categorical / String Target -> Multiclass or Numeric Coerced Regression
    elif pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(s):
        s_num = pd.to_numeric(s, errors="coerce")
        non_null_cnt = len(non_null_s)
        if non_null_cnt > 0 and (s_num.notna().sum() / non_null_cnt) >= 0.90 and s_num.dropna().nunique() > 20:
            target_type = TargetTypeEnum.REGRESSION
            confidence = 0.90
        else:
            target_type = TargetTypeEnum.MULTICLASS_CLASSIFICATION
            confidence = 0.95
        
    # 4. Numeric Integer Target
    elif pd.api.types.is_integer_dtype(s):
        if unique_count <= 20:
            target_type = TargetTypeEnum.MULTICLASS_CLASSIFICATION
            confidence = 0.85
            is_ambiguous = True
            requires_review = True
        else:
            target_type = TargetTypeEnum.REGRESSION
            confidence = 0.90
            
    # 5. Numeric Float Target
    elif pd.api.types.is_float_dtype(s):
        if unique_count <= 10:
            # Low cardinality float target (e.g. 0.0 vs 1.0 or discrete ratings 1.0, 2.0, 3.0)
            target_type = TargetTypeEnum.MULTICLASS_CLASSIFICATION
            confidence = 0.75
            is_ambiguous = True
            requires_review = True
        else:
            target_type = TargetTypeEnum.REGRESSION
            confidence = 1.0
            
    else:
        target_type = TargetTypeEnum.MULTICLASS_CLASSIFICATION
        confidence = 0.60
        is_ambiguous = True
        requires_review = True

    # Distribution preview
    if unique_count <= 20:
        val_counts = non_null_s.value_counts().head(20).to_dict()
        val_counts_clean = {str(k): int(v) for k, v in val_counts.items()}
    else:
        val_counts_clean = {
            "min": float(non_null_s.min()) if np.issubdtype(non_null_s.dtype, np.number) else str(non_null_s.min()),
            "max": float(non_null_s.max()) if np.issubdtype(non_null_s.dtype, np.number) else str(non_null_s.max()),
            "mean": float(non_null_s.mean()) if np.issubdtype(non_null_s.dtype, np.number) else None
        }

    evidence = {
        "column": target_column,
        "dtype": dtype_str,
        "total_count": total_count,
        "missing_count": missing_count,
        "unique_count": unique_count,
        "cardinality_ratio": cardinality_ratio,
        "distribution_preview": val_counts_clean
    }

    return TargetAnalysisResult(
        target_column=target_column,
        target_type=target_type,
        confidence=confidence,
        is_ambiguous=is_ambiguous,
        requires_review=requires_review,
        evidence=evidence
    )

def separate_features_and_target(df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Separates feature matrix X and target series y early in the pipeline."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in DataFrame.")
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()
    return X, y
