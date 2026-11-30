from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel
from backend.quality.missing import normalize_missing_series

class ExcludedFeatureInfo(BaseModel):
    column: str
    reason: str
    evidence: Dict[str, Any]
    source_rule: str
    approval_status: str  # "AUTO_EXCLUDED" or "REQUIRES_APPROVAL"

class FeatureExclusionReport(BaseModel):
    retained_features: List[str]
    excluded_features: List[ExcludedFeatureInfo]

def analyze_feature_exclusions(
    X: pd.DataFrame,
    user_excluded_columns: List[str],
    schema_info: Optional[Dict[str, Any]] = None
) -> FeatureExclusionReport:
    """Evaluates features and determines which should be excluded prior to ML model training."""
    retained: List[str] = []
    excluded: List[ExcludedFeatureInfo] = []
    
    user_excluded_set = set(user_excluded_columns)
    
    schema_cols_map = {}
    if schema_info and "columns" in schema_info:
        schema_cols_map = {c["column_name"]: c for c in schema_info["columns"]}

    for col in X.columns:
        s = X[col]
        norm_s = normalize_missing_series(s)
        non_null_s = norm_s.dropna()
        n_total = len(X)
        n_non_null = len(non_null_s)
        n_unique = int(non_null_s.nunique()) if n_non_null > 0 else 0
        uniq_ratio = round(n_unique / n_non_null, 4) if n_non_null > 0 else 0.0
        col_lower = col.lower()
        
        # 1. User Explicitly Excluded
        if col in user_excluded_set:
            excluded.append(ExcludedFeatureInfo(
                column=col,
                reason="User explicitly requested column exclusion.",
                evidence={"user_excluded": True},
                source_rule="RULE_USER_EXCLUSION",
                approval_status="AUTO_EXCLUDED"
            ))
            continue
            
        # 2. All-Null Column
        if n_non_null == 0:
            excluded.append(ExcludedFeatureInfo(
                column=col,
                reason="Column contains 100% missing values.",
                evidence={"missing_rate": 1.0, "total_rows": n_total},
                source_rule="RULE_EXCLUDE_ALL_NULL",
                approval_status="AUTO_EXCLUDED"
            ))
            continue
            
        # 3. Constant or Near-Constant Column
        if n_unique == 1:
            excluded.append(ExcludedFeatureInfo(
                column=col,
                reason="Column is constant (single unique value).",
                evidence={"unique_count": 1, "value": str(non_null_s.iloc[0])},
                source_rule="RULE_EXCLUDE_CONSTANT",
                approval_status="AUTO_EXCLUDED"
            ))
            continue
            
        if n_non_null > 0:
            top_val_count = non_null_s.value_counts().iloc[0]
            top_val_ratio = top_val_count / n_non_null
            if top_val_ratio >= 0.99 and n_total >= 100:
                excluded.append(ExcludedFeatureInfo(
                    column=col,
                    reason=f"Column is near-constant ({top_val_ratio:.1%} identical values).",
                    evidence={"top_value_ratio": round(top_val_ratio, 4), "top_value_count": int(top_val_count)},
                    source_rule="RULE_EXCLUDE_NEAR_CONSTANT",
                    approval_status="AUTO_EXCLUDED"
                ))
                continue

        # 4. Identifier Columns
        is_schema_id = False
        if col in schema_cols_map:
            cls_info = schema_cols_map[col]
            is_schema_id = (
                cls_info.get("is_identifier", False)
                or cls_info.get("primary_classification") == "identifier"
                or cls_info.get("primary_type") == "identifier"
                or cls_info.get("semantic_role") == "identifier"
                or cls_info.get("feature_role") == "identifier"
            )
            
        id_name_hints = ["id", "uuid", "key", "email", "ssn", "hash", "guid", "pk"]
        has_id_name = any(
            col_lower == hint
            or col_lower.endswith(f"_{hint}")
            or col_lower.startswith(f"{hint}_")
            or col_lower.endswith(hint)
            or col_lower.startswith(hint)
            for hint in id_name_hints
        )
        
        if is_schema_id or has_id_name:
            excluded.append(ExcludedFeatureInfo(
                column=col,
                reason="Column identified as entity identifier, semantic identifier, or primary/foreign key.",
                evidence={"is_schema_id": is_schema_id, "has_id_name": has_id_name, "unique_ratio": uniq_ratio},
                source_rule="RULE_EXCLUDE_IDENTIFIER",
                approval_status="AUTO_EXCLUDED"
            ))
            continue

        # 5. Check Numeric Coercibility prior to High-Cardinality Categorical Exclusion
        if not pd.api.types.is_numeric_dtype(s) and n_non_null > 0:
            coerced = pd.to_numeric(non_null_s, errors="coerce")
            valid_num_ratio = float(coerced.notna().sum() / n_non_null)
            if valid_num_ratio >= 0.90:
                retained.append(col)
                continue

        # 6. High-Cardinality Categorical Features
        is_text_or_obj = pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or isinstance(s.dtype, pd.StringDtype)
        if is_text_or_obj and (n_unique > 100 or (uniq_ratio > 0.2 and n_total > 50)):
            excluded.append(ExcludedFeatureInfo(
                column=col,
                reason=f"High-cardinality categorical feature ({n_unique} unique values). Recommendation: Exclude to prevent dimension explosion.",
                evidence={"unique_count": n_unique, "unique_ratio": uniq_ratio, "dtype": str(s.dtype)},
                source_rule="RULE_EXCLUDE_HIGH_CARDINALITY",
                approval_status="REQUIRES_APPROVAL"
            ))
            continue

        retained.append(col)

    return FeatureExclusionReport(
        retained_features=retained,
        excluded_features=excluded
    )

