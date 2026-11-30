from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel
from backend.quality.outliers import detect_outliers_iqr, detect_outliers_zscore
from backend.profiling.schema_detector import classify_dataset_schema

class ColumnOutlierSummary(BaseModel):
    column_name: str
    iqr_outlier_count: int
    iqr_outlier_percentage: float
    lower_bound: float
    upper_bound: float
    zscore_outlier_count: int
    zscore_outlier_percentage: float

class EDAOutlierReport(BaseModel):
    total_numerical_columns_scanned: int
    total_outliers_detected: int
    column_outliers: Dict[str, ColumnOutlierSummary]

def analyze_outliers(df: pd.DataFrame, schema_info: Optional[Dict[str, Any]] = None) -> EDAOutlierReport:
    """Computes analytical reporting for IQR and Z-score outliers exclusively across continuous non-binary numerical features."""
    if schema_info is None:
        schema_info = classify_dataset_schema(df)
        
    classifications = schema_info.get("column_classifications", {})
    col_outliers: Dict[str, ColumnOutlierSummary] = {}
    total_outliers = 0
    scanned_count = 0

    for col in df.columns:
        col_str = str(col)
        cls = classifications.get(col_str, {})
        f_role = cls.get("semantic_role", cls.get("feature_role", cls.get("primary_type")))
        
        # Exclude boolean, binary, identifier, datetime, constant, categorical
        if (
            cls.get("binary_status") or
            cls.get("boolean_status") or
            cls.get("identifier_status") or
            cls.get("datetime_status") or
            cls.get("constant_status") or
            f_role in ["boolean", "binary", "identifier", "group_id", "datetime", "constant", "categorical", "high_cardinality_categorical", "text"]
        ):
            continue

        s = pd.to_numeric(df[col_str], errors="coerce").dropna()
        if len(s) < 5 or s.nunique() <= 2:
            continue

        scanned_count += 1
        iqr_res = detect_outliers_iqr(s)
        iqr_cnt = iqr_res.get("flagged_count", 0)
        bounds = iqr_res.get("bounds") or {"lower": 0.0, "upper": 0.0}

        z_res = detect_outliers_zscore(s)
        z_cnt = z_res.get("flagged_count", 0)

        total_outliers += iqr_cnt

        col_outliers[col_str] = ColumnOutlierSummary(
            column_name=col_str,
            iqr_outlier_count=iqr_cnt,
            iqr_outlier_percentage=round(iqr_cnt / len(s), 4) if len(s) > 0 else 0.0,
            lower_bound=bounds.get("lower", 0.0),
            upper_bound=bounds.get("upper", 0.0),
            zscore_outlier_count=z_cnt,
            zscore_outlier_percentage=round(z_cnt / len(s), 4) if len(s) > 0 else 0.0
        )

    return EDAOutlierReport(
        total_numerical_columns_scanned=scanned_count,
        total_outliers_detected=total_outliers,
        column_outliers=col_outliers
    )

def analyze_all_outliers(df: pd.DataFrame, schema_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dict wrapper for analyze_outliers returning flattened list summaries."""
    rep = analyze_outliers(df, schema_info=schema_info)
    summaries_list = []
    for col, summary in rep.column_outliers.items():
        summaries_list.append({
            "column": col,
            "iqr_outlier_count": summary.iqr_outlier_count,
            "iqr_outlier_pct": summary.iqr_outlier_percentage * 100.0,
            "lower_bound": summary.lower_bound,
            "upper_bound": summary.upper_bound,
            "zscore_outlier_count": summary.zscore_outlier_count,
            "zscore_outlier_pct": summary.zscore_outlier_percentage * 100.0
        })

    return {
        "total_numerical_columns_scanned": rep.total_numerical_columns_scanned,
        "total_outliers_detected": rep.total_outliers_detected,
        "column_outlier_summaries": summaries_list
    }

