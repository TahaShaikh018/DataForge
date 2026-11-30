import datetime
import math
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from backend.config import LARGE_DATASET_ROW_THRESHOLD
from backend.profiling.schema_detector import classify_dataset_schema

def sanitize_val(val: Any) -> Any:
    """Converts numpy/pandas types to standard JSON-serializable Python types."""
    if pd.isna(val) or val is None:
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (pd.Timestamp, datetime.date, datetime.datetime)):
        return val.isoformat()
    return str(val)

def profile_numerical_column(series: pd.Series) -> Dict[str, Any]:
    num_series = pd.to_numeric(series, errors="coerce")
    non_null = num_series.dropna()
    total = len(series)
    missing = total - len(non_null)
    
    if len(non_null) == 0:
        return {
            "count": total,
            "missing_count": missing,
            "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
            "unique_count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "variance": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "skewness": None,
            "kurtosis": None,
            "zero_count": 0,
            "negative_count": 0
        }

    q25 = float(non_null.quantile(0.25))
    q75 = float(non_null.quantile(0.75))
    iqr = q75 - q25
    std_val = float(non_null.std()) if len(non_null) > 1 else 0.0
    var_val = float(non_null.var()) if len(non_null) > 1 else 0.0
    skew_val = float(non_null.skew()) if len(non_null) > 2 else 0.0
    kurt_val = float(non_null.kurtosis()) if len(non_null) > 3 else 0.0

    return {
        "count": total,
        "missing_count": missing,
        "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
        "unique_count": int(non_null.nunique()),
        "min": sanitize_val(non_null.min()),
        "max": sanitize_val(non_null.max()),
        "mean": sanitize_val(non_null.mean()),
        "median": sanitize_val(non_null.median()),
        "std": sanitize_val(std_val),
        "variance": sanitize_val(var_val),
        "q25": sanitize_val(q25),
        "q75": sanitize_val(q75),
        "iqr": sanitize_val(iqr),
        "skewness": sanitize_val(skew_val),
        "kurtosis": sanitize_val(kurt_val),
        "zero_count": int((non_null == 0).sum()),
        "negative_count": int((non_null < 0).sum())
    }

def profile_categorical_column(series: pd.Series) -> Dict[str, Any]:
    non_null = series.dropna().astype(str)
    total = len(series)
    missing = total - len(non_null)
    
    if len(non_null) == 0:
        return {
            "count": total,
            "missing_count": missing,
            "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
            "unique_count": 0,
            "top_values": [],
            "rare_categories_count": 0
        }

    val_counts = non_null.value_counts()
    unique_cnt = len(val_counts)
    
    # Top 10 frequencies
    top_vals = [{"value": sanitize_val(k), "count": int(v), "frequency": round(v / len(non_null), 4)} for k, v in val_counts.head(10).items()]
    
    # Rare categories (< 5% threshold)
    rare_mask = (val_counts / len(non_null)) < 0.05
    rare_count = int(rare_mask.sum())

    return {
        "count": total,
        "missing_count": missing,
        "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
        "unique_count": unique_cnt,
        "top_values": top_vals,
        "rare_categories_count": rare_count
    }

def profile_datetime_column(series: pd.Series) -> Dict[str, Any]:
    total = len(series)
    dt_series = pd.to_datetime(series, errors="coerce")
    non_null = dt_series.dropna()
    missing = total - len(non_null)
    
    if len(non_null) == 0:
        return {
            "count": total,
            "missing_count": missing,
            "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
            "min_date": None,
            "max_date": None,
            "future_dates_count": 0
        }

    now = pd.Timestamp.now()
    future_count = int((non_null > now).sum())

    return {
        "count": total,
        "missing_count": missing,
        "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
        "min_date": sanitize_val(non_null.min()),
        "max_date": sanitize_val(non_null.max()),
        "future_dates_count": future_count
    }

def profile_text_column(series: pd.Series) -> Dict[str, Any]:
    non_null = series.dropna().astype(str)
    total = len(series)
    missing = total - len(non_null)
    
    if len(non_null) == 0:
        return {
            "count": total,
            "missing_count": missing,
            "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
            "avg_length": 0.0,
            "min_length": 0,
            "max_length": 0,
            "empty_strings_count": 0
        }

    lengths = non_null.str.len()
    empty_strings = int((non_null.str.strip() == "").sum())

    return {
        "count": total,
        "missing_count": missing,
        "missing_rate": round(missing / total, 4) if total > 0 else 0.0,
        "avg_length": round(float(lengths.mean()), 2),
        "min_length": int(lengths.min()),
        "max_length": int(lengths.max()),
        "empty_strings_count": empty_strings
    }

def profile_dataset(df: pd.DataFrame, ingestion_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Generates complete dataset-level and column-level profiling metrics."""
    total_rows = int(df.shape[0])
    total_cols = int(df.shape[1])
    
    is_large = total_rows > LARGE_DATASET_ROW_THRESHOLD
    
    # Dataset level metrics
    memory_bytes = int(df.memory_usage(deep=True).sum())
    total_cells = total_rows * total_cols
    missing_cells = int(df.isna().sum().sum())
    missing_cells_pct = round(missing_cells / total_cells * 100, 2) if total_cells > 0 else 0.0
    
    duplicate_rows_count = int(df.duplicated().sum())
    
    # Schema detection
    schema_info = classify_dataset_schema(df)
    
    # Column profiling & missingness summary
    column_profiles = {}
    column_missingness = []

    for col in df.columns:
        col_str = str(col)
        classification = schema_info["column_classifications"][col_str]
        p_type = classification["primary_type"]
        series = df[col]
        
        stats: Dict[str, Any] = {}
        if p_type in ["numerical"]:
            stats = profile_numerical_column(series)
        elif p_type in ["categorical", "ordinal", "boolean", "constant", "high-cardinality"]:
            stats = profile_categorical_column(series)
        elif p_type in ["datetime"]:
            stats = profile_datetime_column(series)
        elif p_type in ["text", "identifier"]:
            stats = profile_text_column(series)
            if p_type == "identifier":
                stats.update(profile_categorical_column(series))
        else:
            stats = profile_categorical_column(series)

        column_profiles[col_str] = {
            "classification": classification,
            "statistics": stats
        }

        m_cnt = stats.get("missing_count", 0)
        m_rate = stats.get("missing_rate", 0.0)
        column_missingness.append({
            "column": col_str,
            "missing_count": m_cnt,
            "missing_pct": round(m_rate * 100.0, 2)
        })

    missingness_summary = {
        "overall_missing_pct": missing_cells_pct,
        "total_missing_cells": missing_cells,
        "column_missingness": column_missingness
    }

    return {
        "dataset_metadata": ingestion_metadata,
        "is_large_dataset": is_large,
        "dataset_summary": {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "memory_footprint_bytes": memory_bytes,
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "missing_cells_percentage": missing_cells_pct,
            "duplicate_rows_count": duplicate_rows_count,
            "has_duplicates": duplicate_rows_count > 0,
            "ambiguous_columns_count": len(schema_info["ambiguous_columns"]),
            "type_summary": schema_info["type_summary"]
        },
        "schema_intelligence": schema_info,
        "column_profiles": column_profiles,
        "missingness_summary": missingness_summary
    }
