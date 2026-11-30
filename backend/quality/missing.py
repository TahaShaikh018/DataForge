from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

DEFAULT_MISSING_TOKENS = {"", " ", "na", "n/a", "null", "none", "?", "nan", "missing"}

def normalize_missing_series(series: pd.Series, custom_tokens: Optional[List[str]] = None) -> pd.Series:
    """Replaces whitespace-only strings and configured missing tokens with np.nan for object/string series."""
    if not (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series)):
        return series
    
    tokens = set(t.lower() for t in (custom_tokens or [])) | DEFAULT_MISSING_TOKENS
    s_str = series.astype(str)
    s_cleaned = s_str.str.strip().str.lower()
    
    # Mask NaNs, empty strings, and configured missing tokens
    mask = series.isna() | s_cleaned.isin(tokens) | (s_str.str.strip() == "")
    
    res = series.copy()
    res[mask] = np.nan
    return res

def normalize_missing_values(df: pd.DataFrame, custom_tokens: Optional[List[str]] = None) -> pd.DataFrame:
    """Applies missing value normalization across all object/string columns of a DataFrame."""
    df_clean = df.copy()
    for col in df_clean.columns:
        if pd.api.types.is_object_dtype(df_clean[col]) or isinstance(df_clean[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df_clean[col]):
            df_clean[col] = normalize_missing_series(df_clean[col], custom_tokens)
    return df_clean

def analyze_missingness(df: pd.DataFrame, schema_info: Dict[str, Any], custom_tokens: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Analyzes missingness across columns and rows in detail, accounting for normalized missing tokens."""
    total_rows = len(df)
    results = []
    
    df_norm = normalize_missing_values(df, custom_tokens)
    
    for col in df_norm.columns:
        col_str = str(col)
        series = df_norm[col]
        missing_count = int(series.isna().sum())
        
        if missing_count == 0:
            continue
            
        missing_rate = round(missing_count / total_rows, 4) if total_rows > 0 else 0.0
        classification = schema_info.get("column_classifications", {}).get(col_str, {})
        p_type = classification.get("primary_type", "unknown")
        
        results.append({
            "column": col_str,
            "missing_count": missing_count,
            "missing_rate": missing_rate,
            "primary_type": p_type,
            "non_null_count": total_rows - missing_count,
            "is_identifier": p_type == "identifier"
        })
        
    return results

