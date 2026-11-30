from typing import Dict, Any, List
import pandas as pd
import numpy as np

def detect_outliers_iqr(series: pd.Series) -> Dict[str, Any]:
    non_null = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    N = len(non_null)
    if N < 4:
        return {"method": "IQR", "flagged_count": 0, "flagged_rate": 0.0, "bounds": None, "sample_size": N}
        
    q25 = float(non_null.quantile(0.25))
    q75 = float(non_null.quantile(0.75))
    iqr = q75 - q25
    lower_bound = q25 - 1.5 * iqr
    upper_bound = q75 + 1.5 * iqr
    
    outliers = non_null[(non_null < lower_bound) | (non_null > upper_bound)]
    cnt = len(outliers)
    return {
        "method": "IQR",
        "flagged_count": cnt,
        "flagged_rate": round(cnt / N, 4) if N > 0 else 0.0,
        "bounds": {"lower": round(lower_bound, 4), "upper": round(upper_bound, 4)},
        "sample_size": N
    }

def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> Dict[str, Any]:
    non_null = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    N = len(non_null)
    if N < 4:
        return {"method": "Z-Score", "flagged_count": 0, "flagged_rate": 0.0, "threshold": threshold, "sample_size": N}
        
    mean = non_null.mean()
    std = non_null.std()
    if std == 0:
        return {"method": "Z-Score", "flagged_count": 0, "flagged_rate": 0.0, "threshold": threshold, "sample_size": N}
        
    z_scores = (non_null - mean) / std
    cnt = int((z_scores.abs() > threshold).sum())
    return {
        "method": "Z-Score",
        "flagged_count": cnt,
        "flagged_rate": round(cnt / N, 4) if N > 0 else 0.0,
        "threshold": threshold,
        "sample_size": N
    }

def detect_outliers_mad(series: pd.Series, threshold: float = 3.5) -> Dict[str, Any]:
    """Modified Z-Score using Median Absolute Deviation (MAD)."""
    non_null = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    N = len(non_null)
    if N < 4:
        return {"method": "Modified Z-Score (MAD)", "flagged_count": 0, "flagged_rate": 0.0, "threshold": threshold, "sample_size": N}
        
    median = non_null.median()
    mad = (non_null - median).abs().median()
    if mad == 0:
        return {"method": "Modified Z-Score (MAD)", "flagged_count": 0, "flagged_rate": 0.0, "threshold": threshold, "sample_size": N}
        
    modified_z = 0.6745 * (non_null - median).abs() / mad
    cnt = int((modified_z > threshold).sum())
    return {
        "method": "Modified Z-Score (MAD)",
        "flagged_count": cnt,
        "flagged_rate": round(cnt / N, 4) if N > 0 else 0.0,
        "threshold": threshold,
        "sample_size": N
    }

def analyze_outliers(df: pd.DataFrame, schema_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Runs outlier detection methods exclusively across continuous numerical non-identifier columns."""
    results = []
    
    for col in df.columns:
        col_str = str(col)
        classification = schema_info.get("column_classifications", {}).get(col_str, {})
        p_type = classification.get("primary_type")
        f_role = classification.get("feature_role", p_type)
        
        # Exclude boolean, binary, identifier, datetime, constant, categorical
        if f_role in ["boolean", "binary", "identifier", "group_id", "datetime", "constant", "categorical", "high_cardinality_categorical", "text"]:
            continue

        series = df[col_str]
        non_null = series.dropna()
        N = len(non_null)
        unique_cnt = non_null.nunique()
        
        # Continuous numeric check: numerical type, non-binary, cardinality > 2
        if (p_type == "numerical" or f_role in ["continuous_numeric", "discrete_numeric"]) and unique_cnt > 2:
            is_statistically_unreliable = N < 15

            
            iqr_res = detect_outliers_iqr(series)
            z_res = detect_outliers_zscore(series)
            mad_res = detect_outliers_mad(series)
            
            # Max flagged across methods
            max_flagged = max(iqr_res["flagged_count"], z_res["flagged_count"], mad_res["flagged_count"])
            
            if max_flagged > 0 or is_statistically_unreliable:
                results.append({
                    "column": col_str,
                    "sample_size": N,
                    "is_statistically_unreliable": is_statistically_unreliable,
                    "iqr_analysis": iqr_res,
                    "zscore_analysis": z_res,
                    "mad_analysis": mad_res,
                    "max_flagged_count": max_flagged
                })

    return results


def detect_outliers(df: pd.DataFrame, method: str = "iqr") -> Dict[str, Any]:
    """Backwards-compatible wrapper returning outlier summary and details."""
    from backend.profiling.schema_detector import classify_dataset_schema
    schema_info = classify_dataset_schema(df)
    results = analyze_outliers(df, schema_info)
    summary = {item["column"]: {"outlier_count": item["max_flagged_count"]} for item in results}
    return {"summary": summary, "details": results}

