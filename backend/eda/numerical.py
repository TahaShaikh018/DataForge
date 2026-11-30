from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel
from backend.eda.distributions import classify_distribution_shape


class NumericalColumnAnalysis(BaseModel):
    column_name: str
    total_count: int
    non_null_count: int
    missing_count: int
    missing_percentage: float
    mean: float
    median: float
    mode: Optional[float]
    std: float
    variance: float
    min: float
    max: float
    range: float
    q1: float
    q3: float
    iqr: float
    skewness: float
    kurtosis: float
    percentiles: Dict[str, float]
    distribution: Dict[str, Any]

def analyze_numerical_columns(df: pd.DataFrame) -> Dict[str, NumericalColumnAnalysis]:
    """Computes comprehensive summary statistics, percentiles, and distribution shapes for all numerical columns."""
    results: Dict[str, NumericalColumnAnalysis] = {}

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            continue

        s = df[col]
        non_null_s = s.dropna().astype(float)
        n_total = len(df)
        n_non_null = len(non_null_s)
        n_missing = n_total - n_non_null
        missing_rate = round(n_missing / n_total, 4) if n_total > 0 else 0.0

        if n_non_null == 0:
            continue

        mean_val = float(non_null_s.mean())
        median_val = float(non_null_s.median())
        mode_vals = non_null_s.mode()
        mode_val = float(mode_vals.iloc[0]) if len(mode_vals) > 0 else None

        std_val = float(non_null_s.std(ddof=1)) if n_non_null > 1 else 0.0
        var_val = float(non_null_s.var(ddof=1)) if n_non_null > 1 else 0.0
        min_val = float(non_null_s.min())
        max_val = float(non_null_s.max())
        range_val = max_val - min_val

        q1_val = float(non_null_s.quantile(0.25))
        q3_val = float(non_null_s.quantile(0.75))
        iqr_val = q3_val - q1_val

        skew_val = float(non_null_s.skew()) if n_non_null >= 3 else 0.0
        kurt_val = float(non_null_s.kurt()) if n_non_null >= 4 else 0.0

        pct_keys = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        pcts_map = {f"p_{int(p*100)}": round(float(non_null_s.quantile(p)), 4) for p in pct_keys}

        dist_info = classify_distribution_shape(non_null_s)

        results[col] = NumericalColumnAnalysis(
            column_name=col,
            total_count=n_total,
            non_null_count=n_non_null,
            missing_count=n_missing,
            missing_percentage=missing_rate,
            mean=round(mean_val, 4),
            median=round(median_val, 4),
            mode=round(mode_val, 4) if mode_val is not None else None,
            std=round(std_val, 4),
            variance=round(var_val, 4),
            min=round(min_val, 4),
            max=round(max_val, 4),
            range=round(range_val, 4),
            q1=round(q1_val, 4),
            q3=round(q3_val, 4),
            iqr=round(iqr_val, 4),
            skewness=round(skew_val, 4),
            kurtosis=round(kurt_val, 4),
            percentiles=pcts_map,
            distribution=dist_info
        )

    return results


def compute_numerical_summary(series: pd.Series) -> Dict[str, Any]:
    """Computes numerical summary for a single pandas Series."""
    df_temp = pd.DataFrame({series.name or "col": series})
    res_map = analyze_numerical_columns(df_temp)
    if not res_map:
        return {}
    num_res = list(res_map.values())[0]
    res_dict = num_res.model_dump()
    res_dict["column"] = series.name or "col"
    res_dict["count"] = num_res.non_null_count
    res_dict["distribution_shape"] = num_res.distribution.get("shape")
    return res_dict


def compute_all_numerical_summaries(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Computes summaries for all numerical columns in DataFrame."""
    summaries = []
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
    for col in num_cols:
        summaries.append(compute_numerical_summary(df[col]))
    return summaries

