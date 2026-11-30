from typing import Dict, Any
import pandas as pd
import numpy as np

def classify_distribution_shape(series: pd.Series) -> Dict[str, Any]:
    """Deterministically classifies distribution shape using strict precedence rules."""
    non_null = series.dropna().astype(float)
    n = len(non_null)

    if n < 5:
        return {
            "shape": "INSUFFICIENT_DATA",
            "trigger_metric": "sample_size",
            "metric_value": n,
            "description": "Insufficient non-null observations (< 5) to classify distribution."
        }

    # 1. NEAR_CONSTANT Check
    top_val_count = non_null.value_counts().iloc[0]
    top_ratio = top_val_count / n
    if top_ratio >= 0.99:
        return {
            "shape": "NEAR_CONSTANT",
            "trigger_metric": "top_value_ratio",
            "metric_value": round(top_ratio, 4),
            "description": f"Near-constant distribution with {top_ratio:.1%} identical values."
        }

    # 2. ZERO_INFLATED Check
    zero_count = int((non_null == 0).sum())
    zero_ratio = zero_count / n
    if zero_ratio >= 0.30:
        return {
            "shape": "ZERO_INFLATED",
            "trigger_metric": "zero_ratio",
            "metric_value": round(zero_ratio, 4),
            "description": f"Zero-inflated distribution with {zero_ratio:.1%} exact zeros."
        }

    skew = float(non_null.skew()) if n >= 3 else 0.0
    kurt = float(non_null.kurt()) if n >= 4 else 0.0

    # 3. HEAVY_TAILED Check
    if kurt > 3.0:
        return {
            "shape": "HEAVY_TAILED",
            "trigger_metric": "kurtosis",
            "metric_value": round(kurt, 4),
            "description": f"Heavy-tailed distribution with high excess kurtosis ({kurt:.2f})."
        }

    # 4. POSITIVELY_SKEWED Check
    if skew > 1.0:
        return {
            "shape": "POSITIVELY_SKEWED",
            "trigger_metric": "skewness",
            "metric_value": round(skew, 4),
            "description": f"Positively right-skewed distribution (skewness = {skew:.2f})."
        }

    # 5. NEGATIVELY_SKEWED Check
    if skew < -1.0:
        return {
            "shape": "NEGATIVELY_SKEWED",
            "trigger_metric": "skewness",
            "metric_value": round(skew, 4),
            "description": f"Negatively left-skewed distribution (skewness = {skew:.2f})."
        }

    # 6. SYMMETRIC Check
    return {
        "shape": "SYMMETRIC",
        "trigger_metric": "skewness",
        "metric_value": round(skew, 4),
        "description": f"Approximately symmetric distribution (skewness = {skew:.2f})."
    }


def classify_all_distributions(df: pd.DataFrame) -> list:
    """Scans all numerical columns and classifies their distribution shapes."""
    results = []
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
    for col in num_cols:
        res = classify_distribution_shape(df[col])
        res["column"] = col
        results.append(res)
    return results

