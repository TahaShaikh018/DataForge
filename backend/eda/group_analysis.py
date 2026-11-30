import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from backend.eda.config import EDAConfig

def analyze_group_behavior(
    df: pd.DataFrame,
    group_col: str,
    target_num_col: str,
    top_n_groups: int = 10
) -> Optional[Dict[str, Any]]:
    """
    Performs group-by statistical aggregation of target_num_col across groups defined by group_col.
    Flags small groups with N < 5.
    """
    if group_col not in df.columns or target_num_col not in df.columns:
        return None

    clean_df = df[[group_col, target_num_col]].dropna()
    if clean_df.empty:
        return None

    group_counts = clean_df[group_col].value_counts()
    if group_counts.empty:
        return None

    # Get top groups by frequency
    top_groups = group_counts.head(top_n_groups).index.tolist()
    
    group_summaries = []
    small_group_warnings = []

    for group_val in top_groups:
        subset = clean_df[clean_df[group_col] == group_val][target_num_col]
        count = len(subset)
        
        if count < 5:
            small_group_warnings.append({
                "group_val": str(group_val),
                "count": count,
                "warning": f"Group '{group_val}' has insufficient sample size (N={count} < 5) for reliable estimation."
            })

        mean_val = float(subset.mean())
        std_val = float(subset.std()) if count > 1 else 0.0
        median_val = float(subset.median())
        min_val = float(subset.min())
        max_val = float(subset.max())

        group_summaries.append({
            "group_value": str(group_val),
            "sample_size": count,
            "mean": mean_val,
            "std": std_val,
            "median": median_val,
            "min": min_val,
            "max": max_val
        })

    # Sort group summaries by mean descending to identify top and bottom groups
    sorted_by_mean = sorted(group_summaries, key=lambda x: x["mean"], reverse=True)
    top_rankings = sorted_by_mean[:3]
    bottom_rankings = sorted_by_mean[-3:] if len(sorted_by_mean) >= 3 else sorted_by_mean

    return {
        "group_column": group_col,
        "target_numerical_column": target_num_col,
        "total_groups_evaluated": len(group_summaries),
        "group_summaries": group_summaries,
        "top_groups_by_mean": top_rankings,
        "bottom_groups_by_mean": bottom_rankings,
        "small_group_warnings": small_group_warnings,
        "has_small_groups": len(small_group_warnings) > 0
    }


def analyze_all_group_behaviors(
    df: pd.DataFrame,
    config: Optional[EDAConfig] = None
) -> Dict[str, Any]:
    """
    Scans categorical columns and numerical columns to perform group-by aggregations.
    """
    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]

    group_results = []
    
    # Cap evaluated pairs to avoid combinatorial explosion
    max_evaluations = 20
    eval_count = 0

    for cat_col in cat_cols:
        # Skip high cardinality columns (>50 unique values) as grouping keys
        if df[cat_col].nunique() > 50:
            continue
            
        for num_col in num_cols:
            if eval_count >= max_evaluations:
                break
            res = analyze_group_behavior(df, cat_col, num_col)
            if res:
                group_results.append(res)
                eval_count += 1

    return {
        "num_group_analyses": len(group_results),
        "group_analyses": group_results
    }
