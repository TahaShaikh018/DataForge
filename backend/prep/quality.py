from typing import Dict, Any, Optional
import pandas as pd

def build_canonical_input_quality_snapshot(
    df_raw: pd.DataFrame,
    target_column: Optional[str] = None
) -> Dict[str, Any]:
    """
    Computes raw per-column missing counts, missing percentages, and overall totals
    BEFORE any transformations, imputation, or row drops occur.
    This serves as the single source of truth for warnings and transformation details.
    """
    if df_raw.empty:
        return {
            "total_rows": 0,
            "total_cols": 0,
            "total_cells": 0,
            "total_missing_cells": 0,
            "overall_completeness_rate": 1.0,
            "col_missing_counts": {},
            "col_missing_percentages": {}
        }

    n_rows = len(df_raw)
    n_cols = len(df_raw.columns)
    total_cells = n_rows * n_cols
    
    col_missing_counts = {}
    col_missing_percentages = {}
    
    for col in df_raw.columns:
        col_str = str(col)
        cnt = int(df_raw[col].isna().sum())
        pct = float(round((cnt / n_rows * 100.0), 2)) if n_rows > 0 else 0.0
        col_missing_counts[col_str] = cnt
        col_missing_percentages[col_str] = pct

    total_missing_cells = sum(col_missing_counts.values())
    overall_completeness = float((total_cells - total_missing_cells) / total_cells) if total_cells > 0 else 1.0

    return {
        "total_rows": n_rows,
        "total_cols": n_cols,
        "total_cells": total_cells,
        "total_missing_cells": total_missing_cells,
        "overall_completeness_rate": round(overall_completeness, 4),
        "col_missing_counts": col_missing_counts,
        "col_missing_percentages": col_missing_percentages
    }
