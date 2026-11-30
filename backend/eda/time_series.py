import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from backend.eda.config import EDAConfig

def detect_time_columns(df: pd.DataFrame) -> List[str]:
    """
    Identifies datetime columns in the DataFrame.
    """
    time_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            time_cols.append(col)
        elif df[col].dtype == 'object' or df[col].dtype == 'string':
            # Check if sample strings are parseable datetimes
            sample = df[col].dropna().head(20)
            if not sample.empty:
                try:
                    parsed = pd.to_datetime(sample, errors='coerce')
                    if parsed.notna().sum() / len(sample) >= 0.8:
                        time_cols.append(col)
                except Exception:
                    pass
    return time_cols


def analyze_time_series(
    df: pd.DataFrame,
    time_col: str,
    target_num_col: Optional[str] = None
) -> Dict[str, Any]:
    """
    Analyzes temporal structure, observation gaps, date ranges, and period-over-period trends.
    """
    series_dt = pd.to_datetime(df[time_col], errors='coerce').dropna().sort_values()
    
    if len(series_dt) < 2:
        return {
            "time_column": time_col,
            "has_valid_time_data": False,
            "error": "Insufficient valid datetime entries."
        }

    min_date = series_dt.min()
    max_date = series_dt.max()
    duration_days = (max_date - min_date).total_seconds() / (24 * 3600)

    # Time gaps analysis
    diffs = series_dt.diff().dropna()
    avg_gap_seconds = float(diffs.dt.total_seconds().mean()) if not diffs.empty else 0.0
    median_gap_seconds = float(diffs.dt.total_seconds().median()) if not diffs.empty else 0.0

    # Gap regularity: if std / mean is small, it's regular
    gap_std = float(diffs.dt.total_seconds().std()) if len(diffs) > 1 else 0.0
    is_regular_sampling = bool(gap_std < 0.2 * avg_gap_seconds) if avg_gap_seconds > 0 else True

    result: Dict[str, Any] = {
        "time_column": time_col,
        "has_valid_time_data": True,
        "total_time_records": len(series_dt),
        "min_timestamp": min_date.isoformat(),
        "max_timestamp": max_date.isoformat(),
        "duration_days": round(duration_days, 2),
        "avg_gap_seconds": round(avg_gap_seconds, 2),
        "median_gap_seconds": round(median_gap_seconds, 2),
        "is_regular_sampling": is_regular_sampling,
        "temporal_gaps_detected": not is_regular_sampling
    }

    # If target numerical column provided, compute trend and period-over-period metrics
    if target_num_col and target_num_col in df.columns:
        ts_df = pd.DataFrame({
            "time": pd.to_datetime(df[time_col], errors='coerce'),
            "val": pd.to_numeric(df[target_num_col], errors='coerce')
        }).dropna().sort_values("time")

        if len(ts_df) >= 4:
            half = len(ts_df) // 2
            first_half_mean = float(ts_df["val"].iloc[:half].mean())
            second_half_mean = float(ts_df["val"].iloc[half:].mean())
            
            pop_change = second_half_mean - first_half_mean
            pop_pct_change = (pop_change / abs(first_half_mean) * 100.0) if first_half_mean != 0 else 0.0

            trend_direction = "STABLE"
            if pop_pct_change > 5.0:
                trend_direction = "UPWARD"
            elif pop_pct_change < -5.0:
                trend_direction = "DOWNWARD"

            result["trend_analysis"] = {
                "target_column": target_num_col,
                "first_half_mean": round(first_half_mean, 4),
                "second_half_mean": round(second_half_mean, 4),
                "period_over_period_change": round(pop_change, 4),
                "period_over_period_pct_change": round(pop_pct_change, 2),
                "trend_direction": trend_direction
            }

    return result


def analyze_all_time_series(
    df: pd.DataFrame,
    config: Optional[EDAConfig] = None
) -> Dict[str, Any]:
    """
    Detects and analyzes all time series columns in the dataset.
    """
    time_cols = detect_time_columns(df)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
    
    time_results = []
    for t_col in time_cols:
        target_num = num_cols[0] if num_cols else None
        res = analyze_time_series(df, t_col, target_num)
        time_results.append(res)

    return {
        "num_time_series_columns": len(time_cols),
        "time_series_analyses": time_results
    }
