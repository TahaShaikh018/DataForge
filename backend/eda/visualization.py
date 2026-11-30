import math
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from backend.eda.config import EDAConfig

def sample_for_visualization(df: pd.DataFrame, max_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Returns an isolated subsampled copy of the DataFrame for visualization rendering.
    Source DataFrame remains completely untouched.
    """
    if len(df) <= max_samples:
        return df.copy()
    return df.sample(n=max_samples, random_state=seed).copy()


def build_histogram_payload(series: pd.Series, col_name: str, num_bins: int = 20) -> Optional[Dict[str, Any]]:
    """
    Computes binned histogram payload (bin edges, bin counts, bin centers).
    """
    clean_series = pd.to_numeric(series, errors='coerce').dropna()
    if clean_series.empty:
        return None

    counts, bin_edges = np.histogram(clean_series, bins=num_bins)
    bin_centers = [(bin_edges[i] + bin_edges[i+1]) / 2.0 for i in range(len(counts))]

    bins_payload = []
    for i in range(len(counts)):
        bins_payload.append({
            "bin_start": float(bin_edges[i]),
            "bin_end": float(bin_edges[i+1]),
            "bin_center": float(bin_centers[i]),
            "count": int(counts[i])
        })

    return {
        "chart_type": "histogram",
        "column": col_name,
        "total_count": len(clean_series),
        "num_bins": len(bins_payload),
        "bins": bins_payload
    }


def build_boxplot_payload(series: pd.Series, col_name: str) -> Optional[Dict[str, Any]]:
    """
    Computes boxplot payload (min, q1, median, q3, max, iqr, whiskers, outliers).
    """
    clean_series = pd.to_numeric(series, errors='coerce').dropna()
    if clean_series.empty:
        return None

    q1 = float(clean_series.quantile(0.25))
    median = float(clean_series.median())
    q3 = float(clean_series.quantile(0.75))
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    non_outliers = clean_series[(clean_series >= lower_bound) & (clean_series <= upper_bound)]
    outliers = clean_series[(clean_series < lower_bound) | (clean_series > upper_bound)]

    lower_whisker = float(non_outliers.min()) if not non_outliers.empty else q1
    upper_whisker = float(non_outliers.max()) if not non_outliers.empty else q3

    # Limit sampled outliers returned in visualization payload to 100
    outlier_list = [float(val) for val in outliers.head(100).values]

    return {
        "chart_type": "boxplot",
        "column": col_name,
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_whisker": lower_whisker,
        "upper_whisker": upper_whisker,
        "outlier_count": len(outliers),
        "sample_outliers": outlier_list
    }


def build_bar_chart_payload(series: pd.Series, col_name: str, top_n: int = 15) -> Optional[Dict[str, Any]]:
    """
    Computes frequency bar chart payload for categorical series.
    """
    clean_series = series.dropna().astype(str)
    if clean_series.empty:
        return None

    counts = clean_series.value_counts()
    total = len(clean_series)
    
    top_counts = counts.head(top_n)
    other_count = counts.iloc[top_n:].sum() if len(counts) > top_n else 0

    categories = []
    for cat_val, count in top_counts.items():
        categories.append({
            "category": str(cat_val),
            "count": int(count),
            "percentage": float((count / total) * 100.0)
        })

    if other_count > 0:
        categories.append({
            "category": "OTHER",
            "count": int(other_count),
            "percentage": float((other_count / total) * 100.0)
        })

    return {
        "chart_type": "bar_chart",
        "column": col_name,
        "total_categories": len(counts),
        "displayed_categories": len(categories),
        "categories": categories
    }


def build_scatter_plot_payload(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    max_pts: int = 2000
) -> Optional[Dict[str, Any]]:
    """
    Computes subsampled scatter plot payload for two numerical features.
    """
    sub_df = df[[col_x, col_y]].dropna()
    if sub_df.empty:
        return None

    vis_df = sample_for_visualization(sub_df, max_samples=max_pts)
    points = [{"x": float(row[col_x]), "y": float(row[col_y])} for _, row in vis_df.iterrows()]

    return {
        "chart_type": "scatter_plot",
        "feature_x": col_x,
        "feature_y": col_y,
        "point_count": len(points),
        "points": points
    }


def build_heatmap_payload(corr_matrix: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Converts correlation matrix into structured heatmap payload.
    """
    if corr_matrix.empty:
        return None

    labels = corr_matrix.columns.tolist()
    matrix_values = []
    for row_name in labels:
        row_vals = [float(corr_matrix.loc[row_name, col_name]) for col_name in labels]
        matrix_values.append(row_vals)

    return {
        "chart_type": "correlation_heatmap",
        "labels": labels,
        "matrix": matrix_values
    }


def generate_all_visualizations(
    df: pd.DataFrame,
    corr_matrix: Optional[pd.DataFrame] = None,
    config: Optional[EDAConfig] = None
) -> Dict[str, Any]:
    """
    Generates pre-binned visual chart payloads for all relevant features in the dataset.
    Uses isolated visual subsampling copy (N <= 5000).
    """
    cfg = config or EDAConfig()
    vis_df = sample_for_visualization(df, max_samples=cfg.max_visualization_samples, seed=cfg.random_seed)

    num_cols = [c for c in vis_df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(vis_df[c])]
    cat_cols = vis_df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    histograms = []
    boxplots = []
    for num_col in num_cols:
        h_payload = build_histogram_payload(vis_df[num_col], num_col)
        if h_payload:
            histograms.append(h_payload)
            
        b_payload = build_boxplot_payload(vis_df[num_col], num_col)
        if b_payload:
            boxplots.append(b_payload)

    bar_charts = []
    for cat_col in cat_cols:
        bar_payload = build_bar_chart_payload(vis_df[cat_col], cat_col)
        if bar_payload:
            bar_charts.append(bar_payload)

    scatter_plots = []
    if len(num_cols) >= 2:
        for i in range(min(3, len(num_cols))):
            for j in range(i + 1, min(4, len(num_cols))):
                s_payload = build_scatter_plot_payload(vis_df, num_cols[i], num_cols[j])
                if s_payload:
                    scatter_plots.append(s_payload)

    heatmap = build_heatmap_payload(corr_matrix) if corr_matrix is not None else None

    return {
        "histograms": histograms,
        "boxplots": boxplots,
        "bar_charts": bar_charts,
        "scatter_plots": scatter_plots,
        "correlation_heatmap": heatmap
    }
