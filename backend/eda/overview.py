from typing import Dict, Any, Optional
import pandas as pd
from pydantic import BaseModel

class DatasetOverviewResult(BaseModel):
    row_count: int
    column_count: int
    memory_footprint_bytes: int
    duplicate_rows_count: int
    missing_cells_count: int
    total_cells_count: int
    missing_cells_percentage: float
    dtypes_breakdown: Dict[str, int]
    column_summaries: Dict[str, Dict[str, Any]]

def compute_dataset_overview(
    df: pd.DataFrame,
    schema_info: Optional[Dict[str, Any]] = None
) -> DatasetOverviewResult:
    """Computes deterministic overview of dataset structure, dtypes, missingness, and column summaries."""
    row_count = len(df)
    col_count = len(df.columns)
    total_cells = row_count * col_count
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round(missing_cells / total_cells, 4) if total_cells > 0 else 0.0
    memory_bytes = int(df.memory_usage(deep=True).sum())
    dup_rows = int(df.duplicated().sum())

    dtypes_map: Dict[str, int] = {}
    col_summaries: Dict[str, Dict[str, Any]] = {}

    schema_cols_map = {}
    if schema_info and "columns" in schema_info:
        schema_cols_map = {c["column_name"]: c for c in schema_info["columns"]}

    for col in df.columns:
        s = df[col]
        dt_str = str(s.dtype)
        dtypes_map[dt_str] = dtypes_map.get(dt_str, 0) + 1
        
        non_null_s = s.dropna()
        n_unique = int(non_null_s.nunique()) if len(non_null_s) > 0 else 0
        uniq_ratio = round(n_unique / len(non_null_s), 4) if len(non_null_s) > 0 else 0.0
        n_missing = int(s.isna().sum())
        missing_rate = round(n_missing / row_count, 4) if row_count > 0 else 0.0

        sem_type = "unknown"
        if col in schema_cols_map:
            sem_type = schema_cols_map[col].get("primary_classification", "unknown")
        elif pd.api.types.is_numeric_dtype(s):
            sem_type = "numerical"
        elif isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s):
            sem_type = "categorical"
        elif pd.api.types.is_datetime64_any_dtype(s):
            sem_type = "datetime"
        elif pd.api.types.is_bool_dtype(s):
            sem_type = "boolean"

        col_summaries[col] = {
            "column_name": col,
            "dtype": dt_str,
            "semantic_type": sem_type,
            "total_count": row_count,
            "non_null_count": len(non_null_s),
            "missing_count": n_missing,
            "missing_percentage": missing_rate,
            "unique_count": n_unique,
            "unique_percentage": uniq_ratio
        }

    return DatasetOverviewResult(
        row_count=row_count,
        column_count=col_count,
        memory_footprint_bytes=memory_bytes,
        duplicate_rows_count=dup_rows,
        missing_cells_count=missing_cells,
        total_cells_count=total_cells,
        missing_cells_percentage=missing_pct,
        dtypes_breakdown=dtypes_map,
        column_summaries=col_summaries
    )


def analyze_dataset_overview(
    df: pd.DataFrame,
    dataset_id: str = "dataset_default",
    schema_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Dict wrapper for compute_dataset_overview."""
    res = compute_dataset_overview(df, schema_info=schema_info)
    d = res.model_dump()
    d["dataset_id"] = dataset_id
    return d

