from typing import Dict, Any, List
import pandas as pd
import numpy as np
from pydantic import BaseModel

class CoMissingnessPair(BaseModel):
    col1: str
    col2: str
    co_missing_count: int
    jaccard_similarity: float

class MissingnessAnalysisResult(BaseModel):
    total_cells: int
    missing_cells: int
    missingness_rate: float
    column_missingness: Dict[str, float]
    row_missingness_histogram: Dict[str, int]
    co_missingness_pairs: List[CoMissingnessPair]

def analyze_missingness(df: pd.DataFrame) -> MissingnessAnalysisResult:
    """Analyzes cell-level missingness, row missingness distributions, and pairwise co-missingness associations."""
    n_rows = len(df)
    n_cols = len(df.columns)
    total_cells = n_rows * n_cols
    missing_cells = int(df.isna().sum().sum())
    missing_rate = round(missing_cells / total_cells, 4) if total_cells > 0 else 0.0

    col_missing: Dict[str, float] = {}
    for col in df.columns:
        col_missing[col] = round(float(df[col].isna().sum() / n_rows), 4) if n_rows > 0 else 0.0

    # Row-level missingness count distribution
    row_nulls = df.isna().sum(axis=1)
    row_hist = row_nulls.value_counts().to_dict()
    row_hist_clean = {f"missing_{k}_cols": int(v) for k, v in sorted(row_hist.items())}

    # Co-missingness Jaccard similarity across columns with missing values
    cols_with_missing = [c for c, rate in col_missing.items() if rate > 0]
    co_pairs: List[CoMissingnessPair] = []

    for i in range(len(cols_with_missing)):
        for j in range(i + 1, len(cols_with_missing)):
            c1, c2 = cols_with_missing[i], cols_with_missing[j]
            m1 = df[c1].isna()
            m2 = df[c2].isna()
            
            intersection = int((m1 & m2).sum())
            union = int((m1 | m2).sum())
            
            if union > 0 and intersection > 0:
                jaccard = round(intersection / union, 4)
                if jaccard >= 0.2:  # Report pairs with significant co-missingness
                    co_pairs.append(CoMissingnessPair(
                        col1=c1,
                        col2=c2,
                        co_missing_count=intersection,
                        jaccard_similarity=jaccard
                    ))

    return MissingnessAnalysisResult(
        total_cells=total_cells,
        missing_cells=missing_cells,
        missingness_rate=missing_rate,
        column_missingness=col_missing,
        row_missingness_histogram=row_hist_clean,
        co_missingness_pairs=co_pairs
    )


def analyze_missingness_info(df: pd.DataFrame) -> Dict[str, Any]:
    """Dict wrapper returning missingness analysis with overall_missing_pct and column_missingness list."""
    res = analyze_missingness(df)
    col_missing_list = []
    for col, rate in res.column_missingness.items():
        col_missing_list.append({
            "column": col,
            "missing_pct": round(rate * 100.0, 2),
            "missing_count": int(df[col].isna().sum())
        })

    return {
        "overall_missing_pct": round(res.missingness_rate * 100.0, 2),
        "total_cells": res.total_cells,
        "missing_cells": res.missing_cells,
        "column_missingness": col_missing_list,
        "row_missingness_histogram": res.row_missingness_histogram,
        "co_missingness_pairs": [p.model_dump() for p in res.co_missingness_pairs],
        "details": res.model_dump()
    }

