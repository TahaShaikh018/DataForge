from typing import Dict, Any, List, Optional
import pandas as pd
from pydantic import BaseModel

class CasingInconsistency(BaseModel):
    normalized_value: str
    original_variants: Dict[str, int]  # "Male": 40, "male": 10
    total_impacted_rows: int

class CategoricalColumnAnalysis(BaseModel):
    column_name: str
    total_count: int
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int
    cardinality_ratio: float
    frequency_table: Dict[str, int]
    frequency_percentages: Dict[str, float]
    top_categories: List[Dict[str, Any]]
    rare_categories: List[Dict[str, Any]]
    inconsistencies: List[CasingInconsistency]

def analyze_categorical_columns(
    df: pd.DataFrame,
    max_categories_reported: int = 50
) -> Dict[str, CategoricalColumnAnalysis]:
    """Computes frequency distributions, rare categories, and casing/whitespace representation inconsistencies."""
    results: Dict[str, CategoricalColumnAnalysis] = {}

    for col in df.columns:
        s = df[col]
        is_cat = isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.StringDtype) or pd.api.types.is_bool_dtype(s)
        if not is_cat:
            continue

        non_null_s = s.dropna().astype(str)
        n_total = len(df)
        n_non_null = len(non_null_s)
        n_missing = n_total - n_non_null
        missing_rate = round(n_missing / n_total, 4) if n_total > 0 else 0.0

        if n_non_null == 0:
            continue

        vc = non_null_s.value_counts()
        n_unique = len(vc)
        cardinality_ratio = round(n_unique / n_non_null, 4) if n_non_null > 0 else 0.0

        freq_table = {str(k): int(v) for k, v in vc.head(max_categories_reported).items()}
        freq_pcts = {str(k): round(int(v) / n_non_null, 4) for k, v in vc.head(max_categories_reported).items()}

        top_cats = [{"category": str(k), "count": int(v), "percentage": round(int(v)/n_non_null, 4)} for k, v in vc.head(10).items()]
        rare_cats = [{"category": str(k), "count": int(v), "percentage": round(int(v)/n_non_null, 4)} for k, v in vc.tail(10).items() if int(v)/n_non_null < 0.01]

        # Casing & Whitespace Inconsistency Detection
        norm_map: Dict[str, Dict[str, int]] = {}
        for val, count in vc.items():
            norm_val = val.strip().lower()
            if norm_val not in norm_map:
                norm_map[norm_val] = {}
            norm_map[norm_val][val] = int(count)

        inconsistency_list: List[CasingInconsistency] = []
        for norm_val, variants in norm_map.items():
            if len(variants) > 1:
                total_impacted = sum(variants.values())
                inconsistency_list.append(CasingInconsistency(
                    normalized_value=norm_val,
                    original_variants=variants,
                    total_impacted_rows=total_impacted
                ))

        results[col] = CategoricalColumnAnalysis(
            column_name=col,
            total_count=n_total,
            non_null_count=n_non_null,
            missing_count=n_missing,
            missing_percentage=missing_rate,
            unique_count=n_unique,
            cardinality_ratio=cardinality_ratio,
            frequency_table=freq_table,
            frequency_percentages=freq_pcts,
            top_categories=top_cats,
            rare_categories=rare_cats,
            inconsistencies=inconsistency_list
        )

    return results


def compute_categorical_summary(series: pd.Series) -> Dict[str, Any]:
    """Computes categorical summary dict for a single pandas Series."""
    df_temp = pd.DataFrame({series.name or "col": series})
    res_dict = analyze_categorical_columns(df_temp)
    if not res_dict:
        s_clean = series.dropna().astype(str)
        vc = s_clean.value_counts()
        return {
            "column": series.name or "col",
            "distinct_count": int(s_clean.nunique()),
            "missing_count": int(series.isna().sum()),
            "casing_inconsistencies": [],
            "mode": str(vc.index[0]) if not vc.empty else None,
            "cardinality_category": "LOW_CARDINALITY"
        }
    
    cat_res = list(res_dict.values())[0]
    
    casing_issues = [list(inc.original_variants.keys()) for inc in cat_res.inconsistencies]
    card_cat = "HIGH_CARDINALITY" if cat_res.unique_count > 50 else "LOW_CARDINALITY"
    vc = series.dropna().astype(str).value_counts()
    
    return {
        "column": series.name or "col",
        "distinct_count": cat_res.unique_count,
        "missing_count": cat_res.missing_count,
        "casing_inconsistencies": casing_issues,
        "mode": str(vc.index[0]) if not vc.empty else None,
        "cardinality_category": card_cat,
        "details": cat_res.model_dump()
    }


def compute_all_categorical_summaries(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Computes summaries for all categorical/object columns in DataFrame."""
    summaries = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.StringDtype) or pd.api.types.is_bool_dtype(s):
            summaries.append(compute_categorical_summary(s))
    return summaries

