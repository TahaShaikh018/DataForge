import math
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from scipy import stats
from backend.eda.config import EDAConfig
from backend.eda.statistics import calculate_fdr_p_values, determine_effect_severity, run_chi_square, run_two_sample_test

def analyze_num_vs_cat_relationship(
    series_num: pd.Series,
    series_cat: pd.Series,
    num_col: str,
    cat_col: str
) -> Optional[Dict[str, Any]]:
    """
    Analyzes relationship between a numerical column and a categorical column.
    Uses t-test/Mann-Whitney for 2 groups, One-Way ANOVA / Kruskal-Wallis for >2 groups.
    Calculates Eta-squared for ANOVA effect size.
    """
    df = pd.DataFrame({'num': series_num, 'cat': series_cat}).dropna()
    if len(df) < 5:
        return None

    groups = [group['num'].values for _, group in df.groupby('cat') if len(group) >= 2]
    num_groups = len(groups)
    
    if num_groups < 2:
        return None

    total_n = len(df)
    
    if num_groups == 2:
        # Use two-sample test engine
        s1 = pd.Series(groups[0])
        s2 = pd.Series(groups[1])
        res = run_two_sample_test(s1, s2)
        if res is None:
            return None
        return {
            "feature_1": num_col,
            "feature_2": cat_col,
            "relationship_type": "numerical_vs_categorical",
            "test_used": res["test_used"],
            "statistic": res["statistic"],
            "p_value": res["p_value"],
            "effect_size_metric": "cohen_d",
            "effect_size": res["cohen_d"],
            "effect_severity": res["effect_severity"],
            "num_groups": 2,
            "sample_size": total_n
        }

    # > 2 groups: One-Way ANOVA or Kruskal-Wallis
    # Check if groups are approx normal or sample is large enough
    try:
        f_stat, p_val = stats.f_oneway(*groups)
        if np.isnan(f_stat) or np.isnan(p_val):
            return None

        # Calculate Eta-Squared: SS_between / SS_total
        grand_mean = df['num'].mean()
        ss_total = np.sum((df['num'] - grand_mean) ** 2)
        
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0
        eta_squared = max(0.0, min(1.0, eta_squared))

        severity = determine_effect_severity(eta_squared, metric_type="eta_squared")

        return {
            "feature_1": num_col,
            "feature_2": cat_col,
            "relationship_type": "numerical_vs_categorical",
            "test_used": "one_way_anova",
            "statistic": float(f_stat),
            "p_value": float(p_val),
            "effect_size_metric": "eta_squared",
            "effect_size": float(eta_squared),
            "effect_severity": severity,
            "num_groups": num_groups,
            "sample_size": total_n
        }
    except Exception:
        return None


def analyze_cat_vs_cat_relationship(
    series_cat1: pd.Series,
    series_cat2: pd.Series,
    col1: str,
    col2: str
) -> Optional[Dict[str, Any]]:
    """
    Analyzes relationship between two categorical columns using Chi-Square test of independence.
    """
    res = run_chi_square(series_cat1, series_cat2)
    if res is None:
        return None

    return {
        "feature_1": col1,
        "feature_2": col2,
        "relationship_type": "categorical_vs_categorical",
        "test_used": res["test_used"],
        "statistic": res["statistic"],
        "p_value": res["p_value"],
        "effect_size_metric": "cramer_v",
        "effect_size": res["cramer_v"],
        "effect_severity": res["effect_severity"],
        "degrees_of_freedom": res["degrees_of_freedom"],
        "sample_size": res["sample_size"]
    }


def analyze_cross_feature_relationships(
    df: pd.DataFrame,
    config: Optional[EDAConfig] = None
) -> Dict[str, Any]:
    """
    Computes relationships across numerical-categorical and categorical-categorical features.
    Applies FDR correction to p-values across tests.
    """
    cfg = config or EDAConfig()
    
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not pd.api.types.is_bool_dtype(df[c])]
    cat_cols = [c for c in df.select_dtypes(include=['object', 'category', 'string']).columns if df[c].nunique() <= 50]

    relationships: List[Dict[str, Any]] = []

    # Limit maximum pairs tested if dataset is very high-dimensional
    max_pairs = 100

    # 1. Num vs Cat
    num_cat_pairs = 0
    for num_col in num_cols:
        for cat_col in cat_cols:
            if num_cat_pairs >= max_pairs:
                break
            rel = analyze_num_vs_cat_relationship(df[num_col], df[cat_col], num_col, cat_col)
            if rel:
                relationships.append(rel)
                num_cat_pairs += 1

    # 2. Cat vs Cat
    cat_cat_pairs = 0
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            if cat_cat_pairs >= max_pairs:
                break
            col1, col2 = cat_cols[i], cat_cols[j]
            rel = analyze_cat_vs_cat_relationship(df[col1], df[col2], col1, col2)
            if rel:
                relationships.append(rel)
                cat_cat_pairs += 1

    # Apply Benjamini-Hochberg FDR p-value correction across all relationship tests
    if relationships:
        raw_p_vals = [r["p_value"] for r in relationships]
        adj_p_vals = calculate_fdr_p_values(raw_p_vals)
        for r, adj_p in zip(relationships, adj_p_vals):
            r["adjusted_p_value"] = adj_p
            r["is_statistically_significant"] = bool(adj_p < cfg.fdr_alpha)

    # Sort by effect size descending
    relationships.sort(key=lambda x: x.get("effect_size", 0.0), reverse=True)

    return {
        "num_relationships_analyzed": len(relationships),
        "relationships": relationships
    }
