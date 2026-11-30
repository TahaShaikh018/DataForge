from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats
from pydantic import BaseModel

class CorrelationPair(BaseModel):
    feature_1: str
    feature_2: str
    correlation: float
    method: str
    raw_p_value: float
    adjusted_p_value: float
    sample_size: int
    is_statistically_significant: bool

class CorrelationMatrixResult(BaseModel):
    method: str
    feature_names: List[str]
    matrix: List[List[float]]
    raw_p_value_matrix: List[List[float]]
    adjusted_p_value_matrix: List[List[float]]
    top_correlations: List[CorrelationPair]
    analysis_limited: bool
    limit_reason: Optional[str] = None

def apply_benjamini_hochberg_fdr(p_values: List[float]) -> List[float]:
    """Applies Benjamini-Hochberg False Discovery Rate (FDR) adjustment across p-values."""
    n = len(p_values)
    if n == 0:
        return []
    
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * n
    
    cum_min = 1.0
    for rank_idx in range(n - 1, -1, -1):
        orig_idx, p_val = indexed_p[rank_idx]
        rank = rank_idx + 1
        adj_p = min(1.0, (p_val * n) / rank)
        cum_min = min(cum_min, adj_p)
        adjusted[orig_idx] = round(cum_min, 6)

    return adjusted

from backend.profiling.schema_detector import classify_dataset_schema

from backend.quality.missing import normalize_missing_series

def compute_correlation_matrix(
    df: pd.DataFrame,
    method: str = "pearson",
    max_features: int = 50,
    fdr_correction: bool = True,
    significance_threshold: float = 0.05,
    min_correlation_threshold: float = 0.30,
    schema_info: Optional[Dict[str, Any]] = None
) -> CorrelationMatrixResult:
    """Computes Pearson/Spearman correlation matrices with Benjamini-Hochberg FDR p-value correction and scale-capping."""
    if schema_info is None:
        schema_info = classify_dataset_schema(df)
        
    classifications = schema_info.get("column_classifications", {})
    
    num_cols = []
    coerced_df = pd.DataFrame(index=df.index)
    
    for c in df.columns:
        c_str = str(c)
        cls = classifications.get(c_str, {})
        f_role = cls.get("feature_role", cls.get("primary_type"))
        
        # Exclude identifiers, group IDs, boolean, datetime, text, constant
        if f_role in ["identifier", "group_id", "boolean", "datetime", "text", "constant"]:
            continue
            
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if s.dropna().nunique() > 1:
                num_cols.append(c_str)
                coerced_df[c_str] = s.astype(float)
        else:
            # Check string numeric coercion after normalizing missing tokens
            s_norm = normalize_missing_series(s)
            s_num = pd.to_numeric(s_norm, errors="coerce")
            non_null_cnt = len(s_norm.dropna())
            if s_num.dropna().nunique() > 1 and non_null_cnt > 0 and (s_num.notna().sum() / non_null_cnt) >= 0.90:
                num_cols.append(c_str)
                coerced_df[c_str] = s_num.astype(float)

    analysis_limited = False
    limit_reason = None

    if len(num_cols) > max_features:
        analysis_limited = True
        limit_reason = f"Numerical column count ({len(num_cols)}) exceeded max correlation limit ({max_features}). Analyzed top {max_features} highest variance columns."
        # Rank by variance and take top max_features
        variances = {c: float(coerced_df[c].var()) for c in num_cols}
        num_cols = sorted(num_cols, key=lambda c: variances[c], reverse=True)[:max_features]

    n_feats = len(num_cols)
    if n_feats == 0:
        return CorrelationMatrixResult(
            method=method,
            feature_names=[],
            matrix=[],
            raw_p_value_matrix=[],
            adjusted_p_value_matrix=[],
            top_correlations=[],
            analysis_limited=analysis_limited,
            limit_reason=limit_reason or "No numerical columns found for correlation matrix."
        )
    elif n_feats == 1:
        return CorrelationMatrixResult(
            method=method,
            feature_names=num_cols,
            matrix=[[1.0]],
            raw_p_value_matrix=[[0.0]],
            adjusted_p_value_matrix=[[0.0]],
            top_correlations=[],
            analysis_limited=analysis_limited,
            limit_reason=limit_reason or "Single numerical column analyzed (no pairwise correlations possible)."
        )

    matrix = np.eye(n_feats)
    raw_p_matrix = np.zeros((n_feats, n_feats))
    
    pairs_data: List[Dict[str, Any]] = []
    raw_p_flat: List[float] = []

    for i in range(n_feats):
        for j in range(i + 1, n_feats):
            c1, c2 = num_cols[i], num_cols[j]
            s1 = coerced_df[c1]
            s2 = coerced_df[c2]
            valid_mask = s1.notna() & s2.notna()
            n_valid = int(valid_mask.sum())

            if n_valid >= 5 and s1[valid_mask].std() > 0 and s2[valid_mask].std() > 0:
                if method == "spearman":
                    r_val, p_val = stats.spearmanr(s1[valid_mask], s2[valid_mask])
                else:
                    r_val, p_val = stats.pearsonr(s1[valid_mask], s2[valid_mask])

                r_clean = float(r_val) if not np.isnan(r_val) else 0.0
                p_clean = float(p_val) if not np.isnan(p_val) else 1.0
            else:
                r_clean = 0.0
                p_clean = 1.0
                n_valid = 0

            matrix[i, j] = matrix[j, i] = round(r_clean, 4)
            raw_p_matrix[i, j] = raw_p_matrix[j, i] = round(p_clean, 6)

            pairs_data.append({
                "i": i,
                "j": j,
                "feature_1": c1,
                "feature_2": c2,
                "correlation": round(r_clean, 4),
                "raw_p_value": round(p_clean, 6),
                "sample_size": n_valid
            })
            raw_p_flat.append(p_clean)

    # Apply FDR correction across all upper-triangle correlation p-values
    if fdr_correction and raw_p_flat:
        adj_p_flat = apply_benjamini_hochberg_fdr(raw_p_flat)
    else:
        adj_p_flat = raw_p_flat

    adj_p_matrix = np.zeros((n_feats, n_feats))
    top_pairs: List[CorrelationPair] = []

    for idx, p_item in enumerate(pairs_data):
        i, j = p_item["i"], p_item["j"]
        adj_p = adj_p_flat[idx]
        adj_p_matrix[i, j] = adj_p_matrix[j, i] = adj_p

        is_sig = adj_p < significance_threshold and abs(p_item["correlation"]) >= min_correlation_threshold
        pair_obj = CorrelationPair(
            feature_1=p_item["feature_1"],
            feature_2=p_item["feature_2"],
            correlation=p_item["correlation"],
            method=method,
            raw_p_value=p_item["raw_p_value"],
            adjusted_p_value=adj_p,
            sample_size=p_item["sample_size"],
            is_statistically_significant=is_sig
        )
        if abs(p_item["correlation"]) >= min_correlation_threshold:
            top_pairs.append(pair_obj)

    # Sort top correlations by absolute strength
    top_pairs = sorted(top_pairs, key=lambda x: abs(x.correlation), reverse=True)[:50]

    return CorrelationMatrixResult(
        method=method,
        feature_names=num_cols,
        matrix=matrix.tolist(),
        raw_p_value_matrix=raw_p_matrix.tolist(),
        adjusted_p_value_matrix=adj_p_matrix.tolist(),
        top_correlations=top_pairs,
        analysis_limited=analysis_limited,
        limit_reason=limit_reason
    )


def compute_correlations(
    df: pd.DataFrame,
    config: Optional[Any] = None,
    schema_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Computes Pearson & Spearman correlation matrices with FDR p-value correction."""
    min_thresh = 0.30
    if isinstance(config, dict) and "correlation_threshold" in config:
        min_thresh = float(config["correlation_threshold"])
    elif hasattr(config, "correlation_threshold"):
        min_thresh = float(config.correlation_threshold)

    pearson_res = compute_correlation_matrix(df, method="pearson", min_correlation_threshold=min_thresh, schema_info=schema_info)
    spearman_res = compute_correlation_matrix(df, method="spearman", min_correlation_threshold=min_thresh, schema_info=schema_info)

    strong_list = []
    seen_pairs = set()
    for pair in spearman_res.top_correlations:
        p_tuple = tuple(sorted([pair.feature_1, pair.feature_2]))
        if pair.feature_1 != pair.feature_2 and p_tuple not in seen_pairs and abs(pair.correlation) >= min_thresh:
            seen_pairs.add(p_tuple)
            strong_list.append(pair.model_dump())

    # Build matrix dict maps for heatmap rendering
    pearson_map = {}
    if pearson_res.feature_names and pearson_res.matrix and len(pearson_res.matrix) == len(pearson_res.feature_names):
        for i, f1 in enumerate(pearson_res.feature_names):
            pearson_map[f1] = {}
            for j, f2 in enumerate(pearson_res.feature_names):
                pearson_map[f1][f2] = pearson_res.matrix[i][j]

    spearman_map = {}
    if spearman_res.feature_names and spearman_res.matrix and len(spearman_res.matrix) == len(spearman_res.feature_names):
        for i, f1 in enumerate(spearman_res.feature_names):
            spearman_map[f1] = {}
            for j, f2 in enumerate(spearman_res.feature_names):
                spearman_map[f1][f2] = spearman_res.matrix[i][j]

    return {
        "correlation_matrices": {
            "pearson": pearson_map,
            "spearman": spearman_map
        },
        "strong_correlations": strong_list,
        "correlation_threshold_used": min_thresh,
        "analysis_limited": spearman_res.analysis_limited,
        "limit_reason": spearman_res.limit_reason
    }


def analyze_correlations(
    df: pd.DataFrame,
    min_correlation_threshold: float = 0.85,
    schema_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Backwards-compatible wrapper alias for compute_correlations."""
    cfg = {"correlation_threshold": min_correlation_threshold}
    return compute_correlations(df, config=cfg, schema_info=schema_info)



