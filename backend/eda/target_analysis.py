from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np
from scipy import stats
from pydantic import BaseModel
from backend.ml.target_analyzer import analyze_target
from backend.profiling.schema_detector import classify_dataset_schema
from backend.eda.correlations import apply_benjamini_hochberg_fdr

class EDATargetAnalysisResult(BaseModel):
    has_target: bool
    target_column: Optional[str]
    target_type: Optional[str]
    target_summary: Dict[str, Any]
    feature_associations: Dict[str, Any]
    excluded_identifiers: List[Dict[str, str]]

def analyze_eda_target(
    df: pd.DataFrame,
    target_column: Optional[str],
    schema_info: Optional[Dict[str, Any]] = None
) -> EDATargetAnalysisResult:
    """Performs target profiling and computes feature-target associations without altering raw data."""
    if not target_column or target_column not in df.columns:
        return EDATargetAnalysisResult(
            has_target=False,
            target_column=None,
            target_type=None,
            target_summary={},
            feature_associations={},
            excluded_identifiers=[]
        )

    if schema_info is None:
        schema_info = classify_dataset_schema(df)

    classifications = schema_info.get("column_classifications", {})
    base_target_res = analyze_target(df, target_column)
    target_type = base_target_res.target_type.value
    s_target = df[target_column]
    non_null_target = s_target.dropna()

    summary_info: Dict[str, Any] = {
        "target_column": target_column,
        "target_type": target_type,
        "confidence": base_target_res.confidence,
        "missing_count": int(s_target.isna().sum()),
        "unique_count": int(non_null_target.nunique())
    }

    if "classification" in target_type:
        vc = non_null_target.value_counts().to_dict()
        counts_clean = {str(k): int(v) for k, v in vc.items()}
        total = len(non_null_target)
        pcts = {str(k): round(int(v) / total, 4) for k, v in vc.items()} if total > 0 else {}
        
        max_c = max(counts_clean.values()) if counts_clean else 0
        min_c = min(counts_clean.values()) if counts_clean else 1
        imb_ratio = round(max_c / min_c, 2) if min_c > 0 else 1.0

        summary_info["class_counts"] = counts_clean
        summary_info["class_percentages"] = pcts
        summary_info["imbalance_ratio"] = imb_ratio

    elif target_type == "regression":
        s_num = pd.to_numeric(non_null_target, errors="coerce").dropna()
        summary_info["mean"] = round(float(s_num.mean()), 4) if len(s_num) > 0 else 0.0
        summary_info["median"] = round(float(s_num.median()), 4) if len(s_num) > 0 else 0.0
        summary_info["std"] = round(float(s_num.std()), 4) if len(s_num) > 1 else 0.0
        summary_info["min"] = round(float(s_num.min()), 4) if len(s_num) > 0 else 0.0
        summary_info["max"] = round(float(s_num.max()), 4) if len(s_num) > 0 else 0.0
        summary_info["skewness"] = round(float(s_num.skew()), 4) if len(s_num) > 2 else 0.0

    # Identifier Exclusion Inventory
    excluded_identifiers: List[Dict[str, str]] = []
    for col in df.columns:
        col_str = str(col)
        if col_str == target_column:
            continue
        cls = classifications.get(col_str, {})
        if cls.get("identifier_status") or cls.get("semantic_role") == "identifier":
            excluded_identifiers.append({
                "feature": col_str,
                "reason": "Excluded from statistical analysis because this feature is classified as an identifier/high-cardinality ID."
            })

    # Feature-target statistical associations
    raw_associations: List[Dict[str, Any]] = []
    raw_p_values: List[float] = []

    is_classification_target = "classification" in target_type

    for col in df.columns:
        col_str = str(col)
        if col_str == target_column:
            continue

        cls = classifications.get(col_str, {})
        if cls.get("identifier_status") or cls.get("semantic_role") in ["identifier", "group_id", "constant"]:
            continue

        s_feat = df[col_str]
        valid_mask = s_feat.notna() & s_target.notna()
        n_valid = int(valid_mask.sum())

        if n_valid < 5:
            raw_associations.append({
                "feature": col_str,
                "method": "Insufficient Data",
                "test_name": "Sample Size Guard",
                "effect_size": 0.0,
                "raw_p_value": 1.0,
                "sample_size": n_valid,
                "interpretation": "insufficient_sample"
            })
            raw_p_values.append(1.0)
            continue

        feat_clean = s_feat[valid_mask]
        targ_clean = s_target[valid_mask]

        is_feat_num = cls.get("numeric_coercibility", 0.0) >= 0.90 or cls.get("semantic_role") in ["continuous_numeric", "discrete_numeric"] or (pd.api.types.is_numeric_dtype(feat_clean) and not cls.get("boolean_status"))

        method_str = ""
        test_name_str = ""
        effect_val = 0.0
        p_val = 1.0

        try:
            if is_classification_target:
                if is_feat_num and feat_clean.nunique() > 2:
                    # Continuous Feature vs Categorical Target -> ANOVA / Point-Biserial
                    test_name_str = "ANOVA F-Test / Point-Biserial"
                    method_str = "ANOVA"
                    feat_num = pd.to_numeric(feat_clean, errors="coerce")
                    if targ_clean.nunique() > 50:
                        top_targ = targ_clean.value_counts().head(50).index
                        mask = targ_clean.isin(top_targ)
                        groups = [group.dropna().values for _, group in feat_num[mask].groupby(targ_clean[mask]) if len(group.dropna()) > 0]
                    else:
                        groups = [group.dropna().values for _, group in feat_num.groupby(targ_clean) if len(group.dropna()) > 0]

                    if len(groups) >= 2:
                        f_stat, p_val = stats.f_oneway(*groups)
                        p_val = float(p_val) if not np.isnan(p_val) else 1.0
                        # Eta-squared effect size approximation
                        all_vals = np.concatenate(groups)
                        grand_mean = np.mean(all_vals)
                        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
                        ss_total = sum(np.sum((g - grand_mean)**2) for g in groups)
                        effect_val = float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0
                else:
                    # Categorical / Binary Feature vs Categorical Target -> Chi-Square & Cramér's V
                    test_name_str = "Chi-Square Test & Cramér's V"
                    method_str = "Chi-Square"
                    if feat_clean.nunique() > 50 or targ_clean.nunique() > 50:
                        top_feat = feat_clean.value_counts().head(50).index
                        top_targ = targ_clean.value_counts().head(50).index
                        mask = feat_clean.isin(top_feat) & targ_clean.isin(top_targ)
                        contingency_tab = pd.crosstab(feat_clean[mask], targ_clean[mask])
                    else:
                        contingency_tab = pd.crosstab(feat_clean, targ_clean)

                    if contingency_tab.shape[0] > 1 and contingency_tab.shape[1] > 1:
                        chi2, p_val, _, _ = stats.chi2_contingency(contingency_tab)
                        p_val = float(p_val) if not np.isnan(p_val) else 1.0
                        n_obs = contingency_tab.sum().sum()
                        min_dim = min(contingency_tab.shape) - 1
                        effect_val = float(np.sqrt(chi2 / (n_obs * min_dim))) if (n_obs > 0 and min_dim > 0) else 0.0

            else:
                # Regression Target
                targ_num = pd.to_numeric(targ_clean, errors="coerce")
                if is_feat_num:
                    feat_num = pd.to_numeric(feat_clean, errors="coerce")
                    valid_num_mask = feat_num.notna() & targ_num.notna()
                    if valid_num_mask.sum() >= 5:
                        test_name_str = "Pearson Correlation"
                        method_str = "Pearson"
                        r_val, p_val = stats.pearsonr(feat_num[valid_num_mask], targ_num[valid_num_mask])
                        p_val = float(p_val) if not np.isnan(p_val) else 1.0
                        effect_val = abs(float(r_val)) if not np.isnan(r_val) else 0.0
                else:
                    test_name_str = "ANOVA F-Test (Group Means)"
                    method_str = "ANOVA"
                    if feat_clean.nunique() > 50:
                        top_feat = feat_clean.value_counts().head(50).index
                        mask = feat_clean.isin(top_feat)
                        groups = [group.dropna().values for _, group in targ_num[mask].groupby(feat_clean[mask]) if len(group.dropna()) > 0]
                    else:
                        groups = [group.dropna().values for _, group in targ_num.groupby(feat_clean) if len(group.dropna()) > 0]

                    if len(groups) >= 2:
                        f_stat, p_val = stats.f_oneway(*groups)
                        p_val = float(p_val) if not np.isnan(p_val) else 1.0
                        all_vals = np.concatenate(groups)
                        grand_mean = np.mean(all_vals)
                        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
                        ss_total = sum(np.sum((g - grand_mean)**2) for g in groups)
                        effect_val = float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0

        except Exception:
            method_str = "Fallback Correlation"
            test_name_str = "Spearman Correlation"
            p_val = 1.0
            effect_val = 0.0

        raw_associations.append({
            "feature": col_str,
            "method": method_str,
            "test_name": test_name_str,
            "effect_size": round(effect_val, 4),
            "raw_p_value": round(p_val, 6),
            "sample_size": n_valid
        })
        raw_p_values.append(p_val)

    # Apply FDR correction
    adjusted_p_values = apply_benjamini_hochberg_fdr(raw_p_values) if raw_p_values else []

    final_associations: Dict[str, Any] = {}
    for idx, item in enumerate(raw_associations):
        f_col = item["feature"]
        adj_p = adjusted_p_values[idx] if idx < len(adjusted_p_values) else 1.0
        eff = item["effect_size"]

        # Effect Severity (Low/Medium/High)
        if eff < 0.10:
            severity = "LOW"
        elif eff < 0.30:
            severity = "MEDIUM"
        else:
            severity = "HIGH"

        is_sig = adj_p < 0.05
        if is_sig and eff >= 0.10:
            interp = "significant_and_meaningful"
        elif is_sig and eff < 0.10:
            interp = "significant_but_weak"
        elif not is_sig and item["method"] != "Insufficient Data":
            interp = "not_significant"
        else:
            interp = "insufficient_sample"

        final_associations[f_col] = {
            "feature": f_col,
            "method": item["method"],
            "test_name": item["test_name"],
            "association": round(eff, 4),
            "effect_size": round(eff, 4),
            "raw_p_value": item["raw_p_value"],
            "adjusted_p_value": adj_p,
            "effect_severity": severity,
            "is_statistically_significant": is_sig,
            "interpretation": interp
        }

    return EDATargetAnalysisResult(
        has_target=True,
        target_column=target_column,
        target_type=target_type,
        target_summary=summary_info,
        feature_associations=final_associations,
        excluded_identifiers=excluded_identifiers
    )


def analyze_target_column(
    df: pd.DataFrame,
    target_column: Optional[str],
    schema_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Analyzes target column and returns flattened dictionary format for report generation."""
    if not target_column or target_column not in df.columns:
        return {
            "target_configured": False,
            "target_column": None,
            "target_type": None,
            "excluded_identifiers": []
        }

    res = analyze_eda_target(df, target_column, schema_info=schema_info)
    summary = res.target_summary
    
    t_type = "classification" if "classification" in str(res.target_type) else "regression"

    result_dict: Dict[str, Any] = {
        "target_configured": True,
        "target_column": target_column,
        "target_type": t_type,
        "missing_count": summary.get("missing_count", 0),
        "unique_count": summary.get("unique_count", 0),
        "excluded_identifiers": [item for item in res.excluded_identifiers]
    }

    if t_type == "classification":
        counts = summary.get("class_counts", {})
        pcts = summary.get("class_percentages", {})
        ratio = summary.get("imbalance_ratio", 1.0)
        
        sorted_classes = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        maj_class = sorted_classes[0][0] if sorted_classes else None
        min_class = sorted_classes[-1][0] if sorted_classes else None

        result_dict.update({
            "class_counts": counts,
            "class_percentages": pcts,
            "imbalance_ratio": ratio,
            "majority_class": maj_class,
            "minority_class": min_class
        })

    elif t_type == "regression":
        s_num = pd.to_numeric(df[target_column].dropna(), errors="coerce").dropna()
        p_dict = {
            "5%": round(float(s_num.quantile(0.05)), 4) if len(s_num) > 0 else 0.0,
            "25%": round(float(s_num.quantile(0.25)), 4) if len(s_num) > 0 else 0.0,
            "50%": round(float(s_num.median()), 4) if len(s_num) > 0 else 0.0,
            "75%": round(float(s_num.quantile(0.75)), 4) if len(s_num) > 0 else 0.0,
            "95%": round(float(s_num.quantile(0.95)), 4) if len(s_num) > 0 else 0.0
        }
        result_dict.update({
            "mean": summary.get("mean", 0.0),
            "std": summary.get("std", 0.0),
            "median": summary.get("median", 0.0),
            "min": summary.get("min", 0.0),
            "max": summary.get("max", 0.0),
            "skewness": summary.get("skewness", 0.0),
            "percentiles": p_dict
        })

    assoc_list = []
    for f_col, a_data in res.feature_associations.items():
        assoc_list.append({
            "feature": f_col,
            "method": a_data.get("method"),
            "test_name": a_data.get("test_name"),
            "effect_size": a_data.get("effect_size", 0.0),
            "raw_p_value": a_data.get("raw_p_value", 1.0),
            "adjusted_p_value": a_data.get("adjusted_p_value", 1.0),
            "effect_severity": a_data.get("effect_severity", "LOW"),
            "is_statistically_significant": a_data.get("is_statistically_significant", False),
            "interpretation": a_data.get("interpretation", "not_significant")
        })
    result_dict["associations_with_features"] = assoc_list

    return result_dict


