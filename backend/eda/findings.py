import uuid
from typing import Dict, Any, List, Optional

def generate_eda_findings(
    overview: Dict[str, Any],
    target_analysis: Optional[Dict[str, Any]],
    distributions: List[Dict[str, Any]],
    numerical_stats: List[Dict[str, Any]],
    categorical_stats: List[Dict[str, Any]],
    missingness: Dict[str, Any],
    outliers: Dict[str, Any],
    correlations: Dict[str, Any],
    relationships: Dict[str, Any],
    dataset_version: str = "v1",
    analysis_id: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generates deterministic analytical findings with evidence validation, severity grading,
    and provenance tracking (analysis_id, dataset_version, rule_id).
    Strictly follows non-causality terminology ('associated with', 'correlated with').
    """
    findings: List[Dict[str, Any]] = []
    current_analysis_id = analysis_id or f"eda_{uuid.uuid4().hex[:12]}"

    # Helper to construct validated finding payload
    def add_finding(
        rule_id: str,
        title: str,
        description: str,
        severity: str,
        evidence: Dict[str, Any],
        recommendation: str
    ):
        findings.append({
            "finding_id": f"find_{uuid.uuid4().hex[:8]}",
            "analysis_id": current_analysis_id,
            "dataset_version": dataset_version,
            "rule_id": rule_id,
            "title": title,
            "description": description,
            "severity": severity.upper(),
            "evidence": evidence,
            "recommendation": recommendation
        })

    # 1. Check Overall Missingness Rule
    overall_missing_pct = missingness.get("overall_missing_pct", 0.0)
    if overall_missing_pct > 20.0:
        add_finding(
            rule_id="RULE_MISSINGNESS_HIGH",
            title="High Overall Missing Data Density",
            description=f"The dataset exhibits high overall missingness at {overall_missing_pct:.2f}%. High missingness may distort statistical estimations.",
            severity="HIGH" if overall_missing_pct > 40.0 else "MEDIUM",
            evidence={"overall_missing_pct": overall_missing_pct},
            recommendation="Consider imputation strategies or removing features with excessive missingness (>50%)."
        )

    # Check individual high-missingness columns
    for col_missing in missingness.get("column_missingness", []):
        if col_missing.get("missing_pct", 0.0) > 30.0:
            add_finding(
                rule_id="RULE_COLUMN_MISSINGNESS_SEVERE",
                title=f"Severe Missingness in Column '{col_missing['column']}'",
                description=f"Column '{col_missing['column']}' has {col_missing['missing_pct']:.2f}% missing values.",
                severity="HIGH",
                evidence={"column": col_missing['column'], "missing_pct": col_missing['missing_pct']},
                recommendation="Evaluate whether this feature can be safely imputed or should be excluded from downstream models."
            )

    # 2. Target Analysis Rule
    if target_analysis and target_analysis.get("target_configured"):
        t_type = target_analysis.get("target_type")
        t_col = target_analysis.get("target_column")
        if t_type == "classification":
            imb_ratio = target_analysis.get("imbalance_ratio", 1.0)
            if imb_ratio > 4.0:
                add_finding(
                    rule_id="RULE_TARGET_IMBALANCE",
                    title=f"Severe Class Imbalance in Target '{t_col}'",
                    description=f"Target column '{t_col}' displays severe class imbalance with a majority-to-minority ratio of {imb_ratio:.2f}:1.",
                    severity="HIGH",
                    evidence={"target_column": t_col, "imbalance_ratio": imb_ratio},
                    recommendation="Consider stratified sampling, SMOTE, or cost-sensitive evaluation metrics (F1-score, PR-AUC)."
                )
        elif t_type == "regression":
            skew = abs(target_analysis.get("skewness", 0.0))
            if skew > 2.0:
                add_finding(
                    rule_id="RULE_TARGET_SKEW",
                    title=f"High Skewness in Regression Target '{t_col}'",
                    description=f"Target column '{t_col}' is heavily skewed (skewness = {target_analysis.get('skewness'):.2f}).",
                    severity="MEDIUM",
                    evidence={"target_column": t_col, "skewness": target_analysis.get("skewness")},
                    recommendation="Apply log1p or Box-Cox transformation to normalize target distribution before linear modeling."
                )

    # 3. High Correlation / Multicollinearity Rule
    strong_corrs = correlations.get("strong_correlations", [])
    for corr in strong_corrs:
        r_val = corr.get("correlation", 0.0)
        col1 = corr.get("feature_1")
        col2 = corr.get("feature_2")
        if abs(r_val) >= 0.85:
            add_finding(
                rule_id="RULE_MULTICOLLINEARITY_HIGH",
                title=f"Strong Correlation Between '{col1}' and '{col2}'",
                description=f"Features '{col1}' and '{col2}' are strongly correlated (r = {r_val:.2f}, adjusted p = {corr.get('adjusted_p_value', 0.0):.4e}). Strong correlation indicates redundant feature information.",
                severity="HIGH",
                evidence={"feature_1": col1, "feature_2": col2, "correlation": r_val},
                recommendation="Remove one of the collinear features or perform PCA dimension reduction."
            )

    # 4. Significant Feature-Target Associations
    if target_analysis and "associations_with_features" in target_analysis:
        for assoc in target_analysis["associations_with_features"]:
            if assoc.get("is_statistically_significant") and assoc.get("effect_severity") in ["HIGH", "CRITICAL"]:
                feat = assoc.get("feature")
                sev = assoc.get("effect_severity")
                add_finding(
                    rule_id="RULE_FEATURE_TARGET_ASSOC",
                    title=f"Strong Association Between Feature '{feat}' and Target",
                    description=f"Feature '{feat}' is strongly associated with target '{target_analysis.get('target_column')}' (effect size = {assoc.get('effect_size'):.4f}, severity = {sev}).",
                    severity="HIGH" if sev == "CRITICAL" else "MEDIUM",
                    evidence=assoc,
                    recommendation="Retain this key feature for model predictive power."
                )

    # 5. Outlier Density Rule
    for out_summary in outliers.get("column_outlier_summaries", []):
        pct = out_summary.get("iqr_outlier_pct", 0.0)
        col = out_summary.get("column")
        if pct > 10.0:
            add_finding(
                rule_id="RULE_OUTLIERS_HIGH",
                title=f"High Outlier Density in Column '{col}'",
                description=f"Column '{col}' contains {pct:.2f}% numerical outliers detected by the IQR rule.",
                severity="MEDIUM",
                evidence={"column": col, "outlier_pct": pct, "count": out_summary.get("iqr_outlier_count")},
                recommendation="Inspect whether outliers represent valid extreme measurements or data entry errors."
            )

    # 6. Categorical Quality & Casing Inconsistencies
    for cat_s in categorical_stats:
        col = cat_s.get("column")
        casing_issues = cat_s.get("casing_inconsistencies", [])
        if casing_issues:
            add_finding(
                rule_id="RULE_CASING_INCONSISTENCY",
                title=f"Casing Inconsistency Detected in Categorical Column '{col}'",
                description=f"Column '{col}' contains values that differ only by text casing (e.g. {casing_issues[:2]}).",
                severity="LOW",
                evidence={"column": col, "inconsistencies": casing_issues},
                recommendation="Apply text standardization (lowercase/trimming) during text transformation."
            )
        if cat_s.get("cardinality_category") == "HIGH_CARDINALITY":
            add_finding(
                rule_id="RULE_CARDINALITY_HIGH",
                title=f"High Cardinality in Categorical Column '{col}'",
                description=f"Column '{col}' has {cat_s.get('distinct_count')} unique values.",
                severity="MEDIUM",
                evidence={"column": col, "cardinality": cat_s.get("distinct_count")},
                recommendation="Consider target encoding, frequency encoding, or grouping rare categories into an 'OTHER' bucket."
            )

    return findings
