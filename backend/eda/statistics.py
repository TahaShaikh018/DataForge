from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats
from pydantic import BaseModel

class StatisticalTestResult(BaseModel):
    test_name: str
    variable_1: str
    variable_2: Optional[str] = None
    status: str  # "SUCCESS" | "NOT_SUITABLE"
    reason: Optional[str] = None
    statistic: Optional[float] = None
    raw_p_value: Optional[float] = None
    adjusted_p_value: Optional[float] = None
    effect_size_type: Optional[str] = None
    effect_size_value: Optional[float] = None
    sample_size: int
    interpretation: str

def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculates Cohen's d effect size for two independent numerical samples."""
    n1, n2 = len(group1), len(group2)
    s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if s_pooled < 1e-8:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / s_pooled)

def compute_cramers_v(contingency_matrix: np.ndarray) -> float:
    """Calculates Cramér's V association metric for categorical contingency tables."""
    chi2, _, _, _ = stats.chi2_contingency(contingency_matrix)
    n = contingency_matrix.sum()
    if n == 0:
        return 0.0
    min_dim = min(contingency_matrix.shape) - 1
    if min_dim < 1:
        return 0.0
    return float(np.sqrt((chi2 / n) / min_dim))

def run_two_sample_test(
    group1: Any,
    group2: Any,
    col1_name: str = "group1",
    col2_name: str = "group2"
) -> Any:
    """Runs Welch's t-test or Mann-Whitney U test with Cohen's d effect size."""
    g1 = np.asarray(group1) if not isinstance(group1, np.ndarray) else group1
    g2 = np.asarray(group2) if not isinstance(group2, np.ndarray) else group2
    n1, n2 = len(g1), len(g2)
    if n1 < 5 or n2 < 5:
        return None


    if np.std(group1) == 0 and np.std(group2) == 0:
        return StatisticalTestResult(
            test_name="Two-Sample Test",
            variable_1=col1_name,
            variable_2=col2_name,
            status="NOT_SUITABLE",
            reason="Zero variance in both groups.",
            sample_size=n1 + n2,
            interpretation="Test skipped due to zero variance."
        )

    # Normality check
    p_norm1 = stats.shapiro(group1[:5000])[1] if n1 >= 8 else 1.0
    p_norm2 = stats.shapiro(group2[:5000])[1] if n2 >= 8 else 1.0

    d_val = compute_cohens_d(group1, group2)

    if p_norm1 > 0.05 and p_norm2 > 0.05:
        stat_val, p_val = stats.ttest_ind(group1, group2, equal_var=False)
        tname = "Welch's t-test"
    else:
        stat_val, p_val = stats.mannwhitneyu(group1, group2)
        tname = "Mann-Whitney U Test"

    p_clean = float(p_val) if not np.isnan(p_val) else 1.0
    s_clean = float(stat_val) if not np.isnan(stat_val) else 0.0

    interp = f"{tname} yielded p = {p_clean:.4f} (Cohen's d = {abs(d_val):.2f})."
    if p_clean < 0.05:
        interp += " Statistically significant difference detected between groups."
    else:
        interp += " No statistically significant difference detected between groups."

    sev = determine_effect_severity(d_val, "cohen_d")
    return {
        "test_used": tname,
        "statistic": round(s_clean, 4),
        "p_value": round(p_clean, 6),
        "cohen_d": round(abs(d_val), 4),
        "effect_severity": sev,
        "sample_size": n1 + n2,
        "interpretation": interp
    }


def run_chi_square_test(
    s1: pd.Series,
    s2: pd.Series,
    col1_name: str,
    col2_name: str
) -> StatisticalTestResult:
    """Runs Chi-Square Test of Independence with Cramér's V effect size."""
    if s1.nunique() > 50 or s2.nunique() > 50:
        top_s1 = s1.value_counts().head(50).index
        top_s2 = s2.value_counts().head(50).index
        mask = s1.isin(top_s1) & s2.isin(top_s2)
        ct = pd.crosstab(s1[mask], s2[mask])
    else:
        ct = pd.crosstab(s1, s2)
    n = ct.to_numpy().sum()

    if ct.shape[0] < 2 or ct.shape[1] < 2 or n < 10:
        return StatisticalTestResult(
            test_name="Chi-Square Test",
            variable_1=col1_name,
            variable_2=col2_name,
            status="NOT_SUITABLE",
            reason="Contingency table requires at least 2x2 dimensions and N >= 10 observations.",
            sample_size=n,
            interpretation="Test skipped due to invalid contingency table shape or small N."
        )

    chi2, p_val, dof, ex = stats.chi2_contingency(ct.to_numpy())
    v_val = compute_cramers_v(ct.to_numpy())

    p_clean = float(p_val) if not np.isnan(p_val) else 1.0
    c_clean = float(chi2) if not np.isnan(chi2) else 0.0

    interp = f"Chi-Square test yielded chi2 = {c_clean:.2f}, p = {p_clean:.4f} (Cramér's V = {v_val:.2f})."
    if p_clean < 0.05:
        interp += " Statistically significant categorical association detected."
    else:
        interp += " No statistically significant categorical association detected."

    return StatisticalTestResult(
        test_name="Chi-Square Test of Independence",
        variable_1=col1_name,
        variable_2=col2_name,
        status="SUCCESS",
        statistic=round(c_clean, 4),
        raw_p_value=round(p_clean, 6),
        adjusted_p_value=round(p_clean, 6),
        effect_size_type="cramers_v",
        effect_size_value=round(v_val, 4),
        sample_size=n,
        interpretation=interp
    )


def calculate_fdr_p_values(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR p-value correction."""
    n = len(p_values)
    if n == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * n
    cum_min = 1.0
    for i in range(n - 1, -1, -1):
        orig_idx, p = indexed[i]
        rank = i + 1
        adj_p = min(1.0, (p * n) / rank)
        cum_min = min(cum_min, adj_p)
        adjusted[orig_idx] = float(cum_min)
    return adjusted


def determine_effect_severity(effect_size: float, metric_type: str = "cohen_d") -> str:
    """Classifies effect size magnitude into severity levels."""
    val = abs(effect_size)
    if metric_type == "cohen_d":
        if val >= 0.8:
            return "CRITICAL"
        elif val >= 0.5:
            return "HIGH"
        elif val >= 0.2:
            return "MEDIUM"
        else:
            return "LOW"
    elif metric_type in ["cramer_v", "eta_squared"]:
        if val >= 0.5:
            return "CRITICAL"
        elif val >= 0.3:
            return "HIGH"
        elif val >= 0.1:
            return "MEDIUM"
        else:
            return "LOW"
    return "INFO"


def run_chi_square(s1: pd.Series, s2: pd.Series) -> Optional[Dict[str, Any]]:
    """Dict helper for Chi-Square test."""
    col1 = s1.name or "col1"
    col2 = s2.name or "col2"
    res = run_chi_square_test(s1, s2, str(col1), str(col2))
    if res.status != "SUCCESS":
        return None
    sev = determine_effect_severity(res.effect_size_value or 0.0, "cramer_v")
    ct = pd.crosstab(s1, s2)
    dof = (ct.shape[0] - 1) * (ct.shape[1] - 1)
    return {
        "test_used": res.test_name,
        "statistic": res.statistic,
        "p_value": res.raw_p_value,
        "cramer_v": res.effect_size_value,
        "effect_severity": sev,
        "degrees_of_freedom": dof,
        "sample_size": res.sample_size
    }

