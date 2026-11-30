import pytest
from backend.eda.findings import generate_eda_findings

def test_findings_generation():
    overview = {"row_count": 100, "column_count": 5}
    target_analysis = {
        "target_configured": True,
        "target_column": "target",
        "target_type": "classification",
        "imbalance_ratio": 6.0
    }
    missingness = {"overall_missing_pct": 25.0, "column_missingness": []}
    outliers = {"column_outlier_summaries": []}
    correlations = {"strong_correlations": []}
    
    findings = generate_eda_findings(
        overview=overview,
        target_analysis=target_analysis,
        distributions=[],
        numerical_stats=[],
        categorical_stats=[],
        missingness=missingness,
        outliers=outliers,
        correlations=correlations,
        relationships={}
    )
    
    assert len(findings) >= 2
    rule_ids = [f["rule_id"] for f in findings]
    assert "RULE_MISSINGNESS_HIGH" in rule_ids
    assert "RULE_TARGET_IMBALANCE" in rule_ids
    
    for f in findings:
        assert "finding_id" in f
        assert "analysis_id" in f
        assert "dataset_version" in f
        assert "evidence" in f
        assert f["severity"] in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
