import pytest
import pandas as pd
import numpy as np
from backend.profiling.schema_detector import infer_dataset_schema, get_normalized_analysis_dataframe
from backend.quality.outliers import analyze_outliers, detect_outliers
from backend.eda.target_analysis import analyze_target_column
from backend.eda.correlations import analyze_correlations
from backend.prep.warnings import generate_pre_pipeline_warnings


def test_eda_feature_role_consistency():
    """Verify schema detector role classifications are consistently used."""
    df = pd.DataFrame({
        "id_col": [f"ID_{i}" for i in range(100)],
        "binary_num": [0, 1] * 50,
        "bool_col": [True, False] * 50,
        "cont_num": np.linspace(1.0, 100.0, 100),
        "cat_col": ["A", "B", "C", "D"] * 25,
        "target": [0, 1] * 50
    })
    
    schema_info = infer_dataset_schema(df)
    classifications = schema_info["classifications"]
    
    assert classifications["id_col"]["identifier_status"] is True
    assert classifications["binary_num"]["binary_status"] is True
    assert classifications["bool_col"]["boolean_status"] is True
    assert classifications["cont_num"]["semantic_role"] in ["continuous", "continuous_numeric"]
    assert classifications["cat_col"]["semantic_role"] == "categorical"


def test_outlier_detection_excludes_binary_and_boolean():
    """Verify binary/boolean columns are never scanned for outliers."""
    df = pd.DataFrame({
        "bool_col": [True, False] * 50,
        "binary_num": [0, 1] * 50,
        "two_val_num": [10, 50] * 50,
        "cont_with_outliers": [1.0, 2.0, 3.0, 2.5, 2.1, 2.2, 2.3, 2.4, 2.2, 1000.0] * 10
    })
    
    schema_info = infer_dataset_schema(df)
    results = analyze_outliers(df, schema_info=schema_info)
    columns_scanned = [item["column"] for item in results]
    
    assert "bool_col" not in columns_scanned
    assert "binary_num" not in columns_scanned
    assert "two_val_num" not in columns_scanned
    assert "cont_with_outliers" in columns_scanned


def test_identifier_exclusion_from_target_analysis():
    """Verify identifiers are excluded from feature associations and present in excluded_identifiers inventory."""
    df = pd.DataFrame({
        "user_uuid": [f"USR_{i:04d}" for i in range(100)],
        "num_feature": np.random.randn(100),
        "target": [0, 1] * 50
    })
    
    schema_info = infer_dataset_schema(df)
    res = analyze_target_column(df, "target", schema_info=schema_info)
    
    excluded_features = [item["feature"] for item in res["excluded_identifiers"]]
    assert "user_uuid" in excluded_features
    
    assoc_features = [a["feature"] for a in res.get("associations_with_features", [])]
    assert "user_uuid" not in assoc_features
    assert "num_feature" in assoc_features


def test_strong_correlations_threshold_and_deduplication():
    """Verify strong correlations respects threshold and deduplicates (A, B) / (B, A)."""
    np.random.seed(42)
    x = np.random.rand(100)
    y = x * 0.99  # very strong correlation with x
    z = np.random.rand(100) # uncorrelated
    
    df = pd.DataFrame({"feat_a": x, "feat_b": y, "feat_c": z})
    schema_info = infer_dataset_schema(df)
    
    res = analyze_correlations(df, min_correlation_threshold=0.85, schema_info=schema_info)
    strong = res.get("strong_correlations", [])
    
    # Should contain exactly 1 pair between feat_a and feat_b
    assert len(strong) == 1
    pair = strong[0]
    assert set([pair["feature_1"], pair["feature_2"]]) == {"feat_a", "feat_b"}
    assert abs(pair["correlation"]) >= 0.85
    assert "adjusted_p_value" in pair


def test_target_associations_fdr_and_effect_severity():
    """Verify Benjamini-Hochberg FDR correction and effect severity tags."""
    df = pd.DataFrame({
        "feat_strong": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 5,
        "feat_weak": np.random.randn(50),
        "target": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 5
    })
    
    schema_info = infer_dataset_schema(df)
    res = analyze_target_column(df, "target", schema_info=schema_info)
    
    assocs = res.get("associations_with_features", [])
    assert len(assocs) > 0
    for a in assocs:
        assert "adjusted_p_value" in a
        assert "effect_severity" in a
        assert "interpretation" in a
        assert a["effect_severity"] in ["LOW", "MEDIUM", "HIGH"]


def test_skewness_warning_suppression_for_non_continuous():
    """Verify skewness warnings & log recommendations are suppressed for binary/boolean/categorical features."""
    df = pd.DataFrame({
        "binary_skewed": [0] * 95 + [1] * 5,  # Highly imbalanced binary
        "bool_skewed": [False] * 90 + [True] * 10,
        "cont_skewed": [1.0] * 85 + [10.0] * 5 + [1000.0] * 10
    })
    
    schema_info = infer_dataset_schema(df)
    warnings = generate_pre_pipeline_warnings(df, schema_info=schema_info)
    
    skew_warning_cols = [w["column"] for w in warnings if w.get("warning_type") in ["SKEWNESS", "EXTREME_SKEW"]]
    
    assert "binary_skewed" not in skew_warning_cols
    assert "bool_skewed" not in skew_warning_cols
    assert "cont_skewed" in skew_warning_cols


def test_high_cardinality_eda_memory_safety():
    """Verify EDA execution handles high cardinality string targets and features without memory allocation errors."""
    from backend.eda.report import run_full_eda
    np.random.seed(42)
    n_rows = 5000
    df = pd.DataFrame({
        "item_id": [f"item_{i}" for i in range(n_rows)],  # 5,000 unique categories
        "price_str": [f"{(i * 1.25):.2f}" for i in range(n_rows)],  # 5,000 unique numeric-shaped strings
        "category": np.random.choice(["A", "B", "C", "D"], size=n_rows),
        "quantity": np.random.randint(1, 100, size=n_rows)
    })
    
    # Running EDA with high-cardinality target 'price_str' MUST execute safely without memory errors
    report = run_full_eda(df, dataset_id="ds_high_card", target_column="price_str")
    assert report["overview"]["row_count"] == n_rows
    assert "target_analysis" in report
    assert report["target_analysis"]["target_configured"] is True
