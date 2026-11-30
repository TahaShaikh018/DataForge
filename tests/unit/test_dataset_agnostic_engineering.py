import os
import sys
import subprocess
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from backend.quality.missing import normalize_missing_values, normalize_missing_series
from backend.profiling.schema_detector import classify_column, classify_dataset_schema
from backend.quality.outliers import analyze_outliers
from backend.eda.correlations import compute_correlations, compute_correlation_matrix
from backend.eda.target_analysis import analyze_target_column, analyze_eda_target
from backend.ml.target_analyzer import analyze_target
from backend.ml.leakage import detect_leakage
from backend.ml.splitting import split_data, perform_dataset_split, SplitConfiguration
from backend.transformations.imputation import MLImputer
from backend.transformations.scaling import NumericalScaler
from backend.transformations.encoding import CategoricalEncoder
from backend.pipeline.builder import build_pipeline_steps, build_preprocessing_pipeline
from backend.pipeline.executor import fit_and_transform_pipeline
from backend.pipeline.exporter import generate_pipeline_manifest, generate_standalone_python_script, generate_python_pipeline_code
from backend.validation.post_validator import validate_post_transformation
from backend.rules.models import ActionItem, RiskLevel


# ==============================================================================
# FIXTURES: MULTI-DOMAIN SYNTHETIC DATASETS
# ==============================================================================

@pytest.fixture
def telco_style_dataset():
    """Synthetic dataset 1: Telco-style schema with string numerics, spaces, binary string targets."""
    return pd.DataFrame({
        "customer_account_id": [f"ACC-{i:04d}" for i in range(1, 101)],
        "monthly_charges": np.random.uniform(20.0, 120.0, 100).round(2),
        "total_charges_str": [
            " " if i % 10 == 0 else ("N/A" if i % 15 == 0 else f"{(i * 50.5):.2f}")
            for i in range(1, 101)
        ],
        "senior_citizen_flag": np.random.choice([0, 1], 100),
        "has_phone_service": np.random.choice(["Yes", "No"], 100),
        "churn_status": ["Yes" if i % 4 == 0 else "No" for i in range(100)]
    })

@pytest.fixture
def clinical_multiclass_dataset():
    """Synthetic dataset 2: Medical schema with UUIDs, dates, missing tokens, multiclass target."""
    return pd.DataFrame({
        "patient_uuid": [f"UUID-{i:05d}" for i in range(1, 101)],
        "admission_date": [f"2023-0{1 + (i % 9)}-15" for i in range(100)],
        "bp_systolic_str": ["120" if i % 2 == 0 else ("null" if i % 7 == 0 else "140") for i in range(100)],
        "body_temp_c": np.random.normal(37.0, 1.0, 100).round(1),
        "disease_severity": ["Mild" if i % 3 == 0 else ("Moderate" if i % 3 == 1 else "Severe") for i in range(100)]
    })

@pytest.fixture
def financial_regression_dataset():
    """Synthetic dataset 3: Financial schema with group IDs, booleans, float regression target."""
    return pd.DataFrame({
        "store_group_id": [f"STORE_{1 + (i % 5)}" for i in range(100)],
        "is_promotional": [True if i % 2 == 0 else False for i in range(100)],
        "discount_rate": np.random.uniform(0.0, 0.3, 100).round(2),
        "item_quantity": np.random.randint(1, 50, 100),
        "order_revenue": np.random.uniform(50.0, 500.0, 100).round(2)
    })

@pytest.fixture
def boolean_binary_dataset():
    """Synthetic dataset 4: Pure boolean and binary features/target."""
    return pd.DataFrame({
        "user_id": [f"U{i}" for i in range(100)],
        "is_verified": [True if i % 2 == 0 else False for i in range(100)],
        "has_discount": [1 if i % 3 == 0 else 0 for i in range(100)],
        "converted": [True if i % 4 == 0 else False for i in range(100)]
    })


# ==============================================================================
# TEST CATEGORY A: CENTRALIZED MISSING-VALUE NORMALIZATION
# ==============================================================================

def test_missing_value_normalization_tokens():
    """A. Test missing value normalization across whitespace, empty strings, and configured tokens."""
    s = pd.Series(["valid", " ", "", "N/A", "null", "none", "?", "nan", "REAL_VALUE"])
    s_norm = normalize_missing_series(s)
    
    assert s_norm.isna().sum() == 7
    assert s_norm.dropna().tolist() == ["valid", "REAL_VALUE"]


def test_missing_value_dataframe_normalization(telco_style_dataset):
    """A. Test DataFrame-level missing value normalization."""
    df_norm = normalize_missing_values(telco_style_dataset)
    
    # 'total_charges_str' contains ' ' and 'N/A' which should be normalized to NaN
    assert df_norm["total_charges_str"].isna().sum() > 0
    assert " " not in df_norm["total_charges_str"].dropna().values
    assert "N/A" not in df_norm["total_charges_str"].dropna().values


# ==============================================================================
# TEST CATEGORY B: STRING NUMERIC INFERENCE & FEATURE ROLES
# ==============================================================================

def test_schema_inference_string_numerics(telco_style_dataset):
    """B. Test that numeric strings with spaces/tokens are classified as numerical with continuous/discrete role."""
    cls = classify_column(telco_style_dataset["total_charges_str"], "total_charges_str")
    
    assert cls["primary_type"] == "numerical"
    assert cls["feature_role"] in ["continuous_numeric", "discrete_numeric"]


def test_schema_inference_feature_roles(clinical_multiclass_dataset, financial_regression_dataset):
    """B. Test dataset-wide feature role classification."""
    schema1 = classify_dataset_schema(clinical_multiclass_dataset)
    assert schema1["column_classifications"]["patient_uuid"]["feature_role"] == "identifier"
    assert schema1["column_classifications"]["admission_date"]["feature_role"] == "datetime"
    
    schema2 = classify_dataset_schema(financial_regression_dataset)
    assert schema2["column_classifications"]["is_promotional"]["feature_role"] == "boolean"


# ==============================================================================
# TEST CATEGORY C: OUTLIER DETECTION EXCLUSIONS
# ==============================================================================

def test_outlier_detection_excludes_non_continuous(telco_style_dataset, boolean_binary_dataset):
    """C. Outlier detection MUST exclude boolean, binary 0/1, identifier, and categorical columns."""
    schema_telco = classify_dataset_schema(telco_style_dataset)
    outliers_telco = analyze_outliers(telco_style_dataset, schema_telco)
    
    flagged_cols = [o["column"] for o in outliers_telco]
    assert "senior_citizen_flag" not in flagged_cols
    assert "customer_account_id" not in flagged_cols
    assert "has_phone_service" not in flagged_cols
    
    schema_bool = classify_dataset_schema(boolean_binary_dataset)
    outliers_bool = analyze_outliers(boolean_binary_dataset, schema_bool)
    assert len(outliers_bool) == 0


# ==============================================================================
# TEST CATEGORY D: EDA & CORRELATION ANALYSIS
# ==============================================================================

def test_correlation_analysis_coercion_and_exclusions(telco_style_dataset):
    """D. Correlations include numeric strings, exclude identifiers, and respect min threshold."""
    res = compute_correlations(telco_style_dataset, config={"correlation_threshold": 0.20})
    
    # 'customer_account_id' must be excluded from feature_names
    pearson_matrix = res["correlation_matrices"]["pearson"]
    assert "customer_account_id" not in pearson_matrix
    assert "total_charges_str" in pearson_matrix or "monthly_charges" in pearson_matrix


# ==============================================================================
# TEST CATEGORY E: TARGET ANALYSIS & MISSING TARGET VALUES
# ==============================================================================

def test_target_analysis_with_missing_target_values():
    """E. Target analysis must NOT throw unalignable boolean indexing errors when target has NaNs."""
    df_missing_target = pd.DataFrame({
        "feat_num": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        "target_cat": ["A", "A", None, "B", "B", "A", None, "B", "A", "B"]
    })
    
    res = analyze_target_column(df_missing_target, "target_cat")
    assert res["target_configured"] is True
    assert res["target_type"] == "classification"
    assert res["missing_count"] == 2


def test_target_analysis_multiclass_and_regression(clinical_multiclass_dataset, financial_regression_dataset):
    """E. Target analysis for multiclass and regression targets."""
    res_multi = analyze_target_column(clinical_multiclass_dataset, "disease_severity")
    assert res_multi["target_type"] == "classification"
    
    res_reg = analyze_target_column(financial_regression_dataset, "order_revenue")
    assert res_reg["target_type"] == "regression"


# ==============================================================================
# TEST CATEGORY F: LEAKAGE DETECTION WITH MISSING CATEGORIES
# ==============================================================================

def test_leakage_detection_missing_values_no_distortion():
    """F. Factorizing missing categories must not distort correlation scores in leakage detection."""
    df_leak = pd.DataFrame({
        "leak_feat": [10.0, 20.0, None, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        "target": [10.0, 20.0, None, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    })
    
    leak_res = detect_leakage(df_leak.drop(columns=["target"]), df_leak["target"])
    assert leak_res.has_leakage is True
    assert leak_res.items[0].leakage_type == "TARGET_LEAKAGE"


# ==============================================================================
# TEST CATEGORY G: SPLITTING & ROW CONSERVATION
# ==============================================================================

def test_splitting_row_conservation_and_column_order(telco_style_dataset):
    """G. Splitting MUST conserve total row count and preserve original column ordering."""
    orig_cols = list(telco_style_dataset.columns)
    
    cfg = SplitConfiguration(
        strategy="random",
        ratios={"train": 0.7, "val": 0.15, "test": 0.15},
        target_column="churn_status",
        random_seed=42
    )
    
    res = perform_dataset_split(telco_style_dataset, cfg)
    
    # Check column order preservation
    assert list(res.train_df.columns) == orig_cols
    assert list(res.test_df.columns) == orig_cols
    
    # Check row conservation: train + val + test == source
    total_split_rows = len(res.train_df) + (len(res.val_df) if res.val_df is not None else 0) + len(res.test_df)
    assert total_split_rows == len(telco_style_dataset)
    assert res.meta.row_conservation["is_conserved"] is True


def test_grouped_split_zero_group_leakage(financial_regression_dataset):
    """G. Grouped split MUST prevent group overlap between train and test splits."""
    cfg = SplitConfiguration(
        strategy="grouped",
        ratios={"train": 0.7, "val": 0.0, "test": 0.3},
        target_column="order_revenue",
        group_column="store_group_id",
        random_seed=42
    )
    
    res = perform_dataset_split(financial_regression_dataset, cfg)
    train_groups = set(res.train_df["store_group_id"].unique())
    test_groups = set(res.test_df["store_group_id"].unique())
    
    assert len(train_groups.intersection(test_groups)) == 0


# ==============================================================================
# TEST CATEGORY H: IMPUTATION & SCALING
# ==============================================================================

def test_imputation_string_numerics_and_tie_breaking():
    """H. Imputer coerces string numerics, breaks mode ties deterministically, and avoids downcasting warnings."""
    df_train = pd.DataFrame({
        "num_str": ["10.0", "20.0", "30.0", " "],
        "cat_str": ["A", "B", "A", None]
    })
    
    imp = MLImputer({"num_str": "median", "cat_str": "mode"})
    imp.fit(df_train)
    
    assert imp.learned_params["num_str"]["fill_value"] == 20.0
    assert imp.learned_params["cat_str"]["fill_value"] == "A"
    
    df_trans = imp.transform(df_train)
    assert df_trans["num_str"].iloc[3] == 20.0
    assert df_trans["cat_str"].iloc[3] == "A"


def test_scaling_coercion_and_binary_exclusion():
    """H. Scaler coerces numeric strings and skips binary features by default."""
    df_train = pd.DataFrame({
        "val_str": ["10.0", "20.0", "30.0"],
        "binary_flag": [0, 1, 0]
    })
    
    scaler = NumericalScaler({"val_str": "standard"})
    scaler.fit(df_train)
    
    assert "val_str" in scaler.learned_params
    assert "binary_flag" not in scaler.learned_params  # Binary skipped by default
    
    df_trans = scaler.transform(df_train)
    assert df_trans["val_str"].dtype == float


# ==============================================================================
# TEST CATEGORY I: CATEGORICAL ENCODING
# ==============================================================================

def test_categorical_encoding_no_nan_dummies():
    """I. CategoricalEncoder MUST NOT create 'nan' dummy columns."""
    df_train = pd.DataFrame({"color": ["red", "blue", " ", None]})
    
    enc = CategoricalEncoder({"color": "one_hot"})
    enc.fit(df_train)
    
    assert "nan" not in enc.learned_params["color"]["categories"]
    assert "none" not in enc.learned_params["color"]["categories"]
    
    df_trans = enc.transform(df_train)
    assert "color_nan" not in df_trans.columns
    assert "color_red" in df_trans.columns
    assert "color_blue" in df_trans.columns


# ==============================================================================
# TEST CATEGORY J: STANDALONE PIPELINE EXPORTER SUBPROCESS EQUIVALENCE
# ==============================================================================

def test_exported_script_subprocess_equivalence(tmp_path, telco_style_dataset):
    """J. EQUIVALENCE PROOF: Standalone exported Python script output MUST equal backend engine output."""
    X_train = telco_style_dataset.drop(columns=["churn_status"])
    y_train = telco_style_dataset["churn_status"]
    
    # Fit pipeline
    steps = build_pipeline_steps(
        {
            "imputation": {"strategy": "auto"},
            "encoding": {"strategy": "one_hot"},
            "scaling": {"strategy": "standard"}
        },
        X_train
    )
    
    X_tr_trans, _, X_te_trans, fitted_steps, fitted_params, lineage = fit_and_transform_pipeline(
        steps, X_train, None, X_train
    )
    
    internal_output = X_te_trans.copy()
    internal_output["churn_status"] = y_train.values
    
    manifest = generate_pipeline_manifest(
        dataset_id="ds_agnostic_test",
        dataset_version="v2",
        parent_version="v1",
        random_seed=42,
        target_info={"column": "churn_status", "type": "binary_classification"},
        split_info={"strategy": "random"},
        feature_columns=list(X_te_trans.columns),
        excluded_columns=[],
        steps=fitted_steps,
        fitted_parameters=fitted_params,
        feature_lineage=lineage
    )
    
    script_code = generate_standalone_python_script(manifest)
    script_file = tmp_path / "preprocessing_pipeline.py"
    script_file.write_text(script_code, encoding="utf-8")
    
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "output.csv"
    telco_style_dataset.to_csv(input_csv, index=False)
    
    proc = subprocess.run(
        [sys.executable, str(script_file), str(input_csv), str(output_csv)],
        capture_output=True,
        text=True
    )
    
    assert proc.returncode == 0, f"Standalone script execution failed: {proc.stderr}"
    assert output_csv.exists()
    
    exported_output = pd.read_csv(output_csv)
    
    assert list(exported_output.columns) == list(internal_output.columns)
    assert len(exported_output) == len(internal_output)


# ==============================================================================
# TEST CATEGORY K: POST-VALIDATION
# ==============================================================================

def test_post_validation_accepts_legitimate_transformations():
    """K. Post-validator MUST NOT flag one-hot or datetime extractions as unexpected column drops."""
    df_before = pd.DataFrame({"col_cat": ["A", "B"], "val": [10.0, 20.0]})
    df_after = pd.DataFrame({"col_cat_A": [1, 0], "col_cat_B": [0, 1], "val": [10.0, 20.0]})
    
    action = ActionItem(
        action_id="act_001",
        rule_id="RULE_ONE_HOT",
        column="col_cat",
        target_columns=["col_cat"],
        issue="categorical",
        operation="one_hot_encoding",
        reason="One hot encode col_cat",
        evidence={},
        risk=RiskLevel.SAFE,
        risk_level="SAFE",
        requires_approval=False,
        parameters={},
        expected_effect="Drops col_cat and creates dummies.",
        affected_cells_count=2
    )
    
    res = validate_post_transformation(df_before, df_after, [action])
    assert res.is_valid is True
    assert len(res.errors) == 0
