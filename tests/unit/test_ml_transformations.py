import pytest
import pandas as pd
import numpy as np
from backend.transformations.scaling import NumericalScaler
from backend.transformations.imputation import MLImputer
from backend.transformations.encoding import CategoricalEncoder
from backend.pipeline.builder import build_preprocessing_pipeline
from backend.pipeline.executor import fit_and_transform_pipeline
from backend.ml.config import TransformationsConfig

def test_train_only_fitting_proof_scaler():
    """MATHEMATICAL PROOF: Scaler MUST fit ONLY on X_train parameters, never X_test."""
    df_train = pd.DataFrame({"val": [10.0, 20.0, 30.0]})  # Mean = 20.0, Std = 10.0
    df_test = pd.DataFrame({"val": [1000.0, 2000.0, 3000.0]})  # Extreme test values!

    scaler = NumericalScaler({"val": "standard"})
    scaler.fit(df_train)

    expected_mean = 20.0
    expected_std = float(np.std([10.0, 20.0, 30.0], ddof=0))
    assert scaler.learned_params["val"]["mean"] == expected_mean
    assert abs(scaler.learned_params["val"]["std"] - expected_std) < 1e-5

    # Transform test set using TRAIN-fitted parameters
    df_test_trans = scaler.transform(df_test)

    # Test values transformed: (1000 - 20) / std
    expected_test_vals = [(v - expected_mean) / expected_std for v in [1000.0, 2000.0, 3000.0]]
    np.testing.assert_allclose(df_test_trans["val"].to_numpy(), expected_test_vals, rtol=1e-5)

def test_train_only_fitting_proof_imputer():
    """MATHEMATICAL PROOF: Imputer fill_value MUST come exclusively from X_train."""
    df_train = pd.DataFrame({"age": [10.0, 20.0, 30.0, None]})  # Median of train = 20.0
    df_test = pd.DataFrame({"age": [None, 999.0]})

    imp = MLImputer({"age": "median"})
    imp.fit(df_train)

    assert imp.learned_params["age"]["fill_value"] == 20.0

    df_test_trans = imp.transform(df_test)
    assert df_test_trans["age"].iloc[0] == 20.0

def test_encoder_unseen_categories_handle_unknown_ignore():
    """PROOF: OneHot encoder ignores unseen categories in X_test by setting dummies to 0."""
    df_train = pd.DataFrame({"color": ["red", "blue"]})
    df_test = pd.DataFrame({"color": ["green", "red"]})  # "green" is unseen in train!

    enc = CategoricalEncoder({"color": "one_hot"})
    enc.fit(df_train)

    df_test_trans = enc.transform(df_test)

    assert "color_red" in df_test_trans.columns
    assert "color_blue" in df_test_trans.columns
    assert "color_green" not in df_test_trans.columns  # No new column added for unseen test category!

    # Row 0 ("green"): color_red=0, color_blue=0
    assert df_test_trans["color_red"].iloc[0] == 0
    assert df_test_trans["color_blue"].iloc[0] == 0

    # Row 1 ("red"): color_red=1, color_blue=0
    assert df_test_trans["color_red"].iloc[1] == 1
    assert df_test_trans["color_blue"].iloc[1] == 0

def test_full_pipeline_executor_train_only_fit():
    """PROOF: Full pipeline executor fits strictly on X_train and transforms X_val and X_test consistently."""
    X_tr = pd.DataFrame({"num": [10.0, 20.0, 30.0], "cat": ["A", "B", "A"]})
    X_va = pd.DataFrame({"num": [15.0, 25.0], "cat": ["B", "C"]})  # "C" is unseen category
    X_te = pd.DataFrame({"num": [100.0, 200.0], "cat": ["A", "D"]}) # "D" is unseen category

    cfg = TransformationsConfig(
        imputation={"num": "median"},
        encoding={"cat": "one_hot"},
        scaling={"num": "standard"}
    )

    steps = build_preprocessing_pipeline(["num", "cat"], cfg)
    X_tr_out, X_va_out, X_te_out, fitted_steps, fitted_params, lineage = fit_and_transform_pipeline(steps, X_tr, X_va, X_te)

    # Feature schema & ordering MUST be identical across splits!
    assert list(X_tr_out.columns) == list(X_va_out.columns) == list(X_te_out.columns)

    # Scaler mean must equal 20.0 (from X_tr)
    assert fitted_params["scalers"]["num"]["mean"] == 20.0
