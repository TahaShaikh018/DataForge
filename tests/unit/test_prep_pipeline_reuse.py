import pytest
import pandas as pd
from backend.prep.pipeline_integration import (
    fit_and_execute_training_pipeline,
    transform_dataset_with_fitted_pipeline
)

def test_pipeline_non_refitting_identity():
    # Training data
    X_train = pd.DataFrame({
        "num": [10.0, 20.0, 30.0, 40.0, 50.0],
        "cat": ["A", "B", "A", "B", "A"]
    })
    X_test = pd.DataFrame({
        "num": [15.0, 25.0],
        "cat": ["B", "A"]
    })

    req_trans = {
        "imputation": {"strategy": "auto"},
        "encoding": {"strategy": "one_hot"},
        "scaling": {"strategy": "standard"}
    }

    # 1. Fit on Training set
    X_tr_trans, _, X_te_trans, fitted_steps, fitted_params = fit_and_execute_training_pipeline(
        X_train, None, X_test, req_trans
    )

    # 2. Transform unseen test dataset using fitted steps without refitting
    X_test_retransformed = transform_dataset_with_fitted_pipeline(X_test, fitted_steps)

    # 3. Assert identical output columns and values
    assert list(X_te_trans.columns) == list(X_test_retransformed.columns)
    pd.testing.assert_frame_equal(X_te_trans, X_test_retransformed)
