import pytest
import pandas as pd
from backend.prep.target_protection import validate_and_separate_target

def test_target_separation_success():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "income": [5000, 6000, 7000],
        "churn": [0, 1, 0]
    })
    X, y, info = validate_and_separate_target(df, target_column="churn", require_target=True)
    assert "churn" not in X.columns
    assert "age" in X.columns
    assert len(y) == 3
    assert info["target_configured"] is True

def test_missing_target_error():
    df = pd.DataFrame({"age": [20, 30]})
    with pytest.raises(ValueError, match="Target column is required"):
        validate_and_separate_target(df, target_column=None, require_target=True)

    with pytest.raises(ValueError, match="does not exist"):
        validate_and_separate_target(df, target_column="invalid_target", require_target=True)
