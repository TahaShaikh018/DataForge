import pytest
import pandas as pd
import numpy as np
from backend.ml.splitting import split_data
from backend.ml.config import SplitStrategyEnum, SplitRatios

def test_random_split():
    X = pd.DataFrame({"a": range(100), "b": range(100)})
    y = pd.Series([0, 1] * 50)
    
    X_tr, X_va, X_te, y_tr, y_va, y_te, meta = split_data(
        X, y, strategy=SplitStrategyEnum.RANDOM, ratios=SplitRatios(train=0.7, val=0.15, test=0.15), seed=42
    )
    assert len(X_tr) == 70
    assert len(X_va) == 15
    assert len(X_te) == 15

def test_stratified_split():
    X = pd.DataFrame({"feat": range(100)})
    y = pd.Series([0] * 80 + [1] * 20)
    
    X_tr, X_va, X_te, y_tr, y_va, y_te, meta = split_data(
        X, y, strategy=SplitStrategyEnum.STRATIFIED, ratios=SplitRatios(train=0.7, val=0.15, test=0.15), seed=42
    )
    # Check proportion of class 1 in train (~20%)
    assert abs(y_tr.mean() - 0.20) <= 0.05

def test_stratified_split_insufficient_samples_fails():
    X = pd.DataFrame({"feat": range(10)})
    y = pd.Series([0]*9 + [1]*1)  # class 1 has only 1 sample
    
    with pytest.raises(ValueError, match="Stratified splitting impossible"):
        split_data(X, y, strategy=SplitStrategyEnum.STRATIFIED)

def test_chronological_split():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    X = pd.DataFrame({"timestamp": dates, "val": range(100)})
    y = pd.Series(range(100))
    
    X_tr, X_va, X_te, y_tr, y_va, y_te, meta = split_data(
        X, y, strategy=SplitStrategyEnum.CHRONOLOGICAL, ratios=SplitRatios(train=0.7, val=0.15, test=0.15), timestamp_column="timestamp"
    )
    # Assert temporal ordering: train max date < test min date
    assert X_tr["timestamp"].max() < X_te["timestamp"].min()

def test_grouped_split_zero_entity_overlap():
    groups = [f"user_{i//10}" for i in range(100)]  # 10 users, 10 rows each
    X = pd.DataFrame({"user_id": groups, "feature": range(100)})
    y = pd.Series([0, 1] * 50)
    
    X_tr, X_va, X_te, y_tr, y_va, y_te, meta = split_data(
        X, y, strategy=SplitStrategyEnum.GROUPED, ratios=SplitRatios(train=0.7, val=0.15, test=0.15), group_column="user_id"
    )
    train_users = set(X_tr["user_id"].unique())
    test_users = set(X_te["user_id"].unique())
    
    # Assert zero entity overlap!
    assert len(train_users.intersection(test_users)) == 0
    assert meta.group_verification["group_leakage_prevented"] is True
