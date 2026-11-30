import pytest
from backend.prep.config import PreparationConfig

def test_preparation_config_defaults():
    cfg = PreparationConfig(source_dataset_id="ds_100")
    assert cfg.source_dataset_id == "ds_100"
    assert cfg.preparation_mode == "ANALYTICS_READY"
    assert cfg.split_strategy == "random"
    assert cfg.split_ratios == {"train": 0.7, "val": 0.15, "test": 0.15}

def test_preparation_config_custom():
    cfg = PreparationConfig(
        source_dataset_id="ds_101",
        preparation_mode="ML_TRAINING",
        target_column="churned",
        feature_columns=["age", "income"],
        excluded_columns=["user_id"]
    )
    assert cfg.preparation_mode == "ML_TRAINING"
    assert cfg.target_column == "churned"
    assert cfg.feature_columns == ["age", "income"]
    assert cfg.excluded_columns == ["user_id"]
