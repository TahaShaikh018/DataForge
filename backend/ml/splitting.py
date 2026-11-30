from typing import Tuple, Dict, Any, Optional, List
import pandas as pd
import numpy as np
from pydantic import BaseModel
from backend.ml.config import SplitStrategyEnum, SplitRatios

class SplitPartitionOutput(BaseModel):
    strategy: str
    seed: int
    ratios: Dict[str, float]
    shapes: Dict[str, List[int]]
    time_periods: Optional[Dict[str, Dict[str, str]]] = None
    group_verification: Optional[Dict[str, Any]] = None
    row_conservation: Optional[Dict[str, Any]] = None

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    strategy: SplitStrategyEnum = SplitStrategyEnum.RANDOM,
    ratios: SplitRatios = SplitRatios(),
    seed: int = 42,
    group_column: Optional[str] = None,
    timestamp_column: Optional[str] = None
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, pd.Series, Optional[pd.Series], pd.Series, SplitPartitionOutput]:
    """Partitions X and y into train, validation (optional), and test sets with target-awareness and split verification."""
    n_total = len(X)
    if n_total < 5:
        raise ValueError(f"Dataset has insufficient rows ({n_total}) for train/test splitting.")
        
    if strategy != SplitStrategyEnum.GROUPED or not group_column or group_column not in X.columns:
        group_column = None
    if strategy != SplitStrategyEnum.CHRONOLOGICAL or not timestamp_column or timestamp_column not in X.columns:
        timestamp_column = None

    train_ratio = ratios.train
    val_ratio = ratios.val
    test_ratio = ratios.test
    
    # 1. RANDOM SPLIT
    if strategy == SplitStrategyEnum.RANDOM:
        np.random.seed(seed)
        shuffled_indices = np.random.permutation(n_total)
        
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio) if val_ratio > 0 else 0
        
        train_idx = shuffled_indices[:n_train]
        if n_val > 0:
            val_idx = shuffled_indices[n_train:n_train + n_val]
            test_idx = shuffled_indices[n_train + n_val:]
        else:
            val_idx = np.array([], dtype=int)
            test_idx = shuffled_indices[n_train:]
            
        X_train, y_train = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy() if len(val_idx) > 0 else None
        y_val = y.iloc[val_idx].copy() if len(val_idx) > 0 else None
        X_test, y_test = X.iloc[test_idx].copy(), y.iloc[test_idx].copy()

    # 2. STRATIFIED SPLIT
    elif strategy == SplitStrategyEnum.STRATIFIED:
        # Check target class counts
        val_counts = y.value_counts()
        rare_classes = val_counts[val_counts < 2]
        if len(rare_classes) > 0:
            rare_class_str = ", ".join(f"'{k}' ({v} sample)" for k, v in rare_classes.items())
            raise ValueError(f"Stratified splitting impossible: target classes have less than 2 samples: {rare_class_str}. Use random splitting or collect more samples.")

        np.random.seed(seed)
        train_indices, val_indices, test_indices = [], [], []
        
        for cls_val, group in y.groupby(y, dropna=False):
            cls_indices = group.index.to_numpy()
            np.random.shuffle(cls_indices)
            n_cls = len(cls_indices)
            
            n_cls_train = int(n_cls * train_ratio)
            n_cls_val = int(n_cls * val_ratio) if val_ratio > 0 else 0
            
            train_indices.extend(cls_indices[:n_cls_train])
            if val_ratio > 0:
                val_indices.extend(cls_indices[n_cls_train:n_cls_train + n_cls_val])
                test_indices.extend(cls_indices[n_cls_train + n_cls_val:])
            else:
                test_indices.extend(cls_indices[n_cls_train:])

        X_train, y_train = X.loc[train_indices].copy(), y.loc[train_indices].copy()
        X_val = X.loc[val_indices].copy() if len(val_indices) > 0 else None
        y_val = y.loc[val_indices].copy() if len(val_indices) > 0 else None
        X_test, y_test = X.loc[test_indices].copy(), y.loc[test_indices].copy()

    # 3. CHRONOLOGICAL SPLIT
    elif strategy == SplitStrategyEnum.CHRONOLOGICAL:
        if not timestamp_column or timestamp_column not in X.columns:
            raise ValueError(f"Chronological splitting requires a valid 'timestamp_column' in features.")
            
        ts_series = pd.to_datetime(X[timestamp_column], errors="coerce")
        if ts_series.isna().sum() > 0.5 * len(ts_series):
            raise ValueError(f"Timestamp column '{timestamp_column}' contains invalid or non-parseable date values.")

        sorted_order = ts_series.sort_values().index
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio) if val_ratio > 0 else 0
        
        train_idx = sorted_order[:n_train]
        if n_val > 0:
            val_idx = sorted_order[n_train:n_train + n_val]
            test_idx = sorted_order[n_train + n_val:]
        else:
            val_idx = np.array([], dtype=int)
            test_idx = sorted_order[n_train:]
            
        X_train, y_train = X.loc[train_idx].copy(), y.loc[train_idx].copy()
        X_val = X.loc[val_idx].copy() if len(val_idx) > 0 else None
        y_val = y.loc[val_idx].copy() if len(val_idx) > 0 else None
        X_test, y_test = X.loc[test_idx].copy(), y.loc[test_idx].copy()

    # 4. GROUPED SPLIT
    elif strategy == SplitStrategyEnum.GROUPED:
        if not group_column or group_column not in X.columns:
            raise ValueError(f"Grouped splitting requires a valid 'group_column' in features.")

        groups = X[group_column].dropna().unique()
        if len(groups) < 2:
            raise ValueError(f"Group column '{group_column}' has less than 2 distinct groups ({len(groups)}). Grouped split is impossible.")

        np.random.seed(seed)
        shuffled_groups = np.random.permutation(groups)
        n_grp = len(shuffled_groups)
        
        n_grp_train = int(n_grp * train_ratio)
        n_grp_val = int(n_grp * val_ratio) if val_ratio > 0 else 0
        
        train_grps = set(shuffled_groups[:n_grp_train])
        val_grps = set(shuffled_groups[n_grp_train:n_grp_train + n_grp_val]) if val_ratio > 0 else set()
        test_grps = set(shuffled_groups[n_grp_train + n_grp_val:]) if val_ratio > 0 else set(shuffled_groups[n_grp_train:])

        # Strict assertion check: zero entity group overlap
        assert len(train_grps.intersection(test_grps)) == 0, "Group leakage detected between Train and Test!"
        if val_ratio > 0:
            assert len(train_grps.intersection(val_grps)) == 0, "Group leakage detected between Train and Validation!"

        train_mask = X[group_column].isin(train_grps)
        val_mask = X[group_column].isin(val_grps) if val_ratio > 0 else pd.Series(False, index=X.index)
        test_mask = X[group_column].isin(test_grps)

        X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
        X_val = X[val_mask].copy() if val_ratio > 0 else None
        y_val = y[val_mask].copy() if val_ratio > 0 else None
        X_test, y_test = X[test_mask].copy(), y[test_mask].copy()

    else:
        raise ValueError(f"Unsupported split strategy '{strategy}'.")

    # Time period metadata for chronological splits
    time_periods = None
    if strategy == SplitStrategyEnum.CHRONOLOGICAL and timestamp_column:
        ts = pd.to_datetime(X[timestamp_column], errors="coerce")
        time_periods = {
            "train_period": {"min": str(ts.loc[X_train.index].min()), "max": str(ts.loc[X_train.index].max())},
            "test_period": {"min": str(ts.loc[X_test.index].min()), "max": str(ts.loc[X_test.index].max())}
        }
        if X_val is not None:
            time_periods["val_period"] = {"min": str(ts.loc[X_val.index].min()), "max": str(ts.loc[X_val.index].max())}

    # Group verification metadata
    group_verification = None
    if strategy == SplitStrategyEnum.GROUPED and group_column:
        train_g = set(X_train[group_column].dropna().unique())
        test_g = set(X_test[group_column].dropna().unique())
        group_verification = {
            "group_column": group_column,
            "train_group_count": len(train_g),
            "test_group_count": len(test_g),
            "group_overlap_count": len(train_g.intersection(test_g)),
            "group_leakage_prevented": True
        }

    shapes_dict = {
        "train": [len(X_train), len(X_train.columns)],
        "test": [len(X_test), len(X_test.columns)]
    }
    if X_val is not None:
        shapes_dict["val"] = [len(X_val), len(X_val.columns)]

    n_train_rows = len(X_train)
    n_val_rows = len(X_val) if X_val is not None else 0
    n_test_rows = len(X_test)
    n_partitioned = n_train_rows + n_val_rows + n_test_rows
    n_removed = n_total - n_partitioned

    if len(X_test) == 0 or len(X_train) == n_total:
        raise ValueError("Invalid train/test split: training set equals entire dataset and no independent test partition exists.")


    row_conservation = {
        "source_rows": n_total,
        "train_rows": n_train_rows,
        "validation_rows": n_val_rows,
        "test_rows": n_test_rows,
        "partitioned_rows": n_partitioned,
        "removed_rows": n_removed,
        "row_conservation_status": "CONSERVED" if n_total == n_partitioned else f"REMOVED_{n_removed}_ROWS",
        "is_conserved": n_total == n_partitioned
    }

    meta = SplitPartitionOutput(
        strategy=strategy.value,
        seed=seed,
        ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
        shapes=shapes_dict,
        time_periods=time_periods,
        group_verification=group_verification,
        row_conservation=row_conservation
    )

    return X_train, X_val, X_test, y_train, y_val, y_test, meta


class SplitConfiguration(BaseModel):
    strategy: str = "random"
    ratios: Dict[str, float] = {"train": 0.7, "val": 0.15, "test": 0.15}
    random_seed: int = 42
    target_column: Optional[str] = None
    datetime_column: Optional[str] = None
    group_column: Optional[str] = None

class DatasetSplitResult(BaseModel):
    train_df: pd.DataFrame
    val_df: Optional[pd.DataFrame] = None
    test_df: pd.DataFrame
    meta: SplitPartitionOutput

    model_config = {"arbitrary_types_allowed": True}

def perform_dataset_split(
    df: pd.DataFrame,
    config: SplitConfiguration
) -> DatasetSplitResult:
    """Helper function wrapping split_data with DataFrame inputs and target separation."""
    if not config.target_column or config.target_column not in df.columns:
        raise ValueError(f"Target column '{config.target_column}' missing for dataset split.")

    original_cols = list(df.columns)
    y = df[config.target_column]
    X = df.drop(columns=[config.target_column])

    strat_enum = SplitStrategyEnum(config.strategy) if config.strategy in [s.value for s in SplitStrategyEnum] else SplitStrategyEnum.RANDOM
    ratios_obj = SplitRatios(
        train=config.ratios.get("train", 0.7),
        val=config.ratios.get("val", 0.15),
        test=config.ratios.get("test", 0.15)
    )

    X_train, X_val, X_test, y_train, y_val, y_test, meta = split_data(
        X, y,
        strategy=strat_enum,
        ratios=ratios_obj,
        seed=config.random_seed,
        group_column=config.group_column,
        timestamp_column=config.datetime_column
    )

    train_df = pd.concat([X_train, y_train], axis=1).reindex(columns=original_cols)

    val_df = None
    if X_val is not None and y_val is not None:
        val_df = pd.concat([X_val, y_val], axis=1).reindex(columns=original_cols)

    test_df = pd.concat([X_test, y_test], axis=1).reindex(columns=original_cols)

    return DatasetSplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        meta=meta
    )


def split_dataset_for_ml(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    stratify: bool = True,
    random_state: int = 42
) -> Dict[str, Any]:
    """Backwards-compatible alias for perform_dataset_split."""
    from backend.ml.config import SplitConfiguration, SplitStrategyEnum, SplitRatios
    strat = SplitStrategyEnum.STRATIFIED if stratify else SplitStrategyEnum.RANDOM
    ratios = SplitRatios(train=1.0 - test_size - val_size, val=val_size, test=test_size)
    cfg = SplitConfiguration(strategy=strat, ratios=ratios, random_seed=random_state, target_column=target_column)
    res = perform_dataset_split(df, cfg)

    X_tr = res.train_df.drop(columns=[target_column]) if res.train_df is not None else None
    X_v = res.val_df.drop(columns=[target_column]) if res.val_df is not None else None
    X_te = res.test_df.drop(columns=[target_column]) if res.test_df is not None else None

    n_tr = len(res.train_df) if res.train_df is not None else 0
    n_v = len(res.val_df) if res.val_df is not None else 0
    n_te = len(res.test_df) if res.test_df is not None else 0

    return {
        "row_conservation_status": (n_tr + n_v + n_te) == len(df),
        "train_rows": n_tr,
        "validation_rows": n_v,
        "test_rows": n_te,
        "X_train": X_tr,
        "X_val": X_v,
        "X_test": X_te
    }
