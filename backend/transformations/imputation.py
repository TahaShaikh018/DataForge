from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from backend.quality.missing import normalize_missing_series

class MLImputer:
    """Imputes missing values with parameters fitted exclusively on the training set."""
    def __init__(self, strategies: Optional[Dict[str, str]] = None):
        self.strategies = strategies or {}  # col -> "mean" | "median" | "mode" | "constant"
        self.learned_params: Dict[str, Any] = {}  # col -> {"strategy": s, "fill_value": val}

    def fit(self, df_train: pd.DataFrame, columns: Optional[List[str]] = None) -> "MLImputer":
        cols_to_fit = columns if columns is not None else list(self.strategies.keys())
        self.learned_params = {}
        
        for col in cols_to_fit:
            if col not in df_train.columns:
                continue
            series_norm = normalize_missing_series(df_train[col])
            is_num = pd.api.types.is_numeric_dtype(series_norm) and not pd.api.types.is_bool_dtype(series_norm)
            
            # Check string numeric coercion
            if not is_num and series_norm.dropna().count() > 0:
                s_coerced = pd.to_numeric(series_norm, errors="coerce")
                if s_coerced.notna().sum() / max(series_norm.dropna().count(), 1) >= 0.90:
                    is_num = True
                    series_norm = s_coerced

            strat = self.strategies.get(col, "median" if is_num else "mode")
            s = series_norm.dropna()
            
            fill_val = None
            if len(s) == 0:
                fill_val = 0.0 if is_num else "missing"
            elif strat == "mean":
                s_num = pd.to_numeric(s, errors="coerce")
                fill_val = float(s_num.mean())
            elif strat == "median":
                s_num = pd.to_numeric(s, errors="coerce")
                fill_val = float(s_num.median())
            elif strat in ["mode", "most_frequent"]:
                mode_vals = s.mode()
                if len(mode_vals) > 0:
                    # Deterministic tie-breaker
                    mode_vals_sorted = sorted(mode_vals.tolist(), key=lambda x: str(x))
                    raw_mode = mode_vals_sorted[0]
                    if isinstance(raw_mode, (np.integer, np.floating, int, float)):
                        fill_val = float(raw_mode)
                    elif isinstance(raw_mode, (bool, np.bool_)):
                        fill_val = bool(raw_mode)
                    else:
                        fill_val = str(raw_mode)
                else:
                    fill_val = "missing"
            elif strat == "constant":
                fill_val = 0.0 if is_num else "missing"

            self.learned_params[col] = {
                "strategy": strat,
                "fill_value": fill_val,
                "is_numeric": is_num
            }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_result = df.copy()
        for col, info in self.learned_params.items():
            if col in df_result.columns:
                series_norm = normalize_missing_series(df_result[col])
                fill_val = info["fill_value"]
                
                if info.get("is_numeric", False):
                    series_num = pd.to_numeric(series_norm, errors="coerce")
                    df_result[col] = series_num.fillna(fill_val).astype(float)
                else:
                    s_filled = series_norm.fillna(fill_val)
                    df_result[col] = s_filled
        return df_result

