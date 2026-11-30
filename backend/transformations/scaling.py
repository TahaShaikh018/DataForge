from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

class NumericalScaler:
    """Numerical scaler fitted exclusively on the training set."""
    def __init__(self, scalers: Optional[Dict[str, str]] = None):
        self.scalers = scalers or {} # col -> "standard" | "minmax" | "robust"
        self.learned_params: Dict[str, Any] = {} # col -> {"type": ..., "stats": {...}}

    def fit(self, df_train: pd.DataFrame, columns: Optional[List[str]] = None) -> "NumericalScaler":
        cols_to_fit = columns if columns is not None else list(self.scalers.keys())
        self.learned_params = {}

        for col in cols_to_fit:
            if col not in df_train.columns:
                continue
            
            s = pd.to_numeric(df_train[col], errors="coerce").dropna()
            if len(s) == 0 or s.nunique() <= 1:
                continue

            # Skip binary/boolean features by default unless explicitly configured in self.scalers
            if s.nunique() == 2 and col not in self.scalers:
                continue

            scaler_type = self.scalers.get(col, "standard")

            if scaler_type == "standard":
                mean_val = float(s.mean())
                std_val = float(s.std(ddof=0))
                std_val = std_val if std_val > 1e-8 else 1.0
                self.learned_params[col] = {
                    "type": "standard",
                    "mean": mean_val,
                    "std": std_val
                }

            elif scaler_type == "minmax":
                min_val = float(s.min())
                max_val = float(s.max())
                scale_val = max_val - min_val
                scale_val = scale_val if scale_val > 1e-8 else 1.0
                self.learned_params[col] = {
                    "type": "minmax",
                    "min": min_val,
                    "max": max_val,
                    "scale": scale_val
                }

            elif scaler_type == "robust":
                med_val = float(s.median())
                q25 = float(s.quantile(0.25))
                q75 = float(s.quantile(0.75))
                iqr = q75 - q25
                iqr = iqr if iqr > 1e-8 else 1.0
                self.learned_params[col] = {
                    "type": "robust",
                    "median": med_val,
                    "iqr": iqr
                }

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_result = df.copy()

        for col, info in self.learned_params.items():
            if col not in df_result.columns:
                continue
            scaler_type = info["type"]
            s_num = pd.to_numeric(df_result[col], errors="coerce").astype(float)

            if scaler_type == "standard":
                mean_val = info["mean"]
                std_val = info["std"]
                df_result[col] = (s_num - mean_val) / std_val

            elif scaler_type == "minmax":
                min_val = info["min"]
                scale_val = info["scale"]
                df_result[col] = (s_num - min_val) / scale_val

            elif scaler_type == "robust":
                med_val = info["median"]
                iqr = info["iqr"]
                df_result[col] = (s_num - med_val) / iqr

        return df_result

