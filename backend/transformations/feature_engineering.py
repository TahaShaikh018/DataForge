from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from backend.ml.config import FeatureEngineeringSpec

class FeatureEngineer:
    """Applies controlled math operations (ratio, difference, product, date_diff) between columns."""
    def __init__(self, specs: Optional[List[FeatureEngineeringSpec]] = None):
        self.specs = specs or []
        self.applied_specs: List[Dict[str, Any]] = []

    def fit(self, df_train: pd.DataFrame, specs: Optional[List[FeatureEngineeringSpec]] = None) -> "FeatureEngineer":
        use_specs = specs if specs is not None else self.specs
        self.applied_specs = [s.model_dump() for s in use_specs]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_result = df.copy()
        for s in self.applied_specs:
            new_col = s["name"]
            op = s["operation"]
            c1, c2 = s["col1"], s["col2"]

            if c1 not in df_result.columns or c2 not in df_result.columns:
                continue

            if op == "ratio":
                denom = df_result[c2].replace(0, np.nan)
                df_result[new_col] = (df_result[c1] / denom).fillna(0.0)

            elif op == "difference":
                df_result[new_col] = df_result[c1] - df_result[c2]

            elif op == "product":
                df_result[new_col] = df_result[c1] * df_result[c2]

            elif op == "date_diff":
                t1 = pd.to_datetime(df_result[c1], errors="coerce")
                t2 = pd.to_datetime(df_result[c2], errors="coerce")
                unit = s.get("parameters", {}).get("unit", "days")
                
                diff = (t1 - t2)
                if unit == "days":
                    df_result[new_col] = diff.dt.total_seconds() / (24 * 3600)
                elif unit == "hours":
                    df_result[new_col] = diff.dt.total_seconds() / 3600
                else:
                    df_result[new_col] = diff.dt.total_seconds() / (24 * 3600)
                df_result[new_col] = df_result[new_col].fillna(0.0)

        return df_result
