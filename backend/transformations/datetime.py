from typing import List, Dict, Any, Optional
import pandas as pd

class DatetimeExtractor:
    """Extracts calendar and time components from datetime columns."""
    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns or []
        self.extracted_features: Dict[str, List[str]] = {}

    def fit(self, df_train: pd.DataFrame, columns: Optional[List[str]] = None) -> "DatetimeExtractor":
        cols = columns if columns is not None else self.columns
        self.extracted_features = {}
        for col in cols:
            if col in df_train.columns:
                self.extracted_features[col] = [
                    f"{col}_year", f"{col}_month", f"{col}_day", f"{col}_weekday", f"{col}_is_weekend"
                ]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_result = df.copy()
        for col in list(self.extracted_features.keys()):
            if col in df_result.columns:
                ts = pd.to_datetime(df_result[col], errors="coerce")
                df_result[f"{col}_year"] = ts.dt.year.fillna(-1).astype(int)
                df_result[f"{col}_month"] = ts.dt.month.fillna(-1).astype(int)
                df_result[f"{col}_day"] = ts.dt.day.fillna(-1).astype(int)
                df_result[f"{col}_weekday"] = ts.dt.weekday.fillna(-1).astype(int)
                df_result[f"{col}_is_weekend"] = (ts.dt.weekday >= 5).astype(int)
                
                # Drop original datetime column after extraction
                df_result = df_result.drop(columns=[col])

        return df_result
