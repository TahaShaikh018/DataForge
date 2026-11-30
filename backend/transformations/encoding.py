from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from backend.quality.missing import normalize_missing_series

def canonicalize_category_str(val: str) -> str:
    """Canonicalizes category values so 0, 0.0, '0', '0.0' map consistently."""
    v = str(val).strip()
    if v.endswith(".0"):
        int_part = v[:-2]
        if int_part.lstrip("-").isdigit():
            return int_part
    return v

class CategoricalEncoder:
    """Categorical encoder fitted exclusively on the training set with handle_unknown='ignore'."""
    def __init__(self, encodings: Optional[Dict[str, str]] = None):
        self.encodings = encodings or {}  # col -> "one_hot" | "ordinal" | "frequency"
        self.learned_params: Dict[str, Any] = {} # col -> {"type": ..., "categories": [...], ...}

    def fit(self, df_train: pd.DataFrame, columns: Optional[List[str]] = None) -> "CategoricalEncoder":
        cols_to_fit = columns if columns is not None else list(self.encodings.keys())
        self.learned_params = {}

        for col in cols_to_fit:
            if col not in df_train.columns:
                continue
            enc_type = self.encodings.get(col, "one_hot")
            s_norm = normalize_missing_series(df_train[col]).dropna().astype(str).map(canonicalize_category_str)
            unique_cats = sorted([c for c in s_norm.unique().tolist() if c.lower() not in ["nan", "none", "<na>"]])

            if enc_type == "one_hot":
                self.learned_params[col] = {
                    "type": "one_hot",
                    "categories": unique_cats
                }
            elif enc_type == "ordinal":
                cat_map = {cat: idx for idx, cat in enumerate(unique_cats)}
                self.learned_params[col] = {
                    "type": "ordinal",
                    "categories": unique_cats,
                    "mapping": cat_map
                }
            elif enc_type == "frequency":
                freq_map = (s_norm.value_counts(normalize=True)).to_dict()
                self.learned_params[col] = {
                    "type": "frequency",
                    "categories": unique_cats,
                    "mapping": freq_map
                }

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_result = df.copy()

        for col, info in self.learned_params.items():
            if col not in df_result.columns:
                continue
            enc_type = info["type"]
            s_norm = normalize_missing_series(df_result[col])

            if enc_type == "one_hot":
                categories = info["categories"]
                s_str = s_norm.astype(str).map(canonicalize_category_str)
                s_is_valid = s_norm.notna()
                
                for cat in categories:
                    dummy_name = f"{col}_{cat}"
                    df_result[dummy_name] = ((s_str == cat) & s_is_valid).astype(int)
                # Drop original column after one-hot encoding
                df_result = df_result.drop(columns=[col])

            elif enc_type == "ordinal":
                cat_map = info["mapping"]
                s_str = s_norm.astype(str).map(canonicalize_category_str)
                # Map unseen/missing categories to -1 safely
                df_result[col] = s_str.map(cat_map).fillna(-1).astype(int)

            elif enc_type == "frequency":
                freq_map = info["mapping"]
                s_str = s_norm.astype(str).map(canonicalize_category_str)
                # Map unseen/missing categories to 0.0 safely
                df_result[col] = s_str.map(freq_map).fillna(0.0).astype(float)

        return df_result

