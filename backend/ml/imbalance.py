from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel

class ClassImbalanceReport(BaseModel):
    is_imbalanced: bool
    imbalance_ratio: float
    majority_class: str
    minority_class: str
    class_counts: Dict[str, int]
    class_percentages: Dict[str, float]
    recommendation: str

def analyze_target_imbalance(
    y_train: pd.Series,
    y_val: Optional[pd.Series] = None,
    y_test: Optional[pd.Series] = None
) -> Dict[str, Any]:
    """Measures target distribution across train, validation, and test splits and detects class imbalance."""
    def get_dist(s: pd.Series) -> Dict[str, Any]:
        vc = s.value_counts().to_dict()
        counts_clean = {str(k): int(v) for k, v in vc.items()}
        total = len(s)
        percentages = {str(k): round(int(v) / total, 4) for k, v in vc.items()} if total > 0 else {}
        return {"counts": counts_clean, "percentages": percentages}

    dist_report = {
        "train": get_dist(y_train)
    }
    if y_val is not None:
        dist_report["val"] = get_dist(y_val)
    if y_test is not None:
        dist_report["test"] = get_dist(y_test)

    # Detect Imbalance on Train set
    imbalance_details = None
    vc = y_train.value_counts()
    if len(vc) >= 2 and pd.api.types.is_object_dtype(y_train) or pd.api.types.is_integer_dtype(y_train) or pd.api.types.is_bool_dtype(y_train):
        max_count = vc.iloc[0]
        min_count = vc.iloc[-1]
        imb_ratio = round(max_count / min_count, 2) if min_count > 0 else 999.0
        
        is_imb = imb_ratio >= 3.0
        imbalance_details = ClassImbalanceReport(
            is_imbalanced=is_imb,
            imbalance_ratio=imb_ratio,
            majority_class=str(vc.index[0]),
            minority_class=str(vc.index[-1]),
            class_counts={str(k): int(v) for k, v in vc.items()},
            class_percentages={str(k): round(int(v) / len(y_train), 4) for k, v in vc.items()},
            recommendation="Significant class imbalance detected (ratio >= 3:1). Consider stratification or model-level class weighting. Note: Any balancing must occur exclusively on training data." if is_imb else "Class distribution is reasonably balanced."
        ).model_dump()

    return {
        "target_distributions": dist_report,
        "class_imbalance": imbalance_details
    }
