from typing import Dict, Any, Optional
import pandas as pd
from backend.ml.leakage import detect_target_leakage

def check_leakage_gate(
    df: pd.DataFrame,
    target_column: Optional[str]
) -> Dict[str, Any]:
    """
    Executes Phase 3 target leakage detector on feature-target dataset.
    Returns leakage status (PASS | BLOCKED | NOT_APPLICABLE) and detailed findings.
    """
    if not target_column or target_column not in df.columns:
        return {
            "leakage_status": "NOT_APPLICABLE",
            "has_leakage": False,
            "blocked": False,
            "leakage_details": {}
        }

    leakage_res = detect_target_leakage(df, target_column)
    has_leak = leakage_res.get("has_leakage", False)
    flagged_features = leakage_res.get("flagged_features", [])

    if has_leak:
        return {
            "leakage_status": "BLOCKED",
            "has_leakage": True,
            "blocked": True,
            "reason": f"Critical target leakage detected in feature(s): {flagged_features}.",
            "affected_columns": flagged_features,
            "recommendation": "Exclude flagged leaky features from preparation config before proceeding.",
            "leakage_details": leakage_res
        }

    return {
        "leakage_status": "PASS",
        "has_leakage": False,
        "blocked": False,
        "affected_columns": [],
        "leakage_details": leakage_res
    }
