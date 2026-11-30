from typing import Tuple
from backend.rules.models import RiskLevel

def get_operation_risk(operation: str, context: dict = None) -> Tuple[RiskLevel, bool]:
    """Returns (RiskLevel, requires_approval) for a given operation and context."""
    context = context or {}
    
    if operation == "trim_whitespace":
        return RiskLevel.SAFE, False
        
    if operation == "remove_exact_duplicates":
        return RiskLevel.SAFE, False
        
    if operation in ["median_imputation", "mean_imputation", "mode_imputation", "constant_imputation"]:
        missing_rate = context.get("missing_rate", 0.0)
        is_identifier = context.get("is_identifier", False)
        
        if is_identifier:
            return RiskLevel.HIGH_RISK, True
            
        if missing_rate <= 0.10:
            return RiskLevel.SAFE, False
        elif missing_rate <= 0.50:
            return RiskLevel.REVIEW, True
        else:
            return RiskLevel.HIGH_RISK, True

    if operation == "flag_duplicate_keys":
        return RiskLevel.REVIEW, True
        
    if operation == "flag_outliers":
        return RiskLevel.REVIEW, True
        
    if operation == "drop_column":
        return RiskLevel.HIGH_RISK, True
        
    if operation in ["drop_rows_invalid", "clip_outliers", "delete_duplicate_keys"]:
        return RiskLevel.HIGH_RISK, True
        
    return RiskLevel.REVIEW, True
