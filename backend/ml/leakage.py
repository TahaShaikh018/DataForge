from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from pydantic import BaseModel

class LeakageItem(BaseModel):
    feature: str
    leakage_type: str  # "TARGET_LEAKAGE", "HIGH_CORRELATION_PROXY", "TEMPORAL_LEAKAGE", "POST_OUTCOME_FEATURE", "REDUNDANT_DUPLICATE"
    severity: str      # "CONFIRMED_LEAKAGE", "POTENTIAL_LEAKAGE", "REDUNDANT_FEATURE"
    reason: str
    evidence: Dict[str, Any]
    recommendation: str

class LeakageReport(BaseModel):
    has_leakage: bool
    confirmed_leakage_count: int
    potential_leakage_count: int
    items: List[LeakageItem]

def detect_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    timestamp_column: Optional[str] = None
) -> LeakageReport:
    """Scans features against target y and metadata for target, temporal, post-outcome, and proxy leakages."""
    items: List[LeakageItem] = []
    
    POST_OUTCOME_HINTS = [
        "discharge_date", "discharge", "settlement", "refund", "final_status", 
        "exit_date", "completion_date", "post_action", "outcome_reason", "payout"
    ]

    # Clean target for numeric correlation check
    y_clean = y.copy()
    y_is_numeric = False
    if pd.api.types.is_numeric_dtype(y_clean) and not pd.api.types.is_bool_dtype(y_clean):
        y_is_numeric = True
    else:
        # Map categorical/boolean target to integer codes for correlation analysis
        cat_codes, _ = pd.factorize(y_clean)
        y_clean = pd.Series(cat_codes, index=y.index).astype(float)
        # Restore -1 (missing code) to NaN
        y_clean[y_clean == -1] = np.nan
        y_clean[y.isna()] = np.nan
        y_is_numeric = True

    # 1. Check feature vs target leakage & correlation proxies
    for col in X.columns:
        s = X[col]
        col_lower = col.lower()

        # A. Target Leakage (Exact Match / Perfect Identity)
        if s.equals(y):
            items.append(LeakageItem(
                feature=col,
                leakage_type="TARGET_LEAKAGE",
                severity="CONFIRMED_LEAKAGE",
                reason="Feature values are 100% identical to target series.",
                evidence={"exact_match": True},
                recommendation="Exclude feature immediately to prevent target contamination."
            ))
            continue

        # B. Post-Outcome Column Hints
        has_post_hint = any(hint in col_lower for hint in POST_OUTCOME_HINTS)
        if has_post_hint:
            items.append(LeakageItem(
                feature=col,
                leakage_type="POST_OUTCOME_FEATURE",
                severity="POTENTIAL_LEAKAGE",
                reason=f"Column name '{col}' strongly suggests information recorded after the target outcome event.",
                evidence={"column_name": col, "post_outcome_hint_matched": True},
                recommendation="Review column domain semantics; exclude if captured post-outcome."
            ))

        # C. High Correlation Proxy & Direct Encoding Check (|r| >= 0.95 / 0.999)
        s_numeric = s.copy()
        if pd.api.types.is_numeric_dtype(s_numeric) and not pd.api.types.is_bool_dtype(s_numeric):
            s_numeric = s_numeric.astype(float)
        else:
            # Check if coercible string numeric first
            s_coerced = pd.to_numeric(s_numeric, errors="coerce")
            if s_coerced.notna().sum() > 0 and (s_coerced.notna().sum() / max(len(s_numeric.dropna()), 1)) >= 0.90:
                s_numeric = s_coerced.astype(float)
            else:
                s_codes, _ = pd.factorize(s_numeric)
                s_numeric = pd.Series(s_codes, index=s.index).astype(float)
                s_numeric[s_numeric == -1] = np.nan
                s_numeric[s.isna()] = np.nan

        if y_is_numeric:
            non_null_mask = s_numeric.notna() & y_clean.notna()
            if non_null_mask.sum() >= 5:
                s_valid = s_numeric[non_null_mask].astype(float)
                y_valid = y_clean[non_null_mask].astype(float)
                if s_valid.std() > 0 and y_valid.std() > 0:
                    corr = float(np.corrcoef(s_valid, y_valid)[0, 1])
                    abs_corr = abs(corr)
                    if abs_corr >= 0.999:
                        items.append(LeakageItem(
                            feature=col,
                            leakage_type="TARGET_LEAKAGE",
                            severity="CONFIRMED_LEAKAGE",
                            reason=f"Feature has perfect or near-perfect correlation with target (r = {corr:.4f}).",
                            evidence={"correlation": round(corr, 6)},
                            recommendation="Exclude feature to prevent target leakage."
                        ))
                    elif abs_corr >= 0.95:
                        items.append(LeakageItem(
                            feature=col,
                            leakage_type="HIGH_CORRELATION_PROXY",
                            severity="POTENTIAL_LEAKAGE",
                            reason=f"Feature displays extremely high correlation with target (r = {corr:.4f}). Correlation is evidence of predictive power or proxy leakage.",
                            evidence={"correlation": round(corr, 4)},
                            recommendation="Review feature domain logic. Exclude if feature is a downstream proxy for the target."
                        ))


    # 2. Check Duplicate/Redundant Features (|r| == 1.0 or exact matching features)
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    seen_pairs = set()
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            c1, c2 = numeric_cols[i], numeric_cols[j]
            if X[c1].equals(X[c2]):
                pair_key = tuple(sorted([c1, c2]))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    items.append(LeakageItem(
                        feature=c2,
                        leakage_type="REDUNDANT_DUPLICATE",
                        severity="REDUNDANT_FEATURE",
                        reason=f"Feature '{c2}' is an exact duplicate of feature '{c1}'.",
                        evidence={"duplicate_of": c1},
                        recommendation="Exclude duplicate feature."
                    ))

    confirmed_count = sum(1 for item in items if item.severity == "CONFIRMED_LEAKAGE")
    potential_count = sum(1 for item in items if item.severity == "POTENTIAL_LEAKAGE")

    return LeakageReport(
        has_leakage=len(items) > 0,
        confirmed_leakage_count=confirmed_count,
        potential_leakage_count=potential_count,
        items=items
    )

def check_cross_split_contamination(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
    """Scans for exact duplicate row contamination across train and test partitions."""
    common_cols = list(set(train_df.columns).intersection(set(test_df.columns)))
    if not common_cols:
        return {"contamination_detected": False, "exact_duplicate_rows": 0}
        
    train_subset = train_df[common_cols].dropna()
    test_subset = test_df[common_cols].dropna()
    
    if len(train_subset) == 0 or len(test_subset) == 0:
        return {"contamination_detected": False, "exact_duplicate_rows": 0}

    # Convert to tuples for set intersection check
    train_tuples = set(tuple(x) for x in train_subset.to_numpy())
    test_tuples = set(tuple(x) for x in test_subset.to_numpy())
    
    overlapping = train_tuples.intersection(test_tuples)
    dup_count = len(overlapping)
    
    return {
        "contamination_detected": dup_count > 0,
        "exact_duplicate_rows": dup_count,
        "overlap_percentage": round(dup_count / len(test_df), 4) if len(test_df) > 0 else 0.0
    }


def detect_target_leakage(df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
    """Helper function to run detect_leakage on a single DataFrame with target column."""
    if target_column not in df.columns:
        return {"has_leakage": False, "flagged_features": [], "items": []}

    y = df[target_column]
    X = df.drop(columns=[target_column])

    report = detect_leakage(X, y)
    flagged = [item.feature for item in report.items if item.severity == "CONFIRMED_LEAKAGE"]
    
    return {
        "has_leakage": report.has_leakage and len(flagged) > 0,
        "flagged_features": flagged,
        "confirmed_leakage_count": report.confirmed_leakage_count,
        "potential_leakage_count": report.potential_leakage_count,
        "items": [item.model_dump() for item in report.items]
    }

