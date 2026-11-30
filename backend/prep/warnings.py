import uuid
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from backend.prep.models import PreparationWarning
from backend.profiling.schema_detector import classify_dataset_schema

def reconcile_preparation_warnings(
    warnings: List[PreparationWarning],
    skewness_decisions: Optional[List[Dict[str, Any]]] = None,
    df: Optional[pd.DataFrame] = None
) -> List[PreparationWarning]:
    """
    Reconciles preparation warnings against skewness_decisions and dataset properties.
    Removes EXTREME_SKEW / HEAVY_SKEWNESS warnings for columns that have:
    - Successful transformation with residual_skew_above_threshold == False.
    - Explicit exemption as binary, ordinal, constant, or otherwise valid.
    - Generated/transformed status (e.g. col_yeo_johnson, col_was_missing).
    Only retains skew warnings for columns where residual skew remains unresolved without valid exemption.
    """
    if not warnings:
        return []

    resolved_or_exempt_cols = set()
    unresolved_skew_cols = set()
    generated_transformed_cols = set()

    if skewness_decisions:
        for d in skewness_decisions:
            if not isinstance(d, dict):
                continue
            col = str(d.get("column", ""))
            trans_col = d.get("transformed_column")
            if trans_col:
                generated_transformed_cols.add(str(trans_col))
            
            method = d.get("method")
            trans_applied = d.get("transformation_applied") is True
            residual_above = d.get("residual_skew_above_threshold") is True

            if method == "exempt" or (trans_applied and not residual_above) or (not trans_applied and not residual_above):
                resolved_or_exempt_cols.add(col)
            elif residual_above or method == "rejected_all":
                unresolved_skew_cols.add(col)

    # Detect generated / indicator suffix patterns
    if df is not None:
        for col in df.columns:
            col_str = str(col)
            if (
                col_str.endswith("_was_missing") or
                col_str.endswith("_log1p") or
                col_str.endswith("_yeo_johnson") or
                col_str.endswith("_sqrt") or
                col_str.endswith("_reflect_log1p") or
                col_str.endswith("_box_cox") or
                "_log1p_" in col_str or
                "_yeo_johnson_" in col_str or
                "_sqrt_" in col_str or
                "_reflect_log1p_" in col_str
            ):
                generated_transformed_cols.add(col_str)

            # Check if dataframe series is constant
            try:
                s_clean = pd.to_numeric(df[col_str], errors="coerce").dropna()
                if len(s_clean) > 0 and s_clean.std() == 0:
                    resolved_or_exempt_cols.add(col_str)
            except Exception:
                pass

    reconciled: List[PreparationWarning] = []
    for w in warnings:
        cat = getattr(w, "category", "") or ""
        if isinstance(w, dict):
            cat = w.get("category", w.get("warning_type", ""))
            affected = w.get("affected_columns", [w.get("column")])
        else:
            cat = getattr(w, "category", "") or ""
            affected = getattr(w, "affected_columns", []) or []

        if cat in ["EXTREME_SKEW", "HEAVY_SKEWNESS"]:
            is_resolved = any(c in resolved_or_exempt_cols for c in affected if c)
            is_generated = any(c in generated_transformed_cols for c in affected if c)
            is_unresolved = any(c in unresolved_skew_cols for c in affected if c)

            if is_generated or is_resolved:
                continue  # Suppress warning
            if unresolved_skew_cols and not is_unresolved:
                # If we have skew decisions and this col is not in unresolved list, suppress
                continue
            
            reconciled.append(w)
        else:
            reconciled.append(w)

    return reconciled


def generate_preparation_warnings(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    schema_info: Optional[Dict[str, Any]] = None,
    skewness_decisions: Optional[List[Dict[str, Any]]] = None,
    input_quality_snapshot: Optional[Dict[str, Any]] = None
) -> List[PreparationWarning]:
    """
    Generates deterministic, evidence-backed preparation warnings.
    Suppresses mathematical inappropriateness (e.g. log/Box-Cox warnings on binary/one-hot/ordinal features,
    or features already successfully transformed or exempted).
    """
    warnings: List[PreparationWarning] = []
    n_rows = len(df)
    if schema_info is None:
        schema_info = classify_dataset_schema(df)
    classifications = schema_info.get("column_classifications", {})

    resolved_or_exempt_cols = set()
    generated_transformed_cols = set()
    if skewness_decisions:
        for d in skewness_decisions:
            if isinstance(d, dict):
                col = str(d.get("column", ""))
                trans_col = d.get("transformed_column")
                if trans_col:
                    generated_transformed_cols.add(str(trans_col))
                if d.get("method") == "exempt" or (d.get("residual_skew_above_threshold") is False):
                    resolved_or_exempt_cols.add(col)

    def add_warn(cat: str, sev: str, msg: str, cols: List[str], ev: Dict[str, Any], rec: str):
        warnings.append(PreparationWarning(
            warning_id=f"warn_{uuid.uuid4().hex[:8]}",
            category=cat,
            severity=sev.upper(),
            message=msg,
            affected_columns=cols,
            evidence=ev,
            recommendation=rec
        ))

    # 1. Small Sample Size
    if n_rows < 30:
        add_warn(
            cat="SMALL_SAMPLE",
            sev="HIGH",
            msg=f"Dataset contains a small sample size (N = {n_rows} < 30). Statistical estimations may be volatile.",
            cols=[],
            ev={"row_count": n_rows},
            rec="Collect more observations if possible or use robust validation strategies."
        )

    # 2. Missingness Warning
    col_counts = (input_quality_snapshot.get("col_missing_counts") or {}) if input_quality_snapshot else {}
    col_pcts = (input_quality_snapshot.get("col_missing_percentages") or {}) if input_quality_snapshot else {}

    for col in df.columns:
        col_str = str(col)
        if col_str.endswith("_was_missing"):
            continue
        if col_str in col_counts and col_str in col_pcts:
            null_cnt = col_counts[col_str]
            null_pct = col_pcts[col_str]
        else:
            null_cnt = int(df[col_str].isna().sum())
            null_pct = (null_cnt / n_rows * 100.0) if n_rows > 0 else 0.0

        if null_pct > 20.0:
            add_warn(
                cat="HIGH_MISSINGNESS",
                sev="MEDIUM" if null_pct <= 50.0 else "HIGH",
                msg=f"Column '{col_str}' exhibits high missingness ({null_pct:.2f}%).",
                cols=[col_str],
                ev={"column": col_str, "missing_count": null_cnt, "missing_pct": round(null_pct, 2)},
                rec="Ensure an imputation strategy is configured or evaluate feature exclusion."
            )

    # 3. Extreme Skewness (Applies exclusively to genuine continuous numerical features)
    for col in df.columns:
        col_str = str(col)
        if col_str == target_column:
            continue

        # Skip generated/transformed/indicator columns
        if (
            col_str in generated_transformed_cols or
            col_str.endswith("_was_missing") or
            col_str.endswith("_log1p") or
            col_str.endswith("_yeo_johnson") or
            col_str.endswith("_sqrt") or
            col_str.endswith("_reflect_log1p") or
            col_str.endswith("_box_cox") or
            "_log1p_" in col_str or
            "_yeo_johnson_" in col_str or
            "_sqrt_" in col_str or
            "_reflect_log1p_" in col_str
        ):
            continue

        # Skip columns already resolved or exempt
        if col_str in resolved_or_exempt_cols:
            continue

        cls = classifications.get(col_str, {})
        f_role = cls.get("semantic_role", cls.get("feature_role", cls.get("primary_type")))

        # Exclude binary, boolean, one-hot, indicator, constant, identifier, and datetime columns
        if (
            cls.get("binary_status") or
            cls.get("boolean_status") or
            cls.get("identifier_status") or
            cls.get("constant_status") or
            f_role in ["boolean", "binary", "identifier", "group_id", "datetime", "constant", "categorical", "high_cardinality_categorical", "text"]
        ):
            continue

        s_clean = pd.to_numeric(df[col_str], errors="coerce").dropna()
        if len(s_clean) >= 5 and s_clean.nunique() >= 2:
            skew_val = float(s_clean.skew())
            if abs(skew_val) > 2.0:
                add_warn(
                    cat="EXTREME_SKEW",
                    sev="MEDIUM",
                    msg=f"Numerical feature '{col_str}' is heavily skewed (skewness = {skew_val:.2f}).",
                    cols=[col_str],
                    ev={"column": col_str, "skewness": round(skew_val, 2)},
                    rec="Consider log or Box-Cox transformation before linear modeling."
                )

    # 4. Class Imbalance (if target is categorical/classification)
    if target_column and target_column in df.columns:
        y_clean = df[target_column].dropna()
        if not pd.api.types.is_numeric_dtype(y_clean) or y_clean.nunique() <= 10:
            vc = y_clean.value_counts()
            if len(vc) > 1:
                ratio = float(vc.max() / vc.min())
                if ratio > 4.0:
                    add_warn(
                        cat="CLASS_IMBALANCE",
                        sev="HIGH",
                        msg=f"Target column '{target_column}' displays class imbalance (ratio = {ratio:.2f}:1).",
                        cols=[target_column],
                        ev={"target_column": target_column, "imbalance_ratio": round(ratio, 2)},
                        rec="Consider stratified splitting or cost-sensitive evaluation metrics."
                    )

    return reconcile_preparation_warnings(warnings, skewness_decisions, df)


def generate_pre_pipeline_warnings(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    schema_info: Optional[Dict[str, Any]] = None,
    skewness_decisions: Optional[List[Dict[str, Any]]] = None,
    input_quality_snapshot: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Backwards-compatible alias returning list of warning dicts."""
    warn_objs = generate_preparation_warnings(df, target_column, schema_info, skewness_decisions, input_quality_snapshot)
    res = []
    for w in warn_objs:
        d = w.model_dump() if hasattr(w, "model_dump") else dict(w)
        d["warning_type"] = d.get("category")
        d["column"] = d.get("affected_columns", [None])[0] if d.get("affected_columns") else None
        res.append(d)
    return res

