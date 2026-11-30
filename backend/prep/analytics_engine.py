from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import uuid
from scipy.stats import yeojohnson, boxcox

from backend.prep.config import PreparationConfig, AnalyticsReadyQualityPolicy
from backend.prep.models import ReadinessStatus, PreparationWarning
from backend.prep.feature_selection import resolve_and_validate_features
from backend.prep.leakage_gate import check_leakage_gate
from backend.prep.warnings import reconcile_preparation_warnings
from backend.profiling.schema_detector import classify_column

from backend.quality.missing import normalize_missing_values

def process_analytics_ready_dataset(
    df: pd.DataFrame,
    config: PreparationConfig
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], List[PreparationWarning], bool]:
    """
    Executes ANALYTICS_READY preparation workflow enforcing the Mandatory Quality Contract.
    
    Mandatory Execution Order:
    1. Load source dataset & Normalize missing-value tokens.
    2. Detect and correct numeric-shaped object columns (FIX 1).
    3. Infer semantic/dtype classification.
    4. Apply missing-value remediation.
    5. Compute post-imputation distribution statistics & Resolve excessive skewness (FIX 2).
    6. Preserve original and transformed features.
    7. Run final schema, completeness, distribution, and quality checks.
    8. Return Analytics Ready dataset or structured failure report.
    """
    warnings: List[PreparationWarning] = []
    
    # -------------------------------------------------------------------------
    # 1. LOAD AND NORMALIZE MISSING VALUES
    # -------------------------------------------------------------------------
    df_norm = normalize_missing_values(df)

    # -------------------------------------------------------------------------
    # 2. PRE-VALIDATION & FEATURE SELECTION GATE
    # -------------------------------------------------------------------------
    if df_norm.empty:
        warnings.append(PreparationWarning(
            warning_id=f"warn_{uuid.uuid4().hex[:8]}",
            category="STRUCTURAL_FAIL",
            severity="CRITICAL",
            message="Source dataset is empty.",
            affected_columns=[],
            evidence={},
            recommendation="Provide a non-empty dataset."
        ))
        return {}, {
            "mode": "ANALYTICS_READY",
            "pre_validation_status": "INVALID",
            "failure_reasons": ["Source dataset is empty."]
        }, warnings, True

    # Target Protection & Leakage Check
    target_col = config.target_column
    if target_col and target_col in df_norm.columns:
        leakage_info = check_leakage_gate(df_norm, target_col)
        if leakage_info.get("blocked", False):
            warnings.append(PreparationWarning(
                warning_id=f"warn_{uuid.uuid4().hex[:8]}",
                category="TARGET_LEAKAGE",
                severity="CRITICAL",
                message=f"Target leakage detected in column(s) {leakage_info.get('leakage_details', {}).get('leaking_columns', [])}.",
                affected_columns=leakage_info.get("leakage_details", {}).get("leaking_columns", []),
                evidence=leakage_info,
                recommendation="Remove target-leaking columns from source dataset."
            ))
            return {}, {
                "mode": "ANALYTICS_READY",
                "pre_validation_status": "BLOCKED",
                "leakage_info": leakage_info,
                "failure_reasons": ["Target leakage detected."]
            }, warnings, True

    # Feature Resolution
    features, excluded = resolve_and_validate_features(
        df_norm,
        target_column=config.target_column,
        feature_columns=config.feature_columns,
        excluded_columns=config.excluded_columns
    )

    keep_cols = list(features)
    if target_col and target_col in df_norm.columns and target_col not in keep_cols:
        keep_cols.append(target_col)

    df_work = df_norm[keep_cols].copy()
    initial_total_cells = int(df_work.size)
    initial_missing_cells = int(df_work.isna().sum().sum())
    initial_completeness = float((initial_total_cells - initial_missing_cells) / initial_total_cells) if initial_total_cells > 0 else 1.0

    # Policy Retrieval
    policy = config.analytics_ready_policy or AnalyticsReadyQualityPolicy()
    
    imputation_decisions = []
    dtype_correction_events = []
    skewness_decisions = []
    exclusion_details = []
    distribution_health = []
    failure_reports = []
    
    df_out = df_work.copy()
    review_required = False
    review_reasons = []

    # -------------------------------------------------------------------------
    # 3. FIX 1 — NUMERIC TYPE COERCION BEFORE IMPUTATION (100% Object/String cols)
    # -------------------------------------------------------------------------
    for col in list(df_out.columns):
        if col == target_col:
            continue

        orig_dtype = df_out[col].dtype
        is_obj_or_str = (
            pd.api.types.is_object_dtype(df_out[col])
            or isinstance(df_out[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(df_out[col])
        )

        if is_obj_or_str:
            non_null_s = df_out[col].dropna()
            total_non_null = len(non_null_s)
            if total_non_null > 0:
                coerced_non_null = pd.to_numeric(non_null_s, errors="coerce")
                succ_coerced_count = int(coerced_non_null.notna().sum())
                coercion_rate = float(succ_coerced_count / total_non_null)

                if coercion_rate >= 0.95:
                    coerced_full = pd.to_numeric(df_out[col], errors="coerce")
                    has_na = coerced_full.isna().any()
                    has_decimals = (coerced_full.dropna() % 1 != 0).any()

                    if has_na or has_decimals:
                        df_out[col] = coerced_full.astype(float)
                    else:
                        df_out[col] = coerced_full.astype(int)

                    dtype_event = {
                        "event": "dtype_correction",
                        "column": str(col),
                        "original_dtype": str(orig_dtype),
                        "corrected_dtype": str(df_out[col].dtype),
                        "coercion_success_rate": round(coercion_rate, 4),
                        "reason": "Numeric coercion threshold >= 95%"
                    }
                    dtype_correction_events.append(dtype_event)

    # -------------------------------------------------------------------------
    # 4. INFER SEMANTIC / DTYPE CLASSIFICATION & MISSING-VALUE REMEDIATION
    # -------------------------------------------------------------------------
    for col in list(df_out.columns):
        if col == target_col and target_col in df_out.columns:
            t_missing = int(df_out[col].isna().sum())
            if t_missing > 0:
                review_required = True
                review_reasons.append(f"Target column '{col}' contains {t_missing} missing labels. Label fabrication forbidden.")
            continue

        missing_count = int(df_out[col].isna().sum())
        col_len = len(df_out)
        missingness_pct = float(round((missing_count / col_len) * 100.0, 2)) if col_len > 0 else 0.0

        sem_info = classify_column(df_out[col], str(col))
        sem_role = sem_info.get("semantic_type", "UNKNOWN") if isinstance(sem_info, dict) else str(sem_info)
        is_numeric = pd.api.types.is_numeric_dtype(df_out[col])
        is_datetime = pd.api.types.is_datetime64_any_dtype(df_out[col]) or sem_role == "DATETIME"
        is_identifier = sem_role == "IDENTIFIER" or "id" in str(col).lower() or "key" in str(col).lower() or "uuid" in str(col).lower()

        if missing_count > 0:
            if is_identifier:
                review_required = True
                review_reasons.append(f"Identifier column '{col}' contains {missing_count} missing values. Fabrication forbidden.")
                failure_reports.append({
                    "column": str(col),
                    "issue_type": "missingness",
                    "observed_value": f"{missing_count} missing cells",
                    "expected_condition": "0 missing cells for identifier columns",
                    "remediation_attempted": False,
                    "remediation_result": "Skipped (Identifier fabrication forbidden)",
                    "blocking": True,
                    "reason": f"Identifier column '{col}' missing values cannot be fabricated."
                })
                continue

            indicator_col = None
            if missingness_pct >= 15.0 and not is_identifier and col != target_col:
                indicator_col = f"{col}_was_missing"
                if indicator_col not in df_out.columns:
                    df_out[indicator_col] = df_out[col].isna().astype(int)

            if is_numeric:
                col_skew = float(df_out[col].skew()) if len(df_out[col].dropna()) > 2 else 0.0
                med_val = df_out[col].median()
                if pd.isna(med_val):
                    med_val = 0.0

                df_out[col] = df_out[col].fillna(med_val)
                imputation_decisions.append({
                    "column": str(col),
                    "original_missing_count": missing_count,
                    "original_missing_percentage": missingness_pct,
                    "detected_semantic_type": sem_role,
                    "selected_imputation_method": "median_with_indicator" if indicator_col else "median",
                    "number_of_values_filled": missing_count,
                    "was_missing_indicator_created": indicator_col is not None,
                    "indicator_column_name": indicator_col,
                    "rationale": f"Median imputation applied (skewness={col_skew:.2f}).",
                    "strategy": "median_with_indicator" if indicator_col else "median",
                    "missing_count": missing_count,
                    "missingness_percentage": missingness_pct,
                    "skewness": col_skew,
                    "indicator_added": indicator_col
                })
                if missingness_pct >= 20.0:
                    warnings.append(PreparationWarning(
                        warning_id=f"warn_{uuid.uuid4().hex[:8]}",
                        category="HIGH_MISSINGNESS",
                        severity="MEDIUM",
                        message=f"Column '{col}' has high missingness ({missingness_pct}%). Resolved with median imputation and indicator '{indicator_col}'.",
                        affected_columns=[str(col)],
                        evidence={"missingness_percentage": missingness_pct, "missing_count": missing_count},
                        recommendation="Review indicator column in downstream modeling."
                    ))

            elif is_datetime:
                df_out[col] = df_out[col].ffill().bfill()
                remaining_dt = int(df_out[col].isna().sum())
                if remaining_dt > 0:
                    review_required = True
                    review_reasons.append(f"Datetime column '{col}' could not be completely repaired with forward/backward fill.")
                else:
                    imputation_decisions.append({
                        "column": str(col),
                        "original_missing_count": missing_count,
                        "original_missing_percentage": missingness_pct,
                        "detected_semantic_type": sem_role,
                        "selected_imputation_method": "forward_fill",
                        "number_of_values_filled": missing_count,
                        "was_missing_indicator_created": False,
                        "indicator_column_name": None,
                        "rationale": "Forward-fill/backward-fill applied for datetime column.",
                        "strategy": "forward_fill",
                        "missing_count": missing_count,
                        "missingness_percentage": missingness_pct,
                        "indicator_added": None
                    })

            else:  # Categorical / String / Object
                mode_s = df_out[col].dropna().mode()
                fill_val = mode_s.iloc[0] if not mode_s.empty else "Missing"
                df_out[col] = df_out[col].fillna(fill_val)
                imputation_decisions.append({
                    "column": str(col),
                    "original_missing_count": missing_count,
                    "original_missing_percentage": missingness_pct,
                    "detected_semantic_type": sem_role,
                    "selected_imputation_method": "mode_or_missing",
                    "number_of_values_filled": missing_count,
                    "was_missing_indicator_created": indicator_col is not None,
                    "indicator_column_name": indicator_col,
                    "rationale": f"Categorical imputation using '{fill_val}'.",
                    "strategy": "mode_or_missing",
                    "missing_count": missing_count,
                    "missingness_percentage": missingness_pct,
                    "indicator_added": indicator_col
                })

    # -------------------------------------------------------------------------
    # 5. FIX 3 — SKEW-DIRECTION-AWARE TRANSFORM + OUTCOME-VERIFIED REMEDIATION
    # -------------------------------------------------------------------------
    numeric_cols = [c for c in df_out.select_dtypes(include=[np.number]).columns if str(c) != target_col and not str(c).endswith("_was_missing")]

    for col in numeric_cols:
        col_series = df_out[col].dropna()
        if len(col_series) <= 2:
            continue

        n_unique = int(col_series.nunique())
        skew_before = float(col_series.skew())
        abs_skew_before = abs(skew_before)
        is_heavy_skew = abs_skew_before > 2.0

        # Check exemptions: binary (<=2), small discrete ordinal (<=10), constant (<=1)
        is_exempt = n_unique <= 10 or col_series.std() == 0.0

        if not is_heavy_skew:
            distribution_health.append({
                "column": str(col),
                "skewness": round(skew_before, 4),
                "is_heavy_skew": False,
                "mean": float(round(col_series.mean(), 4)),
                "std": float(round(col_series.std(), 4)) if len(col_series) > 1 else 0.0
            })
            skewness_decisions.append({
                "column": str(col),
                "transformed_column": None,
                "method": "none",
                "all_methods_tried": [],
                "best_achievable_skew": round(skew_before, 4),
                "skew_before": round(skew_before, 4),
                "skew_after": round(skew_before, 4),
                "transformation_applied": False,
                "residual_skew_above_threshold": False,
                "reason": "Skewness is within threshold (|skew| <= 2.0)."
            })
        elif is_heavy_skew and is_exempt:
            distribution_health.append({
                "column": str(col),
                "skewness": round(skew_before, 4),
                "is_heavy_skew": True,
                "mean": float(round(col_series.mean(), 4)),
                "std": float(round(col_series.std(), 4)) if len(col_series) > 1 else 0.0
            })
            exemption_reason = "Binary column" if n_unique <= 2 else ("Constant column" if n_unique <= 1 else "Discrete ordinal column")
            skewness_decisions.append({
                "column": str(col),
                "transformed_column": None,
                "method": "exempt",
                "all_methods_tried": [],
                "best_achievable_skew": round(skew_before, 4),
                "skew_before": round(skew_before, 4),
                "skew_after": round(skew_before, 4),
                "transformation_applied": False,
                "residual_skew_above_threshold": False,
                "reason": f"Column exempt from skew transformation: {exemption_reason} (unique values = {n_unique})."
            })
        else: # abs(skew_before) > 2.0 and not exempt -> Direction-aware candidate testing
            min_val = float(col_series.min())
            candidates = []
            
            # Prefer Yeo-Johnson as primary general default
            candidates.append("yeo_johnson")

            if skew_before > 0: # Right-skewed
                if min_val >= 0:
                    candidates.append("log1p")
                    candidates.append("sqrt")
            else: # Left-skewed
                candidates.append("reflect_log1p")

            best_candidate = None
            best_skew_after = abs_skew_before
            all_methods_tried = []

            for method in candidates:
                all_methods_tried.append(method)
                t_vals = None
                try:
                    if method == "yeo_johnson":
                        yj_res, _ = yeojohnson(df_out[col].values)
                        t_vals = yj_res
                    elif method == "log1p" and min_val >= 0:
                        t_vals = np.log1p(df_out[col].values)
                    elif method == "sqrt" and min_val >= 0:
                        t_vals = np.sqrt(df_out[col].values)
                    elif method == "reflect_log1p":
                        max_val = float(col_series.max())
                        t_vals = np.log1p(max_val + 1.0 - df_out[col].values)
                except Exception:
                    continue

                if t_vals is not None:
                    cand_skew = float(pd.Series(t_vals).skew())
                    cand_abs_skew = abs(cand_skew)

                    # VERIFY BEFORE ACCEPTING: Must strictly improve skewness
                    if cand_abs_skew < abs_skew_before:
                        if cand_abs_skew < best_skew_after:
                            best_skew_after = cand_abs_skew
                            best_candidate = (method, cand_skew, t_vals)
                            if cand_abs_skew < 2.0:
                                break

            if best_candidate is not None:
                sel_method, sel_skew_after, sel_t_vals = best_candidate
                base_feature_name = f"{col}_{sel_method}"
                gen_col_name = base_feature_name
                counter = 1
                while gen_col_name in df_out.columns:
                    gen_col_name = f"{base_feature_name}_{counter}"
                    counter += 1

                df_out[gen_col_name] = sel_t_vals
                residual_above = abs(sel_skew_after) > 2.0

                distribution_health.append({
                    "column": str(col),
                    "transformed_column": gen_col_name,
                    "skewness_before": round(skew_before, 4),
                    "skewness_after": round(sel_skew_after, 4),
                    "is_heavy_skew": residual_above,
                    "mean": float(round(pd.Series(sel_t_vals).mean(), 4)),
                    "std": float(round(pd.Series(sel_t_vals).std(), 4))
                })

                skewness_decisions.append({
                    "column": str(col),
                    "transformed_column": gen_col_name,
                    "method": sel_method,
                    "all_methods_tried": all_methods_tried,
                    "best_achievable_skew": round(sel_skew_after, 4),
                    "skew_before": round(skew_before, 4),
                    "skew_after": round(sel_skew_after, 4),
                    "transformation_applied": True,
                    "residual_skew_above_threshold": residual_above,
                    "reason": f"Heavy skewness ({skew_before:.2f}) remediated using {sel_method} (skew after = {sel_skew_after:.2f})."
                })

                if residual_above:
                    review_required = True
                    review_reasons.append(f"Column '{col}' residual skewness ({sel_skew_after:.2f}) remains above threshold (2.0) after best-effort remediation ({all_methods_tried}).")
                    failure_reports.append({
                        "column": str(col),
                        "issue_type": "skewness",
                        "observed_value": f"residual skewness = {sel_skew_after:.2f}",
                        "expected_condition": "|skewness| < 2.0",
                        "remediation_attempted": True,
                        "remediation_result": f"Best effort transform '{sel_method}' selected (tried {all_methods_tried})",
                        "blocking": True,
                        "reason": f"Column '{col}' residual skewness ({sel_skew_after:.2f}) exceeds threshold (2.0)."
                    })
            else:
                # All candidate transforms made skewness equal or worse!
                review_required = True
                review_reasons.append(f"Column '{col}' heavy skewness ({skew_before:.2f}) could not be reduced by candidate transforms ({all_methods_tried}). Original column retained.")
                skewness_decisions.append({
                    "column": str(col),
                    "transformed_column": None,
                    "method": "rejected_all",
                    "all_methods_tried": all_methods_tried,
                    "best_achievable_skew": round(skew_before, 4),
                    "skew_before": round(skew_before, 4),
                    "skew_after": round(skew_before, 4),
                    "transformation_applied": False,
                    "residual_skew_above_threshold": True,
                    "reason": f"All candidate transforms ({all_methods_tried}) worsened skewness. Retained original feature."
                })
                failure_reports.append({
                    "column": str(col),
                    "issue_type": "skewness",
                    "observed_value": f"skewness = {skew_before:.2f}",
                    "expected_condition": "|skewness| < 2.0",
                    "remediation_attempted": True,
                    "remediation_result": f"All candidate transforms ({all_methods_tried}) rejected as regressions",
                    "blocking": True,
                    "reason": f"Column '{col}' heavy skewness ({skew_before:.2f}) could not be remediated."
                })

    # -------------------------------------------------------------------------
    # 6. FINAL COMPLETENESS & QUALITY CHECK EVALUATION
    # -------------------------------------------------------------------------
    final_total_cells = int(df_out.size)
    final_missing_cells = int(df_out.isna().sum().sum())
    final_completeness = float((final_total_cells - final_missing_cells) / final_total_cells) if final_total_cells > 0 else 1.0
    col_missing_counts = {str(k): int(v) for k, v in df_out.isna().sum().items()}
    col_missing_percentages = {str(k): float(round(v * 100.0, 2)) for k, v in df_out.isna().mean().items()}
    cols_with_missing = {k: v for k, v in col_missing_counts.items() if v > 0}

    # Verify no numeric-shaped object column remains uncoerced
    for col in df_out.select_dtypes(include=['object', 'string']).columns:
        if col == target_col:
            continue
        non_null_s = df_out[col].dropna()
        if len(non_null_s) > 0:
            coerced_non_null = pd.to_numeric(non_null_s, errors="coerce")
            rate = float(coerced_non_null.notna().sum() / len(non_null_s))
            if rate >= 0.95:
                review_required = True
                review_reasons.append(f"Numeric-shaped object column '{col}' remained unconverted (coercion success rate = {rate*100:.1f}%).")
                failure_reports.append({
                    "column": str(col),
                    "issue_type": "dtype",
                    "observed_value": f"object dtype with {rate*100:.1f}% numeric values",
                    "expected_condition": "Coerced to numeric dtype (float/int)",
                    "remediation_attempted": True,
                    "remediation_result": "Failed dtype coercion pass",
                    "blocking": True,
                    "reason": f"Column '{col}' is numeric-shaped but remains object dtype."
                })

    if final_missing_cells > 0:
        review_required = True
        if f"Unresolved missing values remain ({final_missing_cells} cells) after automatic remediation pass." not in review_reasons:
            review_reasons.append(f"Unresolved missing values remain ({final_missing_cells} cells) after automatic remediation pass.")

    quality_summary = {
        "initial_missing_cells": initial_missing_cells,
        "initial_completeness_rate": initial_completeness,
        "final_total_cells": final_total_cells,
        "final_missing_cells": final_missing_cells,
        "final_completeness_rate": final_completeness,
        "missing_columns_count": len(cols_with_missing),
        "columns_with_missing": cols_with_missing,
        "col_missing_percentages": col_missing_percentages,
        "col_missing_counts": col_missing_counts,
        "imputation_decisions_count": len(imputation_decisions),
        "imputation_decisions": imputation_decisions,
        "dtype_correction_events": dtype_correction_events,
        "skewness_decisions": skewness_decisions,
        "failure_reports": failure_reports,
        "exclusions_count": len(exclusion_details),
        "review_required": review_required,
        "review_reasons": review_reasons
    }

    meta = {
        "mode": "ANALYTICS_READY",
        "feature_count": len([c for c in df_out.columns if c != target_col]),
        "excluded_count": len(excluded) + len(exclusion_details),
        "target_column": target_col,
        "row_count": len(df_out),
        "source_row_count": len(df),
        "source_feature_columns": [str(c) for c in df.columns if str(c) != target_col],
        "selected_raw_feature_columns": [str(c) for c in df_work.columns if str(c) != target_col],
        "transformed_feature_columns": [str(c) for c in df_out.columns if str(c) != target_col],
        "excluded_columns": list(set(excluded + [x["column"] for x in exclusion_details])),
        "total_missing_cells": final_missing_cells,
        "overall_completeness_rate": final_completeness,
        "col_missing_percentages": col_missing_percentages,
        "quality_summary": quality_summary,
        "imputation_decisions": imputation_decisions,
        "dtype_correction_events": dtype_correction_events,
        "skewness_decisions": skewness_decisions,
        "failure_reports": failure_reports,
        "exclusion_details": exclusion_details,
        "distribution_health": distribution_health,
        "pre_validation_status": "REVIEW_REQUIRED" if (review_required or failure_reports) else "PASS"
    }

    warnings = reconcile_preparation_warnings(warnings, skewness_decisions, df_out)
    return {"prepared_dataset": df_out}, meta, warnings, False
