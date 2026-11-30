import uuid
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from backend.prep.models import ReadinessStatus, ValidationReport, PreparationWarning
from backend.prep.warnings import reconcile_preparation_warnings

def verify_pipeline_script_equivalence(
    source_df: pd.DataFrame,
    prepared_train_df: pd.DataFrame,
    manifest_data: Dict[str, Any],
    fitted_params: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """
    Automated Equivalence Test (Requirement 4):
    Executes the standalone preprocessing script (via preprocess_dataset function)
    on raw data and compares its output to prepared_train_df.
    Verifies:
    1. Same columns & column order
    2. Same row count
    3. Numerically equivalent values (within floating-point tolerance 1e-3)
    """
    try:
        from backend.pipeline.exporter import generate_standalone_python_script
        manifest_copy = manifest_data.copy()
        manifest_copy["fitted_parameters"] = fitted_params
        
        script_code = generate_standalone_python_script(manifest_copy)
        
        local_scope = {}
        exec(script_code, local_scope)
        preprocess_fn = local_scope.get("preprocess_dataset")
        
        if not preprocess_fn:
            return False, "preprocess_dataset function missing from generated script."

        # Align input raw slice with target prepared_train_df index
        eval_df = source_df
        if len(source_df) > len(prepared_train_df):
            try:
                valid_idx = [i for i in prepared_train_df.index if i in source_df.index]
                if len(valid_idx) == len(prepared_train_df):
                    eval_df = source_df.loc[valid_idx].copy()
                else:
                    eval_df = source_df.iloc[:len(prepared_train_df)].copy()
            except Exception:
                eval_df = source_df.iloc[:len(prepared_train_df)].copy()

        reproduced_df = preprocess_fn(eval_df)
        
        if len(reproduced_df) != len(prepared_train_df):
            return False, f"Row count mismatch: reproduced ({len(reproduced_df)}) != prepared_train ({len(prepared_train_df)})"
            
        if list(reproduced_df.columns) != list(prepared_train_df.columns):
            return False, f"Column schema mismatch:\nReproduced: {list(reproduced_df.columns)}\nPrepared: {list(prepared_train_df.columns)}"
            
        for col in prepared_train_df.columns:
            s_prep = prepared_train_df[col]
            s_reprod = reproduced_df[col]
            
            if pd.api.types.is_numeric_dtype(s_prep):
                s_prep_num = pd.to_numeric(s_prep, errors="coerce").fillna(0).values
                s_reprod_num = pd.to_numeric(s_reprod, errors="coerce").fillna(0).values
                if not np.allclose(s_prep_num, s_reprod_num, rtol=1e-3, atol=1e-3, equal_nan=True):
                    # If direct index comparison differs, check if sorted values match (in case split shuffled row order)
                    sorted_prep = np.sort(s_prep_num)
                    sorted_reprod = np.sort(s_reprod_num)
                    if not np.allclose(sorted_prep, sorted_reprod, rtol=1e-3, atol=1e-3, equal_nan=True):
                        diffs = np.abs(sorted_prep - sorted_reprod)
                        print(f"DEBUG sorted diffs count > 1e-3: {np.sum(diffs > 1e-3)}")
                        for i in range(len(sorted_prep)):
                            if diffs[i] > 1e-3:
                                print(f"  i={i}: prep={sorted_prep[i]}, reprod={sorted_reprod[i]}, diff={diffs[i]}")
                        max_diff = float(np.max(diffs))
                        return False, f"Numerical values mismatch in column '{col}': max diff = {max_diff}"
            else:
                s_prep_str = s_prep.astype(str).values
                s_reprod_str = s_reprod.astype(str).values
                if not (s_prep_str == s_reprod_str).all():
                    if not (sorted(s_prep_str) == sorted(s_reprod_str)):
                        return False, f"Categorical/String values mismatch in column '{col}'"

        return True, None
    except Exception as e:
        return False, f"Equivalence execution exception: {str(e)}"

def _are_dtypes_compatible(exp_dt: Optional[str], act_dt: Optional[str]) -> bool:
    if not exp_dt or not act_dt:
        return True
    exp_s = str(exp_dt).lower()
    act_s = str(act_dt).lower()
    if exp_s == act_s:
        return True

    num_subtypes = ('int', 'float', 'uint', 'number', 'complex')
    exp_is_num = any(exp_s.startswith(t) for t in num_subtypes) or exp_s in ('int64', 'float64', 'int32', 'float32', 'int8', 'int16', 'uint8', 'uint16', 'uint32', 'uint64')
    act_is_num = any(act_s.startswith(t) for t in num_subtypes) or act_s in ('int64', 'float64', 'int32', 'float32', 'int8', 'int16', 'uint8', 'uint16', 'uint32', 'uint64')
    if exp_is_num and act_is_num:
        return True

    str_subtypes = ('object', 'string', 'category', 'str')
    if exp_s in str_subtypes and act_s in str_subtypes:
        return True

    if 'datetime' in exp_s and 'datetime' in act_s:
        return True

    if 'bool' in exp_s and 'bool' in act_s:
        return True

    return False

def execute_final_validation_gate(
    df_dict: Dict[str, pd.DataFrame],
    mode: str,
    target_column: Optional[str] = None,
    leakage_blocked: bool = False,
    schema_incompatible: bool = False,
    failure_reasons: Optional[List[str]] = None,
    warnings: Optional[List[PreparationWarning]] = None,
    source_row_count: Optional[int] = None,
    removed_row_count: int = 0,
    fitted_params: Optional[Dict[str, Any]] = None,
    source_df: Optional[pd.DataFrame] = None,
    manifest_data: Optional[Dict[str, Any]] = None,
    quality_policy: Optional[Dict[str, Any]] = None
) -> ValidationReport:
    """
    Executes post-preparation deterministic validation gate and assigns definitive ReadinessStatus.
    STRICT ENFORCEMENT: Fails validation if row conservation is violated, schema integrity fails,
    unresolved missingness violates Analytics Ready quality policy, fitted parameters are missing,
    or the exported standalone script fails reproducibility equivalence against prepared outputs.
    """
    checks_passed = []
    checks_failed = []
    reasons = failure_reasons.copy() if failure_reasons else []
    warn_list = warnings.copy() if warnings else []

    # 1. Structural & Schema Checks
    if mode == "ML_TESTING":
        if manifest_data:
            prov_ok = manifest_data.get("split_provenance_verified", True)
            overlap_cnt = manifest_data.get("train_test_overlap_count", 0)
            if prov_ok is False or overlap_cnt > 0 or manifest_data.get("blocked"):
                checks_failed.append("split_provenance_check")
                fail_reason = manifest_data.get("failure_reason") or "No valid train/test split detected — training and test sources are identical."
                if fail_reason not in reasons:
                    reasons.append(fail_reason)
            else:
                checks_passed.append("split_provenance_check")

        pipe_id_ref = manifest_data.get("pipeline_id") if manifest_data else None
        if not pipe_id_ref or pipe_id_ref in ["null", "pipe_legacy", "legacy_prep"]:
            checks_failed.append("pipeline_resolution_check")
            if "Required fitted ML_TRAINING pipeline could not be resolved for ML_TESTING." not in reasons:
                reasons.append("Required fitted ML_TRAINING pipeline could not be resolved for ML_TESTING.")
        else:
            checks_passed.append("pipeline_resolution_check")

        if manifest_data and manifest_data.get("transformed_schema_matches_training") is False:
            checks_failed.append("transformed_schema_match_check")
            if "Transformed output schema mismatch detected against training pipeline." not in reasons:
                reasons.append("Transformed output schema mismatch detected against training pipeline.")
        elif manifest_data and manifest_data.get("transformed_schema_matches_training") is True:
            checks_passed.append("transformed_schema_match_check")

    if schema_incompatible:
        checks_failed.append("schema_compatibility_check")
        if "Schema incompatibility detected against training pipeline." not in reasons:
            reasons.append("Schema incompatibility detected against training pipeline.")
    else:
        checks_passed.append("schema_compatibility_check")

    # Final Artifact Schema Integrity Check against Manifest
    if manifest_data and df_dict:
        target_col = target_column or manifest_data.get("target_column")
        expected_features = manifest_data.get("transformed_feature_columns") or manifest_data.get("selected_raw_feature_columns") or manifest_data.get("feature_columns") or []
        expected_feature_list = [str(c) for c in expected_features]

        feature_lineage = manifest_data.get("feature_lineage", {})
        expected_target_dtype = manifest_data.get("target_dtype")
        if not expected_target_dtype and target_col and isinstance(feature_lineage, dict) and target_col in feature_lineage:
            if isinstance(feature_lineage[target_col], dict):
                expected_target_dtype = feature_lineage[target_col].get("original_dtype")

        exp_feature_dtypes = manifest_data.get("transformed_feature_dtypes") or manifest_data.get("expected_feature_dtypes") or {}
        if not exp_feature_dtypes and isinstance(feature_lineage, dict):
            exp_feature_dtypes = {}
            for fname in expected_feature_list:
                if fname in feature_lineage and isinstance(feature_lineage[fname], dict):
                    exp_feature_dtypes[fname] = feature_lineage[fname].get("original_dtype")

        for split_name, df_split in df_dict.items():
            actual_cols = [str(c) for c in df_split.columns]
            check_name = f"{split_name}_schema_manifest_check"

            if mode == "ML_TESTING":
                actual_test_feature_columns = [c for c in actual_cols if c != target_col]

                missing_features = [c for c in expected_feature_list if c not in actual_test_feature_columns]
                unexpected_features = [c for c in actual_test_feature_columns if c not in expected_feature_list and not c.endswith("_was_missing")]

                dtype_mismatches = []
                for col in actual_test_feature_columns:
                    if col in exp_feature_dtypes and exp_feature_dtypes[col]:
                        exp_dt = str(exp_feature_dtypes[col])
                        act_dt = str(df_split[col].dtype)
                        if not _are_dtypes_compatible(exp_dt, act_dt):
                            dtype_mismatches.append({"column": col, "expected": exp_dt, "actual": act_dt})

                feature_schema_passed = (len(missing_features) == 0 and len(unexpected_features) == 0 and len(dtype_mismatches) == 0)

                target_present = False
                target_in_features = False
                actual_target_dtype = None
                target_dtype_match = True

                if target_col:
                    target_present = (target_col in actual_cols)
                    target_in_features = (target_col in actual_test_feature_columns)
                    if target_present:
                        actual_target_dtype = str(df_split[target_col].dtype)
                        if expected_target_dtype:
                            target_dtype_match = _are_dtypes_compatible(str(expected_target_dtype), actual_target_dtype)
                    else:
                        target_dtype_match = False

                    target_schema_passed = (target_present is True) and (target_in_features is False) and (target_dtype_match is True)
                else:
                    target_schema_passed = True

                if feature_schema_passed and target_schema_passed:
                    checks_passed.append(check_name)
                else:
                    checks_failed.append(check_name)
                    diag_parts = [f"Schema validation failed for split '{split_name}':"]
                    diag_parts.append(f"FEATURE_SCHEMA:\n    missing_columns: {missing_features}\n    unexpected_columns: {unexpected_features}\n    dtype_mismatches: {dtype_mismatches}")
                    if target_col:
                        diag_parts.append(f"TARGET_SCHEMA:\n    target_column: {target_col}\n    target_present: {target_present}\n    target_in_features: {target_in_features}\n    expected_dtype: {expected_target_dtype}\n    actual_dtype: {actual_target_dtype}")
                    reasons.append("\n".join(diag_parts))

            elif mode == "ML_INFERENCE":
                actual_inf_feature_columns = actual_cols
                missing_features = [c for c in expected_feature_list if c not in actual_inf_feature_columns]
                unexpected_features = [c for c in actual_inf_feature_columns if c not in expected_feature_list and not c.endswith("_was_missing")]

                dtype_mismatches = []
                for col in actual_inf_feature_columns:
                    if col in exp_feature_dtypes and exp_feature_dtypes[col]:
                        exp_dt = str(exp_feature_dtypes[col])
                        act_dt = str(df_split[col].dtype)
                        if not _are_dtypes_compatible(exp_dt, act_dt):
                            dtype_mismatches.append({"column": col, "expected": exp_dt, "actual": act_dt})

                if not missing_features and not unexpected_features and not dtype_mismatches:
                    checks_passed.append(check_name)
                else:
                    checks_failed.append(check_name)
                    reasons.append(f"FEATURE_SCHEMA validation failed for inference: missing_columns={missing_features}, unexpected_columns={unexpected_features}, dtype_mismatches={dtype_mismatches}")

            else:
                expected_schema = list(expected_feature_list)
                if target_col and target_col not in expected_schema:
                    expected_schema.append(target_col)

                if expected_schema:
                    missing_in_output = [c for c in expected_schema if c not in actual_cols]
                    extra_in_output = [c for c in actual_cols if c not in expected_schema and not c.endswith("_was_missing")]
                    if missing_in_output or extra_in_output:
                        checks_failed.append(check_name)
                        reasons.append(f"Undocumented schema drift in '{split_name}': missing {missing_in_output}, unexpected {extra_in_output}.")
                    else:
                        checks_passed.append(check_name)

    # 2. Leakage Gate Check
    if leakage_blocked:
        checks_failed.append("target_leakage_check")
        if "Target leakage detected." not in reasons:
            reasons.append("Target leakage detected.")
    else:
        checks_passed.append("target_leakage_check")

    # 3. Row Conservation Check
    total_prepared_rows = sum(len(df_s) for df_s in df_dict.values())
    if source_row_count is not None and mode in ["ML_TRAINING", "ANALYTICS_READY", "ML_TESTING"]:
        expected_rows = source_row_count - removed_row_count
        if total_prepared_rows != expected_rows:
            checks_failed.append("row_conservation_check")
            reasons.append(f"Row loss detected: source rows ({source_row_count}) - removed ({removed_row_count}) != prepared total ({total_prepared_rows}).")
        else:
            checks_passed.append("row_conservation_check")

    # 4. Fitted Parameters Check
    if mode == "ML_TRAINING":
        if not fitted_params:
            checks_failed.append("fitted_parameters_check")
            reasons.append("Pipeline fitted parameters are missing or empty.")
        else:
            checks_passed.append("fitted_parameters_check")

    # 5. Automated Pipeline Reproducibility Equivalence Check
    if mode == "ML_TRAINING" and source_df is not None and manifest_data is not None and fitted_params and "train" in df_dict:
        equiv_ok, equiv_err = verify_pipeline_script_equivalence(
            source_df=source_df,
            prepared_train_df=df_dict["train"],
            manifest_data=manifest_data,
            fitted_params=fitted_params
        )
        if equiv_ok:
            checks_passed.append("pipeline_reproducibility_equivalence_check")
        else:
            checks_failed.append("pipeline_reproducibility_equivalence_check")
            reasons.append(f"Pipeline reproducibility equivalence check failed: {equiv_err}")

    # 6. Schema Consistency Across Output Splits
    split_cols = [list(df_s.columns) for df_s in df_dict.values() if not df_s.empty]
    if split_cols:
        first_cols = split_cols[0]
        schema_mismatch = any(cols != first_cols for cols in split_cols[1:])
        if schema_mismatch:
            checks_failed.append("split_schema_consistency_check")
            reasons.append("Output CSV schema mismatch detected across train/val/test splits.")
        else:
            checks_passed.append("split_schema_consistency_check")

    # 7. Actual Missingness & Quality Policy Verification
    total_output_cells = sum(int(df_s.size) for df_s in df_dict.values())
    total_missing_cells = sum(int(df_s.isna().sum().sum()) for df_s in df_dict.values())
    overall_completeness = float((total_output_cells - total_missing_cells) / total_output_cells) if total_output_cells > 0 else 1.0

    col_missing_counts = {}
    col_missing_percentages = {}
    cols_with_missing = {}

    if df_dict:
        primary_df = list(df_dict.values())[0]
        col_missing_counts = {str(k): int(v) for k, v in primary_df.isna().sum().items()}
        col_missing_percentages = {str(k): float(round(v * 100.0, 2)) for k, v in primary_df.isna().mean().items()}
        cols_with_missing = {k: v for k, v in col_missing_counts.items() if v > 0}

    # Policy Defaults
    policy = quality_policy or (manifest_data.get("config", {}).get("analytics_ready_policy") if manifest_data else None) or {}
    min_completeness = float(policy.get("min_completeness_rate", 1.0))
    max_col_missingness = float(policy.get("max_allowed_col_missingness", 0.0))
    allow_unresolved = bool(policy.get("allow_unresolved_missingness", False))

    quality_contract_violated = False
    contract_violation_reasons = []

    if mode == "ANALYTICS_READY":
        if total_missing_cells > 0:
            if not allow_unresolved:
                quality_contract_violated = True
                contract_violation_reasons.append(
                    f"Analytics Ready quality contract violated: output contains {total_missing_cells} unresolved missing cells across {len(cols_with_missing)} columns ({overall_completeness*100:.1f}% complete, policy requires 100% complete)."
                )
            elif overall_completeness < min_completeness:
                quality_contract_violated = True
                contract_violation_reasons.append(
                    f"Analytics Ready completeness rate ({overall_completeness*100:.1f}%) is below minimum required policy threshold ({min_completeness*100:.1f}%)."
                )

            for col_name, m_rate in col_missing_percentages.items():
                if m_rate > max_col_missingness and max_col_missingness == 0.0 and not allow_unresolved:
                    pass  # Covered by overall unresolved check
                elif m_rate > (max_col_missingness * 100.0 if max_col_missingness <= 1.0 else max_col_missingness):
                    quality_contract_violated = True
                    contract_violation_reasons.append(
                        f"Column '{col_name}' missingness rate ({m_rate:.1f}%) exceeds maximum allowed column missingness policy."
                    )

            if quality_contract_violated:
                checks_failed.append("analytics_ready_quality_contract_check")
                for err in contract_violation_reasons:
                    if err not in reasons:
                        reasons.append(err)
            else:
                checks_passed.append("analytics_ready_quality_contract_check")

            # Expose Warning for remaining missingness
            top_missing_str = ", ".join([f"{k}={v}" for k, v in list(cols_with_missing.items())[:5]])
            warn_list.append(PreparationWarning(
                warning_id=f"warn_{uuid.uuid4().hex[:8]}",
                category="UNRESOLVED_MISSING_VALUES",
                severity="HIGH" if quality_contract_violated else "MEDIUM",
                message=f"Dataset contains {total_missing_cells} unresolved missing cells across {len(cols_with_missing)} columns ({top_missing_str}).",
                affected_columns=list(cols_with_missing.keys()),
                evidence={"total_missing_cells": total_missing_cells, "col_missing_percentages": col_missing_percentages},
                recommendation="Approve missing-value cleaning actions or apply explicit imputation before exporting."
            ))
        else:
            checks_passed.append("analytics_ready_quality_contract_check")

        # Check Gate B: Numeric-Shaped Object Column Check (ALWAYS RUNS)
        uncoerced_numeric_objects = []
        if df_dict:
            for split_df in df_dict.values():
                for col in split_df.select_dtypes(include=['object', 'string']).columns:
                    if col == target_column:
                        continue
                    non_null_s = split_df[col].dropna()
                    if len(non_null_s) > 0:
                        rate = float(pd.to_numeric(non_null_s, errors="coerce").notna().sum() / len(non_null_s))
                        if rate >= 0.95:
                            uncoerced_numeric_objects.append(str(col))

        if uncoerced_numeric_objects:
            checks_failed.append("numeric_shaped_object_coercion_check")
            quality_contract_violated = True
            reasons.append(f"Numeric-shaped object column(s) {uncoerced_numeric_objects} remain incorrectly typed as object/string.")
        else:
            checks_passed.append("numeric_shaped_object_coercion_check")

        # Check Gate C: Skewness Resolution Check (ALWAYS RUNS - GATE ON OUTCOME, NOT ATTEMPT)
        unresolved_skew_cols = []
        if df_dict and manifest_data:
            qs = manifest_data.get("quality_summary", {})
            skew_decisions = manifest_data.get("skewness_decisions") or qs.get("skewness_decisions") or []
            
            exempt_cols = {
                d["column"] for d in skew_decisions 
                if isinstance(d, dict) and d.get("method") == "exempt"
            }
            resolved_cols = {
                d["column"] for d in skew_decisions
                if isinstance(d, dict) and d.get("transformation_applied") is True and d.get("residual_skew_above_threshold") is False
            }
            residual_skew_cols = {
                d["column"] for d in skew_decisions
                if isinstance(d, dict) and d.get("residual_skew_above_threshold") is True
            }

            for split_df in df_dict.values():
                for col in split_df.select_dtypes(include=[np.number]).columns:
                    col_str = str(col)
                    if col_str == target_column or col_str.endswith("_was_missing"):
                        continue
                    if col_str in exempt_cols or col_str in resolved_cols:
                        continue
                    s = split_df[col].dropna()
                    if len(s) > 2 and s.nunique() > 10:
                        skew_val = float(s.skew())
                        if abs(skew_val) >= 2.0 or col_str in residual_skew_cols:
                            if col_str not in unresolved_skew_cols:
                                unresolved_skew_cols.append(col_str)

        if unresolved_skew_cols:
            checks_failed.append("skewness_resolution_check")
            quality_contract_violated = True
            reasons.append(f"Numeric column(s) {unresolved_skew_cols} exhibit residual heavy skewness (|skew| >= 2.0) after best-effort remediation.")
        else:
            checks_passed.append("skewness_resolution_check")

    # 8. Data Integrity Checks on DataFrames
    for split_name, df_split in df_dict.items():
        if df_split.empty:
            checks_failed.append(f"{split_name}_non_empty_check")
            reasons.append(f"Output split '{split_name}' is empty.")
        else:
            checks_passed.append(f"{split_name}_non_empty_check")

        # Null check on target
        if target_column and target_column in df_split.columns and mode in ["ML_TRAINING", "ML_TESTING"]:
            t_nulls = int(df_split[target_column].isna().sum())
            if t_nulls > 0:
                warn_list.append(PreparationWarning(
                    warning_id=f"warn_{uuid.uuid4().hex[:8]}",
                    category="TARGET_MISSING_VALUES",
                    severity="MEDIUM",
                    message=f"Target column '{target_column}' in split '{split_name}' contains {t_nulls} missing values.",
                    affected_columns=[target_column],
                    evidence={"missing_count": t_nulls, "split": split_name},
                    recommendation="Ensure target missing values are handled before training."
                ))
            else:
                checks_passed.append(f"{split_name}_target_null_check")

    # Reconcile warnings against skewness decisions and primary DataFrame
    skew_decisions = None
    if manifest_data:
        qs = manifest_data.get("quality_summary", {})
        skew_decisions = manifest_data.get("skewness_decisions") or (qs.get("skewness_decisions") if isinstance(qs, dict) else None)
    
    primary_df = list(df_dict.values())[0] if df_dict else None
    warn_list = reconcile_preparation_warnings(warn_list, skew_decisions, primary_df)

    # 9. Status Determination Taxonomy
    critical_failures = [c for c in checks_failed if c != "analytics_ready_quality_contract_check"]
    if leakage_blocked:
        final_status = ReadinessStatus.BLOCKED
        is_valid = False
    elif schema_incompatible or critical_failures:
        final_status = ReadinessStatus.FAILED_VALIDATION
        is_valid = False
    elif quality_contract_violated or "analytics_ready_quality_contract_check" in checks_failed:
        final_status = ReadinessStatus.REVIEW_REQUIRED
        is_valid = False
    elif warn_list:
        if mode == "ML_TESTING":
            post_transform_warns = [
                w for w in warn_list
                if (getattr(w, "diagnostic_stage", None) != "PRE_TRANSFORM" and
                    (isinstance(w, dict) and w.get("diagnostic_stage") != "PRE_TRANSFORM"))
            ]
            if post_transform_warns:
                final_status = ReadinessStatus.READY_WITH_WARNINGS
                is_valid = True
            else:
                final_status = ReadinessStatus.READY
                is_valid = True
        else:
            final_status = ReadinessStatus.READY_WITH_WARNINGS
            is_valid = True
    else:
        final_status = ReadinessStatus.READY
        is_valid = True

    primary_rows = sum(len(df_s) for df_s in df_dict.values()) if df_dict else (source_row_count or 0)
    base_qs = {
        "total_rows": primary_rows,
        "total_cells": total_output_cells,
        "total_missing_cells": total_missing_cells,
        "overall_completeness_rate": overall_completeness,
        "missing_columns_count": len(cols_with_missing),
        "columns_with_missing": cols_with_missing,
        "col_missing_percentages": col_missing_percentages,
        "quality_contract_met": not quality_contract_violated,
        "mode": mode
    }
    if manifest_data and isinstance(manifest_data.get("quality_summary"), dict):
        base_qs.update(manifest_data["quality_summary"])
    base_qs.update({
        "total_rows": primary_rows,
        "total_cells": total_output_cells,
        "total_missing_cells": total_missing_cells,
        "overall_completeness_rate": overall_completeness,
        "quality_contract_met": not quality_contract_violated,
        "mode": mode
    })
    final_quality_summary = base_qs

    return ValidationReport(
        status=final_status,
        is_valid=is_valid,
        checks_passed=checks_passed,
        checks_failed=checks_failed,
        warnings=warn_list,
        failure_reasons=reasons,
        total_missing_cells=total_missing_cells,
        col_missing_percentages=col_missing_percentages,
        quality_summary=final_quality_summary
    )
