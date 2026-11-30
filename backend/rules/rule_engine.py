import hashlib
import uuid
from typing import Dict, Any, List, Optional
import pandas as pd
from backend.config import ENGINE_VERSION
from backend.rules.models import ActionItem, PreparationPlan, RiskLevel, PlanStatus
from backend.rules.risk_matrix import get_operation_risk
from backend.quality.missing import analyze_missingness
from backend.quality.duplicates import analyze_duplicates
from backend.quality.outliers import analyze_outliers
from backend.quality.validity import analyze_validity

import json

from datetime import datetime

def _normalize_val(val: Any) -> Any:
    """Normalizes parameter values for deterministic canonical hash generation across JSON/JS roundtrips."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (float, int)):
        if isinstance(val, float):
            if val.is_integer():
                return int(val)
            return round(val, 6)
        return val
    if hasattr(val, "item"):
        v = val.item()
        if isinstance(v, float):
            if v.is_integer():
                return int(v)
            return round(v, 6)
        return v
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        res = {}
        for k in sorted(val.keys()):
            str_k = str(k).strip()
            if str_k in ("ui_metadata", "display_label", "expanded", "css_class", "ui_id"):
                continue
            norm_v = _normalize_val(val[k])
            if norm_v is not None:
                res[str_k] = norm_v
        return res
    if isinstance(val, (list, tuple)):
        res_list = []
        for elem in val:
            norm_elem = _normalize_val(elem)
            if norm_elem is not None:
                res_list.append(norm_elem)
        return res_list
    return str(val).strip()

def canonicalize_action(act: Any) -> Dict[str, Any]:
    """Extracts and normalizes core execution fields of an action item, ignoring UI metadata."""
    if hasattr(act, "model_dump"):
        act_dict = act.model_dump()
    elif isinstance(act, dict):
        act_dict = act
    else:
        act_dict = act.__dict__

    action_id = str(act_dict.get("action_id", "")).strip()
    rule_id = str(act_dict.get("rule_id", "")).strip()
    operation = str(act_dict.get("operation", "")).strip()
    col = act_dict.get("column")
    col_str = str(col).strip() if col is not None else ""
    
    target_cols = act_dict.get("target_columns") or []
    if isinstance(target_cols, list):
        target_cols = sorted([str(c).strip() for c in target_cols if c is not None])
    else:
        target_cols = [str(target_cols).strip()]
    if not target_cols and col_str:
        target_cols = [col_str]

    params = _normalize_val(act_dict.get("parameters", {}))
    if not isinstance(params, dict):
        params = {}

    return {
        "action_id": action_id,
        "rule_id": rule_id,
        "operation": operation,
        "column": col_str,
        "target_columns": target_cols,
        "parameters": params
    }

def generate_plan_hash(actions: List[Any], revision: int = 1) -> str:
    """Computes deterministic SHA-256 hash over canonical action attributes and revision."""
    canonical_actions = [canonicalize_action(act) for act in actions or []]
    canonical_actions.sort(key=lambda x: x["action_id"])
    
    serialized = [f"rev:{revision}"]
    for act in canonical_actions:
        params_json = json.dumps(act["parameters"], sort_keys=True)
        cols_json = json.dumps(act["target_columns"])
        serialized.append(f"{act['action_id']}:{act['operation']}:{act['column']}:{cols_json}:{params_json}")

    return hashlib.sha256(";".join(serialized).encode("utf-8")).hexdigest()

def generate_selected_actions_hash(selected_action_ids: List[str]) -> str:
    """Computes deterministic hash over sorted selected action IDs."""
    sorted_ids = sorted([str(s).strip() for s in (selected_action_ids or []) if s])
    return hashlib.sha256(",".join(sorted_ids).encode("utf-8")).hexdigest()

def build_preparation_plan(
    df: pd.DataFrame,
    schema_info: Dict[str, Any],
    dataset_id: str,
    source_version_id: str
) -> PreparationPlan:
    """Generates an evidence-backed PreparationPlan with deterministic actions."""
    actions: List[ActionItem] = []

    # 1. Exact Duplicates
    dup_info = analyze_duplicates(df, schema_info)
    if dup_info["has_exact_duplicates"]:
        cnt = dup_info["exact_duplicate_rows_count"]
        act_id = "remove_exact_duplicates::all"
        risk, req_app = get_operation_risk("remove_exact_duplicates")
        
        actions.append(ActionItem(
            action_id=act_id,
            rule_id="RULE_EXACT_DUPLICATES_REMOVE",
            column=None,
            target_columns=[],
            issue="exact_duplicate_rows",
            operation="remove_exact_duplicates",
            reason=f"Dataset contains {cnt} exact duplicate rows across all columns.",
            evidence={"duplicate_rows_count": cnt, "total_rows": len(df)},
            risk=risk,
            risk_level=risk.value,
            requires_approval=req_app,
            parameters={},
            expected_effect=f"Removes {cnt} exact duplicate rows, conserving unique records.",
        ))

    for d_key in dup_info.get("duplicate_key_analysis", []):
        col = d_key["column"]
        act_id = f"flag_duplicate_keys::{col}"
        
        actions.append(ActionItem(
            action_id=act_id,
            rule_id="RULE_DUPLICATE_KEY_FLAG",
            column=col,
            target_columns=[col],
            issue="duplicate_identifier_keys",
            operation="flag_duplicate_keys",
            reason=f"Identifier column '{col}' contains duplicate keys across {d_key['affected_rows']} rows. High risk of record ambiguity.",
            evidence=d_key,
            risk=RiskLevel.REVIEW,
            risk_level=RiskLevel.REVIEW.value,
            requires_approval=True,
            parameters={"action_policy": "flag_only"},
            expected_effect=f"Flags duplicate keys in '{col}' for review without auto-deleting records.",
            affected_cells_count=d_key["affected_rows"]
        ))

    # 2. Missingness
    missing_items = analyze_missingness(df, schema_info)
    for m in missing_items:
        col = m["column"]
        
        p_type = schema_info.get("column_roles", {}).get(col, m.get("primary_type", "categorical"))
        is_id = m.get("is_identifier", False) or p_type == "identifier" or col in schema_info.get("identifier_candidates", [])
        m_rate = m["missing_rate"]

        if is_id:
            act_id = f"flag_missing_identifier::{col}"
            actions.append(ActionItem(
                action_id=act_id,
                rule_id="RULE_IDENTIFIER_MISSING_FLAG",
                column=col,
                target_columns=[col],
                issue="missing_identifier",
                operation="flag_missing_identifier",
                reason=f"Identifier column '{col}' has {m['missing_count']} missing values. Auto-imputation on primary keys is unsafe.",
                evidence=m,
                risk=RiskLevel.HIGH_RISK,
                risk_level=RiskLevel.HIGH_RISK.value,
                requires_approval=True,
                parameters={},
                expected_effect="Flags missing key cells for user review. No automatic imputation applied.",
                affected_cells_count=m["missing_count"]
            ))
        elif m_rate > 0.50:
            act_id = f"drop_column::{col}"
            actions.append(ActionItem(
                action_id=act_id,
                rule_id="RULE_HIGH_MISSING_DROP_COLUMN",
                column=col,
                target_columns=[col],
                issue="high_missingness",
                operation="drop_column",
                reason=f"Column '{col}' has {m_rate*100:.1f}% missing values (> 50%). Drop is recommended.",
                evidence=m,
                risk=RiskLevel.HIGH_RISK,
                risk_level=RiskLevel.HIGH_RISK.value,
                requires_approval=True,
                parameters={},
                expected_effect=f"Drops column '{col}' from output schema.",
                affected_cells_count=len(df)
            ))
        elif p_type in ["numerical"]:
            # Check skewness
            series = pd.to_numeric(df[col].dropna(), errors="coerce").dropna()
            skew = float(series.skew()) if len(series) > 2 else 0.0
            
            op = "median_imputation" if abs(skew) > 1.0 else "mean_imputation"
            fill_val = float(series.median()) if op == "median_imputation" else float(series.mean())
            
            risk, req_app = get_operation_risk(op, context={"missing_rate": m_rate, "is_identifier": False})
            
            act_id = f"{op}::{col}"
            actions.append(ActionItem(
                action_id=act_id,
                rule_id=f"RULE_NUMERICAL_MISSING_{op.upper()}",
                column=col,
                target_columns=[col],
                issue="missing_values",
                operation=op,
                reason=f"Numerical column '{col}' has {m['missing_count']} missing cells ({m_rate*100:.1f}% missingness, skewness {skew:.2f}). Imputing via {op.replace('_', ' ')}.",
                evidence={**m, "skewness": round(skew, 4), "impute_value": round(fill_val, 4)},
                risk=risk,
                risk_level=risk.value,
                requires_approval=req_app,
                parameters={"impute_value": round(fill_val, 4)},
                expected_effect=f"Fills {m['missing_count']} missing cells in '{col}' with {op.split('_')[0]} value {fill_val:.4f}.",
                affected_cells_count=m["missing_count"]
            ))
        elif p_type in ["categorical", "boolean", "text", "ordinal"]:
            mode_series = df[col].dropna().mode()
            if len(mode_series) > 0:
                raw_mode = mode_series.iloc[0]
                if p_type == "boolean":
                    mode_val = bool(raw_mode) if not isinstance(raw_mode, str) else (str(raw_mode).lower() in ["true", "1", "yes", "t"])
                else:
                    mode_val = str(raw_mode)
            else:
                mode_val = False if p_type == "boolean" else "Missing"
            
            op = "mode_imputation"
            risk, req_app = get_operation_risk(op, context={"missing_rate": m_rate, "is_identifier": False})
            
            act_id = f"mode_imputation::{col}"
            actions.append(ActionItem(
                action_id=act_id,
                rule_id="RULE_CATEGORICAL_MISSING_MODE",
                column=col,
                target_columns=[col],
                issue="missing_values",
                operation=op,
                reason=f"Categorical/boolean column '{col}' has {m['missing_count']} missing cells ({m_rate*100:.1f}% missingness). Imputing via mode value '{mode_val}'.",
                evidence={**m, "mode_value": mode_val},
                risk=risk,
                risk_level=risk.value,
                requires_approval=req_app,
                parameters={"impute_value": mode_val},
                expected_effect=f"Fills {m['missing_count']} missing cells in '{col}' with mode value '{mode_val}'.",
                affected_cells_count=m["missing_count"]
            ))

    # 4. Whitespace Validity
    validity_items = analyze_validity(df, schema_info)
    for v in validity_items:
        if v["issue_type"] == "whitespace_inconsistency":
            col = v["column"]
            act_id = f"trim_whitespace::{col}"
            risk, req_app = get_operation_risk("trim_whitespace")
            
            actions.append(ActionItem(
                action_id=act_id,
                rule_id="RULE_WHITESPACE_TRIM",
                column=col,
                target_columns=[col],
                issue="whitespace_inconsistency",
                operation="trim_whitespace",
                reason=v["reason"],
                evidence=v,
                risk=risk,
                risk_level=risk.value,
                requires_approval=req_app,
                parameters={},
                expected_effect=f"Trims leading and trailing whitespace for {v['affected_rows']} string entries in '{col}'.",
                affected_cells_count=v["affected_rows"]
            ))

    # 5. Outliers
    outlier_items = analyze_outliers(df, schema_info)
    for out in outlier_items:
        col = out["column"]
        act_id = f"flag_outliers::{col}"
        
        reason = f"Numerical column '{col}' contains {out['max_flagged_count']} statistical outliers across IQR/MAD checks."
        if out["is_statistically_unreliable"]:
            reason += " Warning: Small sample size (N < 15) makes statistical outlier detection unreliable."
            
        actions.append(ActionItem(
            action_id=act_id,
            rule_id="RULE_OUTLIER_FLAG_REVIEW",
            column=col,
            target_columns=[col],
            issue="statistical_outliers",
            operation="flag_outliers",
            reason=reason,
            evidence=out,
            risk=RiskLevel.REVIEW,
            risk_level=RiskLevel.REVIEW.value,
            requires_approval=True,
            parameters={"action_policy": "flag_only"},
            expected_effect=f"Flags {out['max_flagged_count']} statistical outlier rows in '{col}' for review without auto-deleting.",
            affected_cells_count=out["max_flagged_count"]
        ))

    plan_id = f"plan_{uuid.uuid4().hex[:12]}"
    default_selected = [act.action_id for act in actions if act.risk == RiskLevel.SAFE or not act.requires_approval]
    p_hash = generate_plan_hash(actions, revision=1)
    sel_hash = generate_selected_actions_hash(default_selected)

    now_iso = datetime.utcnow().isoformat()
    return PreparationPlan(
        plan_id=plan_id,
        dataset_id=dataset_id,
        source_version_id=source_version_id,
        plan_revision=1,
        created_at=now_iso,
        updated_at=now_iso,
        engine_version=ENGINE_VERSION,
        canonical_plan_hash=p_hash,
        selected_actions_hash=sel_hash,
        status=PlanStatus.DRAFT,
        selected_action_ids=default_selected,
        canonical_actions=actions
    )
