import re
import math
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
from backend.quality.missing import normalize_missing_series

ID_NAME_PATTERNS = [r".*id$", r".*uuid$", r".*guid$", r"^id$", r"^pk$", r"^key$", r".*code$"]
DATETIME_NAME_PATTERNS = [r".*date.*", r".*time.*", r".*dt$", r".*timestamp.*", r"^year$", r"^month$"]
BOOLEAN_NAME_PATTERNS = [r"^is_.*", r"^has_.*", r"^flag_.*", r".*_flag$", r"^active$"]

BOOLEAN_VALUE_SETS = [
    {"true", "false"},
    {"t", "f"},
    {"yes", "no"},
    {"y", "n"},
    {"0", "1"},
    {0, 1},
    {True, False}
]

ORDINAL_VALUE_SETS = [
    {"low", "medium", "high"},
    {"small", "medium", "large"},
    {"poor", "fair", "good", "excellent"},
    {"bad", "neutral", "good"},
    {"1st", "2nd", "3rd"},
]

def classify_column(series: pd.Series, col_name: str) -> Dict[str, Any]:
    """Classifies a single column using multi-signal analysis, determining inferred dtype and canonical feature role contract."""
    total_rows = len(series)
    norm_series = normalize_missing_series(series)
    non_null_series = norm_series.dropna()
    non_null_count = len(non_null_series)
    missing_count = total_rows - non_null_count
    dtype_str = str(series.dtype)
    col_name_lower = col_name.lower().strip()

    if non_null_count == 0:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "null",
            "primary_type": "constant",
            "feature_role": "constant",
            "semantic_role": "constant",
            "numeric_coercibility": 0.0,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": False,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": True,
            "unique_count": 0,
            "missing_count": missing_count,
            "cardinality_ratio": 0.0,
            "confidence": 1.0,
            "is_ambiguous": False,
            "secondary_type": None,
            "reasoning": "Column contains only null/missing values.",
            "signals": {
                "dtype": dtype_str,
                "non_null_count": 0,
                "unique_count": 0,
                "uniqueness_ratio": 0.0
            }
        }
        
    unique_count = int(non_null_series.nunique())
    uniqueness_ratio = round(unique_count / non_null_count if non_null_count > 0 else 0.0, 4)

    # 1. Constant check
    if unique_count == 1:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": dtype_str,
            "primary_type": "constant",
            "feature_role": "constant",
            "semantic_role": "constant",
            "numeric_coercibility": 1.0 if pd.api.types.is_numeric_dtype(series) else 0.0,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": False,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": True,
            "unique_count": 1,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 1.0,
            "is_ambiguous": False,
            "secondary_type": None,
            "reasoning": "Column has only 1 unique non-null value.",
            "signals": {
                "dtype": dtype_str,
                "unique_count": 1,
                "uniqueness_ratio": uniqueness_ratio
            }
        }

    # Compute numerical coercibility ratio early
    is_native_numeric = pd.api.types.is_numeric_dtype(series)
    valid_num_ratio = 1.0 if is_native_numeric else 0.0
    if not is_native_numeric and non_null_count > 0:
        parsed_num = pd.to_numeric(non_null_series, errors="coerce")
        valid_num_ratio = round(float(parsed_num.notna().sum() / non_null_count), 4)

    # Check boolean values
    unique_vals_set = set(non_null_series.iloc[:1000].astype(str).str.lower().str.strip())
    is_boolean_vals = False
    for b_set in BOOLEAN_VALUE_SETS:
        b_str_set = {str(x).lower() for x in b_set}
        if unique_vals_set.issubset(b_str_set):
            is_boolean_vals = True
            break
            
    is_boolean_name = any(re.match(p, col_name_lower) for p in BOOLEAN_NAME_PATTERNS)
    
    if is_boolean_vals:
        confidence = 0.95 if is_boolean_name else 0.85
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "boolean",
            "primary_type": "boolean",
            "feature_role": "boolean",
            "semantic_role": "boolean",
            "numeric_coercibility": valid_num_ratio,
            "binary_status": True,
            "boolean_status": True,
            "categorical_status": True,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": confidence,
            "is_ambiguous": False,
            "secondary_type": "numerical" if is_native_numeric else "categorical",
            "reasoning": f"Values {list(unique_vals_set)[:4]} represent boolean domain.",
            "signals": {"dtype": dtype_str, "unique_values": list(unique_vals_set)[:4]}
        }

    # 2. Check Identifier
    is_id_name = any(
        col_name_lower == h or col_name_lower.endswith(f"_{h}")
        for h in ["id", "uuid", "guid", "pk", "key"]
    ) or col_name_lower in ["id", "uuid", "guid", "pk", "key"]
    is_high_uniqueness = (uniqueness_ratio >= 0.9 and total_rows > 10)

    if is_id_name or (is_high_uniqueness and (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)) and valid_num_ratio < 0.90):
        reason = "Name hint matches identifier pattern." if is_id_name else "Extremely high uniqueness ratio for non-numeric string values."
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "identifier",
            "primary_type": "identifier",
            "feature_role": "identifier",
            "semantic_role": "identifier",
            "numeric_coercibility": valid_num_ratio,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": False,
            "identifier_status": True,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 0.95 if is_id_name else 0.85,
            "is_ambiguous": False,
            "is_identifier": True,
            "secondary_type": "numerical" if is_native_numeric else "categorical",
            "reasoning": reason,
            "signals": {"uniqueness_ratio": uniqueness_ratio, "is_id_name": is_id_name}
        }

    # 3. Check Datetime
    is_dt_dtype = pd.api.types.is_datetime64_any_dtype(series)
    is_dt_name = any(re.match(p, col_name_lower) for p in DATETIME_NAME_PATTERNS)
    dt_parse_success_rate = 0.0

    if is_dt_dtype:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "datetime64[ns]",
            "primary_type": "datetime",
            "feature_role": "datetime",
            "semantic_role": "datetime",
            "numeric_coercibility": 0.0,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": False,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": True,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 1.0,
            "is_ambiguous": False,
            "secondary_type": None,
            "reasoning": "Native datetime data type.",
            "signals": {"dtype": dtype_str}
        }
    elif not is_native_numeric:
        # Attempt date parsing on sample
        sample = non_null_series.astype(str).iloc[:200]
        parsed_count = 0
        for val in sample:
            v_str = val.strip()
            if len(v_str) < 4 or v_str.replace(".", "").isdigit():
                continue
            try:
                pd.to_datetime(v_str, errors="raise")
                parsed_count += 1
            except Exception:
                pass
        dt_parse_success_rate = round(parsed_count / len(sample) if len(sample) > 0 else 0.0, 4)

        if dt_parse_success_rate >= 0.8:
            confidence = 0.95 if is_dt_name else 0.85
            return {
                "column_name": col_name,
                "original_dtype": dtype_str,
                "normalized_dtype": "datetime",
                "primary_type": "datetime",
                "feature_role": "datetime",
                "semantic_role": "datetime",
                "numeric_coercibility": 0.0,
                "binary_status": False,
                "boolean_status": False,
                "categorical_status": False,
                "identifier_status": False,
                "group_id_status": False,
                "datetime_status": True,
                "target_status": False,
                "constant_status": False,
                "unique_count": unique_count,
                "missing_count": missing_count,
                "cardinality_ratio": uniqueness_ratio,
                "confidence": confidence,
                "is_ambiguous": dt_parse_success_rate < 0.95,
                "secondary_type": "categorical",
                "reasoning": f"Date parse success rate is {dt_parse_success_rate*100:.1f}%.",
                "signals": {"dt_parse_success_rate": dt_parse_success_rate, "is_dt_name": is_dt_name}
            }

    # 4. Check Ordinal
    val_set_lower = {str(x).lower().strip() for x in unique_vals_set}
    is_ordinal = False
    for ord_set in ORDINAL_VALUE_SETS:
        if val_set_lower.issubset(ord_set):
            is_ordinal = True
            break

    if is_ordinal:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "ordinal",
            "primary_type": "ordinal",
            "feature_role": "categorical",
            "semantic_role": "categorical",
            "numeric_coercibility": valid_num_ratio,
            "binary_status": unique_count == 2,
            "boolean_status": False,
            "categorical_status": True,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 0.85,
            "is_ambiguous": True,
            "secondary_type": "categorical",
            "reasoning": f"Values match known ordinal scale: {val_set_lower}",
            "signals": {"dtype": dtype_str, "unique_count": unique_count}
        }

    # 5. Check Numerical (native or string-coercible)
    if is_native_numeric or valid_num_ratio >= 0.90:
        is_low_card = (unique_count <= 10 and uniqueness_ratio < 0.5)
        is_binary_num = (unique_count == 2)
        role = "binary" if is_binary_num else ("discrete_numeric" if is_low_card else "continuous_numeric")
        
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "float64" if not is_binary_num else "int64",
            "primary_type": "numerical",
            "feature_role": role,
            "semantic_role": role,
            "numeric_coercibility": 1.0,
            "binary_status": is_binary_num,
            "boolean_status": False,
            "categorical_status": is_binary_num or is_low_card,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 0.90 if not is_native_numeric else (0.75 if is_low_card else 0.95),
            "is_ambiguous": is_low_card,
            "secondary_type": "categorical" if is_low_card else None,
            "reasoning": f"Numeric column with low cardinality ({unique_count} unique values)." if is_low_card else ("Numeric string column." if not is_native_numeric else "Numeric data type with continuous or discrete values."),
            "signals": {"dtype": dtype_str, "unique_count": unique_count, "uniqueness_ratio": uniqueness_ratio, "valid_num_ratio": valid_num_ratio}
        }

    # 6. Categorical vs Text vs High Cardinality
    sample_lengths = non_null_series.astype(str).str.len()
    avg_len = sample_lengths.mean()
    
    if avg_len > 100 or sample_lengths.max() > 250:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "text",
            "primary_type": "text",
            "feature_role": "text",
            "semantic_role": "text",
            "numeric_coercibility": valid_num_ratio,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": True,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 0.85,
            "is_ambiguous": False,
            "secondary_type": "categorical",
            "reasoning": f"Long string content (average length {avg_len:.1f} chars).",
            "signals": {"avg_length": round(avg_len, 2), "max_length": int(sample_lengths.max())}
        }

    if uniqueness_ratio > 0.6 and total_rows > 50:
        return {
            "column_name": col_name,
            "original_dtype": dtype_str,
            "normalized_dtype": "string",
            "primary_type": "high-cardinality",
            "feature_role": "high_cardinality_categorical",
            "semantic_role": "high_cardinality_categorical",
            "numeric_coercibility": valid_num_ratio,
            "binary_status": False,
            "boolean_status": False,
            "categorical_status": True,
            "identifier_status": False,
            "group_id_status": False,
            "datetime_status": False,
            "target_status": False,
            "constant_status": False,
            "unique_count": unique_count,
            "missing_count": missing_count,
            "cardinality_ratio": uniqueness_ratio,
            "confidence": 0.8,
            "is_ambiguous": True,
            "secondary_type": "categorical",
            "reasoning": f"High ratio of unique string values ({uniqueness_ratio*100:.1f}%).",
            "signals": {"uniqueness_ratio": uniqueness_ratio, "unique_count": unique_count}
        }
        
    is_binary_cat = (unique_count == 2)
    role = "binary" if is_binary_cat else "categorical"
    
    return {
        "column_name": col_name,
        "original_dtype": dtype_str,
        "normalized_dtype": "category",
        "primary_type": "categorical",
        "feature_role": role,
        "semantic_role": role,
        "numeric_coercibility": valid_num_ratio,
        "binary_status": is_binary_cat,
        "boolean_status": False,
        "categorical_status": True,
        "identifier_status": False,
        "group_id_status": False,
        "datetime_status": False,
        "target_status": False,
        "constant_status": False,
        "unique_count": unique_count,
        "missing_count": missing_count,
        "cardinality_ratio": uniqueness_ratio,
        "confidence": 0.9,
        "is_ambiguous": False,
        "secondary_type": None,
        "reasoning": f"Discrete text values with {unique_count} unique categories.",
        "signals": {"unique_count": unique_count, "uniqueness_ratio": uniqueness_ratio}
    }

def classify_dataset_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Classifies all columns in a dataset and summarizes schema intelligence."""
    classifications = {}
    type_counts = {}
    role_counts = {}
    ambiguous_columns = []
    
    for col in df.columns:
        cls = classify_column(df[col], str(col))
        classifications[str(col)] = cls
        
        p_type = cls["primary_type"]
        f_role = cls.get("semantic_role", cls.get("feature_role", p_type))
        type_counts[p_type] = type_counts.get(p_type, 0) + 1
        role_counts[f_role] = role_counts.get(f_role, 0) + 1
        
        if cls["is_ambiguous"]:
            ambiguous_columns.append(str(col))
            
    return {
        "column_classifications": classifications,
        "classifications": classifications,
        "type_summary": type_counts,
        "role_summary": role_counts,
        "ambiguous_columns": ambiguous_columns,
        "has_ambiguity": len(ambiguous_columns) > 0
    }

def infer_dataset_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Infers dataset schema classifications returning dictionary with 'classifications' mapping."""
    return classify_dataset_schema(df)

def get_normalized_analysis_dataframe(df: pd.DataFrame, schema_info: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Creates a shared normalized, typed analysis DataFrame where:
    1. Missing string tokens ("", " ", "n/a", "null", "?", etc.) are normalized to np.nan.
    2. Numeric-coercible string columns (coercibility >= 0.90) are safely converted to float.
    3. Prevents re-inference discrepancies across EDA, Quality, ML, and Exporter pipelines.
    """
    if schema_info is None:
        schema_info = classify_dataset_schema(df)
        
    classifications = schema_info.get("column_classifications", {})
    df_norm = pd.DataFrame(index=df.index)
    
    for col in df.columns:
        col_str = str(col)
        cls = classifications.get(col_str, {})
        s = df[col]
        s_norm = normalize_missing_series(s)
        
        # Check if numeric coercible
        num_coercible = cls.get("numeric_coercibility", 0.0) >= 0.90 or cls.get("semantic_role") in ["continuous_numeric", "discrete_numeric"] or (cls.get("primary_type") == "numerical" and not cls.get("boolean_status"))
        
        if num_coercible:
            s_num = pd.to_numeric(s_norm, errors="coerce")
            df_norm[col_str] = s_num
        elif cls.get("datetime_status"):
            df_norm[col_str] = pd.to_datetime(s_norm, errors="coerce")
        else:
            df_norm[col_str] = s_norm

    return df_norm


