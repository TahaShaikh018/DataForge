import json
from typing import Dict, Any, List, Optional
from datetime import datetime
from backend.pipeline.models import PipelineManifest, PipelineStep

def generate_pipeline_manifest(
    dataset_id: str,
    dataset_version: str,
    parent_version: str,
    random_seed: int,
    target_info: Dict[str, Any],
    split_info: Dict[str, Any],
    feature_columns: List[str],
    excluded_columns: List[Dict[str, Any]],
    steps: List[PipelineStep],
    fitted_parameters: Dict[str, Any],
    feature_lineage: Dict[str, Any],
    leakage_report: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Constructs complete JSON pipeline manifest dictionary."""
    manifest = PipelineManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        parent_version=parent_version,
        created_at=datetime.utcnow().isoformat(),
        random_seed=random_seed,
        target=target_info,
        split_configuration=split_info,
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        steps=steps,
        fitted_parameters=fitted_parameters,
        feature_lineage=feature_lineage,
        leakage_report=leakage_report
    )
    return manifest.model_dump()

def generate_standalone_python_script(manifest: Dict[str, Any]) -> str:
    """Generates standalone, executable Python script hardcoding pre-fitted parameters for reproduction."""
    target_info = manifest.get("target", {})
    target_col = manifest.get("target_column") or target_info.get("target_column") or target_info.get("column") or ""
    
    raw_feature_cols = (
        manifest.get("selected_raw_feature_columns")
        or manifest.get("source_feature_columns")
        or manifest.get("raw_feature_columns")
    )
    fitted = manifest.get("fitted_parameters") or manifest.get("transformations") or {}

    if not raw_feature_cols:
        # Extract base feature column names from fitted parameters keys if feature_columns contains transformed names
        base_cols = []
        for step_dict in fitted.values():
            if isinstance(step_dict, dict):
                for k in step_dict.keys():
                    if k not in base_cols and k != target_col:
                        base_cols.append(k)
        raw_feature_cols = base_cols if base_cols else manifest.get("feature_columns", [])

    clean_raw_feature_cols = []
    for f in raw_feature_cols:
        f_str = str(f)
        if f_str and f_str != target_col and f_str not in clean_raw_feature_cols:
            clean_raw_feature_cols.append(f_str)

    transformed_feature_cols = manifest.get("transformed_feature_columns", [])
    if not transformed_feature_cols:
        transformed_feature_cols = manifest.get("feature_columns", [])

    clean_transformed_feature_cols = []
    for f in transformed_feature_cols:
        f_str = str(f)
        if f_str and f_str != target_col and f_str not in clean_transformed_feature_cols:
            clean_transformed_feature_cols.append(f_str)

    if not clean_transformed_feature_cols:
        clean_transformed_feature_cols = clean_raw_feature_cols

    # Validate feature column uniqueness invariant
    assert len(clean_raw_feature_cols) == len(set(clean_raw_feature_cols)), f"Duplicate raw feature names detected in export manifest: {clean_raw_feature_cols}"
    assert len(clean_transformed_feature_cols) == len(set(clean_transformed_feature_cols)), f"Duplicate transformed feature names detected in export manifest: {clean_transformed_feature_cols}"

    code_lines = [
        "import sys",
        "import json",
        "import pandas as pd",
        "import numpy as np",
        "",
        "# Hardcoded Pre-Fitted Pipeline Parameters learned from Training Set",
        f"TARGET_COLUMN = {repr(target_col)}",
        f"EXPECTED_RAW_FEATURE_COLUMNS = {repr(clean_raw_feature_cols)}",
        f"EXPECTED_TRANSFORMED_FEATURE_COLUMNS = {repr(clean_transformed_feature_cols)}",
        f"FITTED_PARAMETERS = {repr(fitted)}",
        "",
        "DEFAULT_MISSING_TOKENS = {'', ' ', 'na', 'n/a', 'null', 'none', '?', 'nan'}",
        "",
        "def canonicalize_category_str(val: str) -> str:",
        "    v = str(val).strip()",
        "    if v.endswith('.0'):",
        "        int_part = v[:-2]",
        "        if int_part.lstrip('-').isdigit():",
        "            return int_part",
        "    return v",
        "",
        "def normalize_missing_series(series: pd.Series) -> pd.Series:",
        "    if not (pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series)):",
        "        return series",
        "    s_str = series.astype(str)",
        "    s_cleaned = s_str.str.strip().str.lower()",
        "    mask = series.isna() | s_cleaned.isin(DEFAULT_MISSING_TOKENS) | (s_str.str.strip() == '')",
        "    res = series.copy()",
        "    res[mask] = np.nan",
        "    return res",
        "",
        "def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:",
        "    \"\"\"Applies pre-fitted transformations to inference dataset without re-fitting.\"\"\"",
        "    df_proc = df.copy()",
        "",
        "    # 1. Isolate target if present",
        "    target_series = None",
        "    if TARGET_COLUMN and TARGET_COLUMN in df_proc.columns:",
        "        target_series = df_proc[TARGET_COLUMN].copy()",
        "",
        "    # Restrict features to expected raw feature columns (excludes identifiers like customerID)",
        "    raw_cols_present = [c for c in EXPECTED_RAW_FEATURE_COLUMNS if c in df_proc.columns]",
        "    if raw_cols_present:",
        "        df_proc = df_proc[raw_cols_present].copy()",
        "",
        "    # Normalize missing values on object columns",
        "    for col in df_proc.columns:",
        "        if pd.api.types.is_object_dtype(df_proc[col]) or pd.api.types.is_string_dtype(df_proc[col]):",
        "            df_proc[col] = normalize_missing_series(df_proc[col])",
        "",
        "    # 2. Datetime Extractions",
        "    extracted_dt = FITTED_PARAMETERS.get('datetime') or FITTED_PARAMETERS.get('datetime_extraction') or {}",
        "    for col in extracted_dt.keys():",
        "        if col in df_proc.columns:",
        "            ts = pd.to_datetime(df_proc[col], errors='coerce')",
        "            df_proc[f'{col}_year'] = ts.dt.year.fillna(-1).astype(int)",
        "            df_proc[f'{col}_month'] = ts.dt.month.fillna(-1).astype(int)",
        "            df_proc[f'{col}_day'] = ts.dt.day.fillna(-1).astype(int)",
        "            df_proc[f'{col}_weekday'] = ts.dt.weekday.fillna(-1).astype(int)",
        "            df_proc[f'{col}_is_weekend'] = (ts.dt.weekday >= 5).astype(int)",
        "            df_proc = df_proc.drop(columns=[col])",
        "",
        "    # 3. Imputation",
        "    imputers = FITTED_PARAMETERS.get('imputers') or FITTED_PARAMETERS.get('imputation') or {}",
        "    for col, info in imputers.items():",
        "        if col in df_proc.columns:",
        "            fill_val = info['fill_value']",
        "            is_num = info.get('is_numeric', False) or isinstance(fill_val, (int, float, np.number))",
        "            if is_num:",
        "                s_num = pd.to_numeric(df_proc[col], errors='coerce')",
        "                df_proc[col] = s_num.fillna(fill_val).astype(float)",
        "            else:",
        "                df_proc[col] = df_proc[col].fillna(fill_val)",
        "",
        "    # 4. Categorical Encoding",
        "    encoders = FITTED_PARAMETERS.get('encoders') or FITTED_PARAMETERS.get('encoding') or {}",
        "    for col, info in encoders.items():",
        "        if col in df_proc.columns:",
        "            enc_type = info['type']",
        "            s_norm = normalize_missing_series(df_proc[col])",
        "            if enc_type == 'one_hot':",
        "                s_str = s_norm.astype(str).map(canonicalize_category_str)",
        "                s_valid = s_norm.notna()",
        "                for cat in info['categories']:",
        "                    cat_str = canonicalize_category_str(cat)",
        "                    if str(cat_str).lower() in ['nan', 'none', '<na>']:",
        "                        continue",
        "                    df_proc[f'{col}_{cat_str}'] = ((s_str == str(cat_str)) & s_valid).astype(int)",
        "                df_proc = df_proc.drop(columns=[col])",
        "            elif enc_type == 'ordinal':",
        "                mapping = info['mapping']",
        "                s_str = s_norm.astype(str).map(canonicalize_category_str)",
        "                df_proc[col] = s_str.map(mapping).fillna(-1).astype(int)",
        "            elif enc_type == 'frequency':",
        "                mapping = info['mapping']",
        "                s_str = s_norm.astype(str).map(canonicalize_category_str)",
        "    # 5. Feature Engineering & Skewness Transformations",
        "    fe_info = FITTED_PARAMETERS.get('feature_engineering', {}).get('details', [])",
        "    for item in fe_info:",
        "        if isinstance(item, dict) and item.get('transformation_applied'):",
        "            src_col = item.get('column')",
        "            trans_col = item.get('transformed_column')",
        "            method = item.get('method')",
        "            if src_col and trans_col and src_col in df_proc.columns:",
        "                s_val = pd.to_numeric(df_proc[src_col], errors='coerce').fillna(0)",
        "                if method == 'yeo_johnson':",
        "                    from scipy.stats import yeojohnson",
        "                    try:",
        "                        df_proc[trans_col], _ = yeojohnson(s_val.values)",
        "                    except Exception:",
        "                        df_proc[trans_col] = np.log1p(np.maximum(s_val.values, 0))",
        "                elif method == 'log1p':",
        "                    df_proc[trans_col] = np.log1p(np.maximum(s_val.values, 0))",
        "                elif method == 'sqrt':",
        "                    df_proc[trans_col] = np.sqrt(np.maximum(s_val.values, 0))",
        "                elif method == 'reflect_log1p':",
        "                    max_v = float(s_val.max())",
        "                    df_proc[trans_col] = np.log1p(max_v + 1.0 - s_val.values)",
        "",
        "    # 6. Numerical Scaling",
        "    scalers = FITTED_PARAMETERS.get('scalers') or FITTED_PARAMETERS.get('scaling') or {}",
        "    for col, info in scalers.items():",
        "        if col in df_proc.columns:",
        "            stype = info['type']",
        "            s_num = pd.to_numeric(df_proc[col], errors='coerce').astype(float)",
        "            if stype == 'standard':",
        "                std_val = info['std'] if info['std'] != 0 else 1.0",
        "                df_proc[col] = (s_num - info['mean']) / std_val",
        "            elif stype == 'minmax':",
        "                scale_val = info['scale'] if info['scale'] != 0 else 1.0",
        "                df_proc[col] = (s_num - info['min']) / scale_val",
        "            elif stype == 'robust':",
        "                iqr_val = info['iqr'] if info['iqr'] != 0 else 1.0",
        "                df_proc[col] = (s_num - info['median']) / iqr_val",
        "",
        "    # 7. Re-index to ensure exact expected transformed feature columns and order",
        "    df_features = df_proc.reindex(columns=EXPECTED_TRANSFORMED_FEATURE_COLUMNS, fill_value=0)",
        "",
        "    # 7. Re-attach target if present",
        "    if TARGET_COLUMN and target_series is not None:",
        "        df_features[TARGET_COLUMN] = target_series.values",
        "",
        "    return df_features"
        "",
        "if __name__ == '__main__':",
        "    if len(sys.argv) > 1:",
        "        input_csv = sys.argv[1]",
        "        output_csv = sys.argv[2] if len(sys.argv) > 2 else 'transformed_output.csv'",
        "        df_in = pd.read_csv(input_csv)",
        "        df_out = preprocess_dataset(df_in)",
        "        df_out.to_csv(output_csv, index=False)",
        "        print(f'Transformation complete. Saved to {output_csv}')",
        "    else:",
        "        print('Usage: python preprocessing_pipeline.py <input.csv> [output.csv]')",
        ""
    ]
    return "\n".join(code_lines)


def generate_python_pipeline_code(
    fitted_steps: List[Any],
    dataset_id: str = "dataset",
    target_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None
) -> str:
    """Helper function wrapping generate_standalone_python_script."""
    alias_map = {
        "imputation": "imputers",
        "encoding": "encoders",
        "scaling": "scalers",
        "datetime": "datetime"
    }
    
    fitted_dict = {}
    for s in fitted_steps:
        if hasattr(s, "learned_parameters") and s.learned_parameters:
            stype = getattr(s, "step_type", "")
            key = alias_map.get(stype, stype)
            fitted_dict[key] = s.learned_parameters

    if not feature_columns:
        feature_columns = [c for step in fitted_steps if hasattr(step, "target_columns") for c in step.target_columns]

    dummy_manifest = {
        "dataset_id": dataset_id,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "fitted_parameters": fitted_dict
    }
    return generate_standalone_python_script(dummy_manifest)



