import re
from typing import Dict, Any, List
import pandas as pd

def analyze_duplicates(df: pd.DataFrame, schema_info: Dict[str, Any]) -> Dict[str, Any]:
    """Detects exact duplicate rows and analyzes duplicate keys in identifier columns."""
    exact_duplicate_mask = df.duplicated(keep="first")
    exact_duplicate_count = int(exact_duplicate_mask.sum())
    
    duplicate_key_analysis = []
    
    for col in df.columns:
        col_str = str(col)
        classifications = schema_info.get("column_classifications", {})
        classification = classifications.get(col_str, {}) if isinstance(classifications, dict) else {}
        p_type = classification.get("primary_type")
        
        is_id_name = any(re.match(p, col_str.lower().strip()) for p in [r".*id$", r".*uuid$", r".*guid$", r"^id$", r"^pk$", r"^key$", r".*code$"])
        if p_type == "identifier" or is_id_name:
            non_null = df[col_str].dropna()
            val_counts = non_null.value_counts()
            dup_keys = val_counts[val_counts > 1]
            
            if len(dup_keys) > 0:
                affected_rows = int(dup_keys.sum())
                dup_key_list = [str(k) for k in dup_keys.index[:10]]
                
                # Check column conflicts
                dup_mask = df[col_str].isin(dup_keys.index)
                dup_sub_df = df[dup_mask]
                
                has_conflicts = False
                for other_col in df.columns:
                    if other_col != col_str:
                        # Group by dup key and check if any group has > 1 unique value
                        grouped_uniques = dup_sub_df.groupby(col_str)[other_col].nunique()
                        if (grouped_uniques > 1).any():
                            has_conflicts = True
                            break

                duplicate_key_analysis.append({
                    "column": col_str,
                    "duplicate_key_count": len(dup_keys),
                    "affected_rows": affected_rows,
                    "sample_duplicate_keys": dup_key_list,
                    "has_column_conflicts": has_conflicts
                })

    return {
        "exact_duplicate_rows_count": exact_duplicate_count,
        "has_exact_duplicates": exact_duplicate_count > 0,
        "duplicate_key_analysis": duplicate_key_analysis,
        "has_duplicate_keys": len(duplicate_key_analysis) > 0
    }
