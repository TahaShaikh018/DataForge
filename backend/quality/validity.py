from typing import Dict, Any, List
import pandas as pd

def analyze_validity(df: pd.DataFrame, schema_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Detects validity issues such as leading/trailing whitespace and negative non-negative domains."""
    results = []
    
    for col in df.columns:
        col_str = str(col)
        classifications = schema_info.get("column_classifications", {})
        classification = classifications.get(col_str, {}) if isinstance(classifications, dict) else {}
        p_type = classification.get("primary_type")
        series = df[col_str]
        
        # 1. Whitespace issues in string/categorical
        if p_type in ["categorical", "text", "identifier"]:
            non_null_str = series.dropna().astype(str)
            whitespace_mask = non_null_str != non_null_str.str.strip()
            whitespace_cnt = int(whitespace_mask.sum())
            
            if whitespace_cnt > 0:
                results.append({
                    "column": col_str,
                    "issue_type": "whitespace_inconsistency",
                    "affected_rows": whitespace_cnt,
                    "reason": "String values contain leading or trailing whitespace.",
                    "is_business_rule": False
                })

        # 2. Negative values in domain-hinted positive numeric columns (age, price, count, cost)
        col_lower = col_str.lower()
        if p_type == "numerical" and any(k in col_lower for k in ["age", "price", "count", "cost", "quantity", "amount"]):
            non_null_num = pd.to_numeric(series.dropna(), errors="coerce").dropna()
            neg_mask = non_null_num < 0
            neg_cnt = int(neg_mask.sum())
            
            if neg_cnt > 0:
                results.append({
                    "column": col_str,
                    "issue_type": "negative_value_domain_hint",
                    "affected_rows": neg_cnt,
                    "reason": f"Column name '{col_str}' implies positive quantity but contains {neg_cnt} negative values.",
                    "is_business_rule": True
                })

    return results
