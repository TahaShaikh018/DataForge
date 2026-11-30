import time
import uuid
import pandas as pd
from typing import Dict, Any, Optional

from backend.eda.config import EDAConfig
from backend.eda.overview import analyze_dataset_overview
from backend.eda.target_analysis import analyze_target_column
from backend.eda.distributions import classify_all_distributions
from backend.eda.numerical import compute_all_numerical_summaries
from backend.eda.categorical import compute_all_categorical_summaries
from backend.eda.missingness import analyze_missingness
from backend.eda.missingness import analyze_missingness_info
from backend.eda.outliers import analyze_all_outliers
from backend.eda.correlations import compute_correlations
from backend.eda.relationships import analyze_cross_feature_relationships
from backend.eda.group_analysis import analyze_all_group_behaviors
from backend.eda.time_series import analyze_all_time_series
from backend.eda.findings import generate_eda_findings
from backend.eda.visualization import generate_all_visualizations

def run_full_eda(
    df: pd.DataFrame,
    dataset_id: str = "dataset_default",
    target_column: Optional[str] = None,
    dataset_version: str = "v1",
    config: Optional[EDAConfig] = None
) -> Dict[str, Any]:
    """
    Executes complete, deterministic Exploratory Data Analysis (EDA) on a dataset.
    Guarantees zero mutation of the source DataFrame.
    """
    start_time = time.time()
    analysis_id = f"eda_{uuid.uuid4().hex[:12]}"
    cfg = config or EDAConfig()

    # Preserve dataset immutability by creating a shallow copy for inspection
    df_inspect = df.copy()

    # 1. Dataset Overview & Schema Intelligence (Canonical Schema Detector)
    overview = analyze_dataset_overview(df_inspect, dataset_id=dataset_id)
    schema_info = overview.get("schema_intelligence")

    # 2. Target Column Analysis (if explicit target specified)
    target_info = analyze_target_column(df_inspect, target_column=target_column, schema_info=schema_info) if target_column else {
        "target_configured": False,
        "target_column": None,
        "excluded_identifiers": []
    }

    # 3. Distribution Classifications
    distributions = classify_all_distributions(df_inspect)

    # 4. Numerical Summaries
    numerical_stats = compute_all_numerical_summaries(df_inspect)

    # 5. Categorical Summaries
    categorical_stats = compute_all_categorical_summaries(df_inspect)

    # 6. Missingness Analysis
    missingness_info = analyze_missingness_info(df_inspect)

    # 7. Outliers Analysis (Excludes binary, boolean, indicator, and identifier features)
    outliers_info = analyze_all_outliers(df_inspect, schema_info=schema_info)

    # 8. Correlation Matrices & FDR Correction (Strict min_correlation_threshold & Deduplication)
    correlations_info = compute_correlations(df_inspect, config=cfg, schema_info=schema_info)

    # Extract correlation matrix for heatmap visualization if available
    corr_df = None
    if "correlation_matrices" in correlations_info and "spearman" in correlations_info["correlation_matrices"]:
        corr_dict = correlations_info["correlation_matrices"]["spearman"]
        if corr_dict:
            corr_df = pd.DataFrame(corr_dict)

    # 9. Cross-Feature Relationships
    relationships_info = analyze_cross_feature_relationships(df_inspect, config=cfg)

    # 10. Group-By Analysis
    group_info = analyze_all_group_behaviors(df_inspect, config=cfg)

    # 11. Time Series Analysis
    time_series_info = analyze_all_time_series(df_inspect, config=cfg)

    # 12. Findings Generation & Evidence Validation
    findings_list = generate_eda_findings(
        overview=overview,
        target_analysis=target_info,
        distributions=distributions,
        numerical_stats=numerical_stats,
        categorical_stats=categorical_stats,
        missingness=missingness_info,
        outliers=outliers_info,
        correlations=correlations_info,
        relationships=relationships_info,
        dataset_version=dataset_version,
        analysis_id=analysis_id
    )

    # 13. Visualizations Payload
    visualizations_payload = generate_all_visualizations(
        df_inspect,
        corr_matrix=corr_df,
        config=cfg
    )

    execution_duration = round(time.time() - start_time, 3)

    raw_report = {
        "metadata": {
            "analysis_id": analysis_id,
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "execution_duration_seconds": execution_duration,
            "engine_version": "DataForge_EDA_v4.0"
        },
        "overview": overview,
        "target_analysis": target_info,
        "distributions": distributions,
        "numerical_summaries": numerical_stats,
        "categorical_summaries": categorical_stats,
        "missingness": missingness_info,
        "outliers": outliers_info,
        "correlations": correlations_info,
        "relationships": relationships_info,
        "group_analysis": group_info,
        "time_series_analysis": time_series_info,
        "findings": findings_list,
        "visualizations": visualizations_payload
    }

    return sanitize_json_floats(raw_report)


def sanitize_json_floats(obj: Any) -> Any:
    """Recursively converts NaN and Infinity floats to 0.0 to ensure strict JSON compliance."""
    import math
    import numpy as np

    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    elif isinstance(obj, dict):
        return {k: sanitize_json_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_json_floats(v) for v in obj]
    return obj

