from typing import List, Dict, Any
from backend.ml.config import TransformationsConfig
from backend.pipeline.models import PipelineStep
from backend.pipeline.order import validate_pipeline_step_order

def build_preprocessing_pipeline(
    retained_features: List[str],
    config: TransformationsConfig
) -> List[PipelineStep]:
    """Assembles a list of PipelineStep instances adhering to the mandatory pipeline sequence."""
    steps: List[PipelineStep] = []

    # 1. Feature Selection / Retention Step
    steps.append(PipelineStep(
        step_id="step_01_selection",
        step_type="selection",
        target_columns=retained_features,
        parameters={"selected_features": retained_features}
    ))

    # 2. Datetime Extraction Step
    if config.datetime_extraction:
        dt_cols = [c for c in config.datetime_extraction if c in retained_features]
        if dt_cols:
            steps.append(PipelineStep(
                step_id="step_02_datetime",
                step_type="datetime",
                target_columns=dt_cols,
                parameters={"columns": dt_cols}
            ))

    # 3. Imputation Step
    if config.imputation:
        imp_cols = [c for c in config.imputation.keys() if c in retained_features]
        if imp_cols:
            steps.append(PipelineStep(
                step_id="step_03_imputation",
                step_type="imputation",
                target_columns=imp_cols,
                parameters={"strategies": {c: config.imputation[c] for c in imp_cols}}
            ))

    # 4. Feature Engineering Step
    if config.feature_engineering:
        steps.append(PipelineStep(
            step_id="step_04_feature_engineering",
            step_type="feature_engineering",
            target_columns=[fe.name for fe in config.feature_engineering],
            parameters={"specs": [fe.model_dump() for fe in config.feature_engineering]}
        ))

    # 5. Encoding Step
    if config.encoding:
        enc_cols = [c for c in config.encoding.keys() if c in retained_features]
        if enc_cols:
            steps.append(PipelineStep(
                step_id="step_05_encoding",
                step_type="encoding",
                target_columns=enc_cols,
                parameters={"encodings": {c: config.encoding[c] for c in enc_cols}}
            ))

    # 6. Scaling Step
    if config.scaling:
        scale_cols = [c for c in config.scaling.keys() if c in retained_features]
        if scale_cols:
            steps.append(PipelineStep(
                step_id="step_06_scaling",
                step_type="scaling",
                target_columns=scale_cols,
                parameters={"scalers": {c: config.scaling[c] for c in scale_cols}}
            ))

    # Validate safe sequence
    validate_pipeline_step_order(steps)
    return steps


def build_pipeline_steps(
    requested_transformations: Dict[str, Any],
    X_train: Any
) -> List[PipelineStep]:
    """Helper function to construct PipelineStep instances from dict config."""
    import pandas as pd
    from backend.profiling.schema_detector import classify_column
    
    cols = list(X_train.columns) if hasattr(X_train, "columns") else []

    num_cols = []
    cat_cols = []
    if hasattr(X_train, "columns"):
        for c in cols:
            cls = classify_column(X_train[c], str(c))
            p_type = cls["primary_type"]
            f_role = cls.get("feature_role", p_type)
            if p_type == "numerical" or f_role in ["continuous_numeric", "discrete_numeric"]:
                num_cols.append(c)
            elif f_role not in ["identifier", "group_id", "datetime", "constant"]:
                cat_cols.append(c)

    # Infer imputation/encoding/scaling dicts if string strategies passed
    imp_dict = requested_transformations.get("imputation")
    if isinstance(imp_dict, dict) and "strategy" in imp_dict:
        strat = imp_dict["strategy"]
        imp_dict = {}
        for c in cols:
            if c in num_cols:
                imp_dict[c] = "median" if strat == "auto" else strat
            elif c in cat_cols:
                imp_dict[c] = "mode" if strat == "auto" else strat

    enc_dict = requested_transformations.get("encoding")
    if isinstance(enc_dict, dict) and "strategy" in enc_dict:
        strat = enc_dict["strategy"]
        enc_dict = {c: ("one_hot" if strat == "auto" else strat) for c in cat_cols}

    scale_dict = requested_transformations.get("scaling")
    if isinstance(scale_dict, dict) and "strategy" in scale_dict:
        strat = scale_dict["strategy"]
        scale_dict = {c: ("standard" if strat == "auto" else strat) for c in num_cols}

    t_cfg = TransformationsConfig(
        imputation=imp_dict if isinstance(imp_dict, dict) else {},
        encoding=enc_dict if isinstance(enc_dict, dict) else {},
        scaling=scale_dict if isinstance(scale_dict, dict) else {}
    )
    return build_preprocessing_pipeline(cols, t_cfg)



