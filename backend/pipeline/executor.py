from typing import Tuple, List, Dict, Any, Optional
import pandas as pd
from backend.pipeline.models import PipelineStep
from backend.pipeline.lineage import FeatureLineageTracker
from backend.transformations.imputation import MLImputer
from backend.transformations.encoding import CategoricalEncoder
from backend.transformations.scaling import NumericalScaler
from backend.transformations.datetime import DatetimeExtractor
from backend.transformations.feature_engineering import FeatureEngineer
from backend.ml.config import FeatureEngineeringSpec

def fit_and_transform_pipeline(
    steps: List[PipelineStep],
    X_train: pd.DataFrame,
    X_val: Optional[pd.DataFrame],
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, List[PipelineStep], Dict[str, Any], Dict[str, Any]]:
    """Strictly fits pipeline transformers EXCLUSIVELY on X_train, then applies transform to X_train, X_val, and X_test."""
    X_train_res = X_train.copy()
    X_val_res = X_val.copy() if X_val is not None else None
    X_test_res = X_test.copy()

    tracker = FeatureLineageTracker()
    fitted_params_summary: Dict[str, Any] = {}

    for col in X_train_res.columns:
        tracker.record_passthrough(col)

    for step in steps:
        stype = step.step_type

        # 1. SELECTION STEP
        if stype == "selection":
            selected = step.target_columns
            X_train_res = X_train_res[[c for c in selected if c in X_train_res.columns]]
            if X_val_res is not None:
                X_val_res = X_val_res[[c for c in selected if c in X_val_res.columns]]
            X_test_res = X_test_res[[c for c in selected if c in X_test_res.columns]]

        # 2. DATETIME STEP
        elif stype == "datetime":
            dt_ext = DatetimeExtractor(step.target_columns)
            dt_ext.fit(X_train_res, step.target_columns)
            
            X_train_res = dt_ext.transform(X_train_res)
            if X_val_res is not None:
                X_val_res = dt_ext.transform(X_val_res)
            X_test_res = dt_ext.transform(X_test_res)

            step.learned_parameters = {"extracted_features": dt_ext.extracted_features}
            fitted_params_summary["datetime"] = dt_ext.extracted_features

        # 3. IMPUTATION STEP
        elif stype == "imputation":
            strategies = step.parameters.get("strategies", {})
            imp = MLImputer(strategies)
            # FIT EXCLUSIVELY ON TRAIN
            imp.fit(X_train_res, step.target_columns)

            X_train_res = imp.transform(X_train_res)
            if X_val_res is not None:
                X_val_res = imp.transform(X_val_res)
            X_test_res = imp.transform(X_test_res)

            step.learned_parameters = imp.learned_params
            fitted_params_summary["imputers"] = imp.learned_params

        # 4. FEATURE ENGINEERING STEP
        elif stype == "feature_engineering":
            specs_data = step.parameters.get("specs", [])
            specs = [FeatureEngineeringSpec(**sd) for sd in specs_data]
            fe = FeatureEngineer(specs)
            fe.fit(X_train_res, specs)

            X_train_res = fe.transform(X_train_res)
            if X_val_res is not None:
                X_val_res = fe.transform(X_val_res)
            X_test_res = fe.transform(X_test_res)

            for s in specs:
                tracker.record_transformation(s.name, [s.col1, s.col2], s.operation, s.parameters)

        # 5. ENCODING STEP
        elif stype == "encoding":
            encodings = step.parameters.get("encodings", {})
            encoder = CategoricalEncoder(encodings)
            # FIT EXCLUSIVELY ON TRAIN
            encoder.fit(X_train_res, step.target_columns)

            X_train_res = encoder.transform(X_train_res)
            if X_val_res is not None:
                X_val_res = encoder.transform(X_val_res)
            X_test_res = encoder.transform(X_test_res)

            step.learned_parameters = encoder.learned_params
            fitted_params_summary["encoders"] = encoder.learned_params

        # 6. SCALING STEP
        elif stype == "scaling":
            scalers = step.parameters.get("scalers", {})
            scaler = NumericalScaler(scalers)
            # FIT EXCLUSIVELY ON TRAIN
            scaler.fit(X_train_res, step.target_columns)

            X_train_res = scaler.transform(X_train_res)
            if X_val_res is not None:
                X_val_res = scaler.transform(X_val_res)
            X_test_res = scaler.transform(X_test_res)

            step.learned_parameters = scaler.learned_params
            fitted_params_summary["scalers"] = scaler.learned_params

    # Ensure Feature Schema & Feature Order Stability across splits
    final_cols = list(X_train_res.columns)
    X_train_res = X_train_res[final_cols]
    if X_val_res is not None:
        # Re-index X_val to guarantee identical columns & ordering
        X_val_res = X_val_res.reindex(columns=final_cols, fill_value=0)
    X_test_res = X_test_res.reindex(columns=final_cols, fill_value=0)

    return X_train_res, X_val_res, X_test_res, steps, fitted_params_summary, tracker.get_lineage()
