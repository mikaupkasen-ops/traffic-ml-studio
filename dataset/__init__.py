"""Dataset package for Traffic Intersection Prediction (v1.2.0)."""
from .dataset_importer import (
    detect_file_format,
    load_csv,
    load_excel,
    load_dataset,
    inspect_dataset,
    get_dataset_metadata,
)
from .generate_dataset import generate_synthetic_traffic_data
from .schema_mapper import (
    STANDARD_FEATURE_COLUMNS,
    STANDARD_TARGET_COLUMNS,
    ALL_STANDARD_COLUMNS,
    STANDARD_UNITS,
    normalize_column_name,
    suggest_column_mapping,
    validate_mapping,
    apply_mapping,
    validate_units,
    generate_compatibility_report,
    get_mapping_report,
)
from .user_model_trainer import UserModelTrainer, UserTrainingResult, safe_regression_metrics, detect_time_columns
from .user_prediction_engine import UserPredictionEngine, DualInferenceResult, detect_out_of_domain_rows
from .user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace, ScenarioAnalysisResult

__all__ = [
    "detect_file_format",
    "load_csv",
    "load_excel",
    "load_dataset",
    "inspect_dataset",
    "get_dataset_metadata",
    "generate_synthetic_traffic_data",
    "STANDARD_FEATURE_COLUMNS",
    "STANDARD_TARGET_COLUMNS",
    "ALL_STANDARD_COLUMNS",
    "STANDARD_UNITS",
    "normalize_column_name",
    "suggest_column_mapping",
    "validate_mapping",
    "apply_mapping",
    "validate_units",
    "generate_compatibility_report",
    "get_mapping_report",
    "UserModelTrainer",
    "UserTrainingResult",
    "safe_regression_metrics",
    "detect_time_columns",
    "UserPredictionEngine",
    "DualInferenceResult",
    "detect_out_of_domain_rows",
    "UserDatasetPipeline",
    "UserSessionWorkspace",
    "ScenarioAnalysisResult",
]
