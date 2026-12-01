"""Unit and Integration Tests for Traffic Intersection Prediction Dashboard (Stage 1)."""

from pathlib import Path
import pandas as pd
import pytest

from dataset.schema_mapper import generate_compatibility_report, suggest_column_mapping
from ui.components import (
    get_available_datasets_info,
    get_saved_models_summary,
    load_artifact_df,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_01_dashboard_modules_importable():
    """1. Test that all dashboard modules can be imported cleanly without error."""
    import app
    import ui
    import ui.components
    import ui.dataset_explorer
    import ui.overview

    assert app is not None
    assert ui.__version__ == "1.5.0"


def test_02_get_available_datasets_info():
    """2. Test scanning of actual datasets available on disk."""
    datasets = get_available_datasets_info()
    assert len(datasets) >= 2

    filenames = [d["Filename"] for d in datasets]
    assert "dummy_traffic.csv" in filenames
    assert "sample_intersection.csv" in filenames

    # Verify dummy_traffic.csv dimensions
    dummy_info = next(d for d in datasets if d["Filename"] == "dummy_traffic.csv")
    assert dummy_info["Rows"] == 1500
    assert dummy_info["Columns"] == 10
    assert "Traffic_Volume" in dummy_info["Column_List"]
    assert "Delay" in dummy_info["Column_List"]
    assert "Queue_Length" in dummy_info["Column_List"]


def test_03_get_saved_models_summary():
    """3. Test retrieval of saved models metadata without unpickling heavy objects."""
    models = get_saved_models_summary()
    assert len(models) >= 4

    algorithms = {m["Algorithm"] for m in models}
    assert "Random Forest" in algorithms
    assert "XGBoost" in algorithms

    targets = {m["Target"] for m in models}
    assert "Delay" in targets
    assert "Queue_Length" in targets

    # Ensure metadata has test RMSE and R2
    for m in models:
        assert "Test_RMSE" in m
        assert "Test_R2" in m
        assert "Joblib_File" in m


def test_04_load_artifact_df_valid_and_missing():
    """4. Test loading valid official artifacts and graceful handling of nonexistent files."""
    df_comp = load_artifact_df("results/metrics/model_comparison.csv")
    assert df_comp is not None
    assert isinstance(df_comp, pd.DataFrame)
    assert not df_comp.empty

    df_missing = load_artifact_df("results/nonexistent_folder/missing_file.csv")
    assert df_missing is None


def test_05_dataset_compatibility_integration():
    """5. Test dataset explorer compatibility check integration with dummy_traffic.csv."""
    dummy_path = PROJECT_ROOT / "dataset" / "dummy_traffic.csv"
    df = pd.read_csv(dummy_path)

    report = generate_compatibility_report(df)
    assert report["status"] == "FULLY COMPATIBLE"
    assert len(report["available_features"]) == 8
    assert len(report["available_targets"]) == 2

    mapping_res = suggest_column_mapping(df.columns)
    mapping = mapping_res["standard_to_raw"]
    for std_feature in ["Traffic_Volume", "Capacity", "Degree_of_Saturation", "Cycle_Time"]:
        assert std_feature in mapping
        assert mapping[std_feature] == std_feature


def test_06_incompatible_dataset_handling():
    """6. Test that an incompatible uploaded dataset is detected cleanly without errors."""
    df_invalid = pd.DataFrame({"random_col_1": [1, 2], "random_col_2": [3, 4]})
    report = generate_compatibility_report(df_invalid)

    assert report["status"] == "NOT COMPATIBLE"
    assert len(report["available_features"]) == 0
    assert len(report["available_targets"]) == 0


def test_07_dashboard_does_not_mutate_saved_models():
    """7. Test that reading dashboard info does NOT overwrite or mutate saved models."""
    models_dir = PROJECT_ROOT / "saved_models"
    initial_files = sorted([f.name for f in models_dir.glob("*.*")])

    # Call all dashboard inspection helpers
    _ = get_available_datasets_info()
    _ = get_saved_models_summary()
    _ = load_artifact_df("results/metrics/model_comparison.csv")

    post_files = sorted([f.name for f in models_dir.glob("*.*")])
    assert initial_files == post_files, "Saved models directory was mutated!"
