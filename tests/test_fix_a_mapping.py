"""Automated Tests for Fix A: Artifact Mapping and Runtime Compatibility (8 Verification Checks)."""

from pathlib import Path
import pandas as pd
import pytest

from ui.components import get_saved_models_summary, load_artifact_df
from ui.hyperparameter_view import (
    extract_best_parameters_dict,
    get_hyperparameter_combos,
    prepare_delta_plot_data,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def evaluation_comparison_df():
    """Load actual evaluation_comparison.csv artifact."""
    csv_path = PROJECT_ROOT / "results" / "optimization" / "hyperparameter" / "evaluation_comparison.csv"
    assert csv_path.exists(), f"Artifact not found at {csv_path}"
    return pd.read_csv(csv_path)


def test_01_hyperparameter_csv_processing_no_key_error(evaluation_comparison_df):
    """1. Test Menu Hyperparameter data preparation processes CSV without KeyError."""
    df_plot = prepare_delta_plot_data(evaluation_comparison_df)
    assert df_plot is not None
    assert isinstance(df_plot, pd.DataFrame)
    assert len(df_plot) == 4
    assert "Kombinasi" in df_plot.columns
    assert "RMSE Delta (%)" in df_plot.columns
    assert "Status" in df_plot.columns
    assert "Color" in df_plot.columns


def test_02_delta_plot_uses_rmse_improvement_pct(evaluation_comparison_df):
    """2. Test delta chart logic correctly extracts RMSE_Improvement_Pct column."""
    df_plot = prepare_delta_plot_data(evaluation_comparison_df)

    actual_deltas = [
        float(str(v).replace("%", "").replace("+", "").strip())
        for v in evaluation_comparison_df["RMSE_Improvement_Pct"]
    ]
    extracted_deltas = df_plot["RMSE Delta (%)"].tolist()

    for act, ext in zip(actual_deltas, extracted_deltas):
        assert pytest.approx(act, abs=1e-4) == ext

    # Specifically check RF Queue Length is negative (regressed)
    rf_queue_plot = df_plot[df_plot["Kombinasi"].str.contains("Queue") & df_plot["Kombinasi"].str.contains("Forest")]
    assert not rf_queue_plot.empty
    assert rf_queue_plot.iloc[0]["RMSE Delta (%)"] < 0
    assert rf_queue_plot.iloc[0]["Status"] == "Regressed (-)"
    assert rf_queue_plot.iloc[0]["Color"] == "#ef4444"


def test_03_dropdown_model_combos_use_model_column(evaluation_comparison_df):
    """3. Test dropdown combination list is derived from Model and Target columns."""
    combos = get_hyperparameter_combos(evaluation_comparison_df)
    assert len(combos) == 4

    combo_list = combos.tolist()
    expected_combos = [
        "Random Forest — Delay",
        "Random Forest — Queue_Length",
        "XGBoost — Delay",
        "XGBoost — Queue_Length",
    ]
    for exp in expected_combos:
        assert exp in combo_list

    # Test extracting best parameters dict for each combo
    for idx, row in evaluation_comparison_df.iterrows():
        raw_params = row.get("Best_Parameters")
        params_dict = extract_best_parameters_dict(raw_params)
        assert isinstance(params_dict, dict)
        assert len(params_dict) > 0


def test_04_saved_models_summary_reads_baseline_metadata():
    """4. Test model inventory reads baseline metadata correctly from evaluation_metrics."""
    models = get_saved_models_summary()
    assert len(models) >= 8

    # Verify all 8 active production models (4 baseline + 4 optimized) are discovered
    discovered_files = {m["Joblib_File"] for m in models}
    required_active_models = {
        "synthetic_random_forest_delay.joblib",
        "synthetic_random_forest_queue_length.joblib",
        "synthetic_xgboost_delay.joblib",
        "synthetic_xgboost_queue_length.joblib",
        "synthetic_random_forest_delay_optimized.joblib",
        "synthetic_random_forest_queue_length_optimized.joblib",
        "synthetic_xgboost_delay_optimized.joblib",
        "synthetic_xgboost_queue_length_optimized.joblib",
    }
    assert required_active_models.issubset(discovered_files)

    # Check synthetic Random Forest Delay baseline
    rf_base = next((m for m in models if m["Joblib_File"] == "synthetic_random_forest_delay.joblib"), None)
    assert rf_base is not None
    assert rf_base["Algorithm"] == "Random Forest"
    assert rf_base["Target"] == "Delay"
    assert rf_base["Variant"] == "Baseline"
    assert rf_base["Source"] == "synthetic"
    assert rf_base["Metadata_Status"] == "Available"
    assert pytest.approx(4.2773, abs=1e-4) == rf_base["Test_RMSE"]
    assert pytest.approx(0.9932, abs=1e-4) == rf_base["Test_R2"]


def test_05_saved_models_summary_reads_optimized_metadata():
    """5. Test model inventory reads tuned metadata correctly from test_metrics."""
    models = get_saved_models_summary()

    # Check synthetic Random Forest Delay optimized
    rf_opt = next((m for m in models if m["Joblib_File"] == "synthetic_random_forest_delay_optimized.joblib"), None)
    assert rf_opt is not None
    assert rf_opt["Algorithm"] == "Random Forest"
    assert rf_opt["Target"] == "Delay"
    assert rf_opt["Variant"] == "Optimized (Tuned)"
    assert rf_opt["Source"] == "synthetic"
    assert rf_opt["Metadata_Status"] == "Available"
    assert pytest.approx(4.1900, abs=1e-4) == rf_opt["Test_RMSE"]
    assert pytest.approx(0.9935, abs=1e-4) == rf_opt["Test_R2"]


def test_06_saved_models_summary_handles_missing_json_gracefully(tmp_path, monkeypatch):
    """6. Test model inventory does not fail and flags missing JSON companion files."""
    import ui.components as ui_components

    fake_models_dir = tmp_path / "saved_models"
    fake_models_dir.mkdir(parents=True, exist_ok=True)
    legacy_files = [
        "random_forest_delay.joblib",
        "random_forest_queue.joblib",
        "xgboost_delay.joblib",
        "xgboost_queue.joblib",
    ]
    for lf in legacy_files:
        (fake_models_dir / lf).write_bytes(b"placeholder-joblib-without-json")

    monkeypatch.setattr(ui_components, "PROJECT_ROOT", tmp_path)
    models = get_saved_models_summary()
    assert len(models) == 4

    for lf in legacy_files:
        model_entry = next((m for m in models if m["Joblib_File"] == lf), None)
        assert model_entry is not None
        assert model_entry["Metadata_Status"] == "Missing"
        assert model_entry["Variant"] == "Legacy"


def test_07_missing_metrics_are_none_not_invented_numbers(tmp_path, monkeypatch):
    """7. Test that models without metadata have None for Test_RMSE and Test_R2 (no fake numbers)."""
    import ui.components as ui_components

    fake_models_dir = tmp_path / "saved_models"
    fake_models_dir.mkdir(parents=True, exist_ok=True)
    for lf in ["random_forest_delay.joblib", "xgboost_queue.joblib"]:
        (fake_models_dir / lf).write_bytes(b"placeholder-joblib-without-json")

    monkeypatch.setattr(ui_components, "PROJECT_ROOT", tmp_path)
    models = get_saved_models_summary()
    missing_models = [m for m in models if m["Metadata_Status"] == "Missing"]
    assert len(missing_models) == 2

    for mm in missing_models:
        assert mm["Test_RMSE"] is None, f"Expected None for missing RMSE, got {mm['Test_RMSE']}"
        assert mm["Test_R2"] is None, f"Expected None for missing R2, got {mm['Test_R2']}"


def test_08_overview_tuning_table_columns(evaluation_comparison_df):
    """8. Test Overview tuning table column selection matches actual CSV columns."""
    desired_cols = [
        "Model",
        "Target",
        "Baseline_RMSE",
        "Optimized_RMSE",
        "Baseline_R2",
        "Optimized_R2",
        "RMSE_Improvement_Pct",
        "Verdict",
    ]
    cols_show = [c for c in desired_cols if c in evaluation_comparison_df.columns]

    assert len(cols_show) == 8
    assert "Model" in cols_show
    assert "RMSE_Improvement_Pct" in cols_show
    df_subset = evaluation_comparison_df[cols_show]
    assert len(df_subset) == 4
    assert df_subset["Model"].tolist() == ["Random Forest", "Random Forest", "XGBoost", "XGBoost"]
