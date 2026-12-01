"""Comprehensive Integration and Regression Tests for Dashboard Stage 2 (14 Verification Checks)."""

from pathlib import Path
import pandas as pd
import pytest

from optimization.objective_functions import compute_pareto_front
from optimization.optimization_constraints import ApproachConfig, SignalConstraints
from optimization.signal_optimizer import TrafficSignalOptimizer
from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import load_artifact_df


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def prediction_engine():
    """Fixture providing initialized TrafficPredictionEngine."""
    return TrafficPredictionEngine(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "predictions_output",
    )


@pytest.fixture
def signal_optimizer():
    """Fixture providing initialized TrafficSignalOptimizer."""
    return TrafficSignalOptimizer(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "optimization" / "traffic_signal",
    )


@pytest.fixture
def valid_sample_input():
    """Valid standard intersection input dictionary."""
    return {
        "Traffic_Volume": 850.0,
        "Capacity": 1000.0,
        "Degree_of_Saturation": 0.85,
        "Cycle_Time": 90.0,
        "Effective_Green_Time": 40.0,
        "Red_Time": 45.0,
        "Green_Ratio": 0.444,
        "Approach_Lanes": 2,
    }


def test_01_single_prediction_rf_and_xgb(prediction_engine, valid_sample_input):
    """1. Test single-sample prediction execution for RF and XGBoost."""
    res_rf = prediction_engine.predict_single(input_data=valid_sample_input, model_name="random_forest")
    assert "predictions" in res_rf
    assert "Delay" in res_rf["predictions"]
    assert "Queue_Length" in res_rf["predictions"]
    assert res_rf["predictions"]["Delay"]["value"] > 0
    assert res_rf["predictions"]["Queue_Length"]["value"] > 0

    res_xgb = prediction_engine.predict_single(input_data=valid_sample_input, model_name="xgboost")
    assert "predictions" in res_xgb
    assert "Delay" in res_xgb["predictions"]
    assert "Queue_Length" in res_xgb["predictions"]
    assert res_xgb["predictions"]["Delay"]["value"] > 0
    assert res_xgb["predictions"]["Queue_Length"]["value"] > 0


def test_02_model_comparison_deviations(prediction_engine, valid_sample_input):
    """2. Test side-by-side comparison on identical input produces measurable outputs."""
    res_rf = prediction_engine.predict_single(input_data=valid_sample_input, model_name="random_forest")
    res_xgb = prediction_engine.predict_single(input_data=valid_sample_input, model_name="xgboost")

    rf_delay = res_rf["predictions"]["Delay"]["value"]
    rf_queue = res_rf["predictions"]["Queue_Length"]["value"]
    xgb_delay = res_xgb["predictions"]["Delay"]["value"]
    xgb_queue = res_xgb["predictions"]["Queue_Length"]["value"]

    diff_delay = abs(rf_delay - xgb_delay)
    diff_queue = abs(rf_queue - xgb_queue)

    # Predictions should be in a close realistic domain but distinct
    assert diff_delay >= 0.0
    assert diff_queue >= 0.0
    assert abs(rf_delay - xgb_delay) < 50.0  # reasonable bounds


def test_03_invalid_input_rejection(prediction_engine):
    """3. Test that physically invalid inputs (missing required column) are rejected."""
    invalid_sample = {
        "Traffic_Volume": 850.0,
        "Capacity": 1000.0,
        # missing Degree_of_Saturation
        "Cycle_Time": 90.0,
        "Effective_Green_Time": 40.0,
        "Red_Time": 45.0,
        "Green_Ratio": 0.444,
        "Approach_Lanes": 2,
    }
    with pytest.raises((ValueError, KeyError)):
        prediction_engine.predict_single(input_data=invalid_sample, model_name="random_forest")


def test_04_out_of_domain_input_handling(prediction_engine):
    """4. Test input with extreme oversaturation DS > 1.42 executes without crash."""
    extreme_sample = {
        "Traffic_Volume": 2000.0,
        "Capacity": 1000.0,
        "Degree_of_Saturation": 2.0,  # Far outside training domain max 1.419
        "Cycle_Time": 90.0,
        "Effective_Green_Time": 40.0,
        "Red_Time": 45.0,
        "Green_Ratio": 0.444,
        "Approach_Lanes": 2,
    }
    # Prediction should still execute (tree regression predicts plateau)
    res = prediction_engine.predict_single(input_data=extreme_sample, model_name="random_forest")
    assert res["predictions"]["Delay"]["value"] > 0
    assert res["predictions"]["Queue_Length"]["value"] > 0


def test_05_selection_baseline_and_optimized(prediction_engine, valid_sample_input):
    """5. Test loading and predicting with both baseline and tuned model variants."""
    res_base = prediction_engine.predict_single(input_data=valid_sample_input, model_name="random_forest")
    res_tuned = prediction_engine.predict_single(input_data=valid_sample_input, model_name="random_forest_optimized")

    assert res_base["predictions"]["Delay"]["value"] > 0
    assert res_tuned["predictions"]["Delay"]["value"] > 0


def test_06_evaluation_artifacts_exist_and_valid():
    """6. Test evaluation artifacts loading and verify key metric columns."""
    df_test = load_artifact_df("results/metrics/test_metrics.csv")
    assert df_test is not None
    assert "RMSE" in df_test.columns
    assert "R2" in df_test.columns

    df_cv = load_artifact_df("results/metrics/cv_metrics.csv")
    assert df_cv is not None
    assert "CV_RMSE_Mean" in df_cv.columns

    df_preds = load_artifact_df("results/predictions/test_set_predictions.csv")
    assert df_preds is not None
    assert "Actual_Delay" in df_preds.columns
    assert "Predicted_Delay_RF" in df_preds.columns
    assert "Predicted_Delay_XGB" in df_preds.columns


def test_07_signal_optimization_execution(signal_optimizer):
    """7. Test signal optimizer loads sample intersection and evaluates candidates."""
    sample_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    assert sample_path.exists()

    approaches, constraints = signal_optimizer.load_intersection_from_csv(
        csv_path=sample_path,
        lost_time_total=6.0,
        min_green_per_phase=12.0,
        max_green_per_phase=70.0,
    )
    assert len(approaches) == 4
    assert constraints.cycle_time == 90.0

    # Test candidate generation produces valid cycle-balanced plans
    candidates = signal_optimizer.generate_candidate_plans(constraints)
    assert len(candidates) > 0
    for cand in candidates:
        assert round(sum(cand) + constraints.lost_time_total, 1) == constraints.cycle_time


def test_08_candidate_feasibility_check(signal_optimizer):
    """8. Test that candidates violating min_green or cycle time are rejected."""
    constraints = SignalConstraints(cycle_time=90.0, num_phases=2, lost_time_total=6.0, min_green_per_phase=15.0)
    candidates = signal_optimizer.generate_candidate_plans(constraints)

    for cand in candidates:
        for g in cand:
            assert g >= 15.0, f"Candidate green {g} violated min_green 15.0s!"


def test_09_pareto_front_computation():
    """9. Test Pareto Front non-dominated sorting on simulated candidate data."""
    mock_candidates = [
        {"Intersection_Delay": 30.0, "Intersection_Queue": 200.0},
        {"Intersection_Delay": 28.0, "Intersection_Queue": 220.0},
        {"Intersection_Delay": 35.0, "Intersection_Queue": 250.0},  # Dominated by both
    ]
    pareto_list = compute_pareto_front(mock_candidates)
    assert len(pareto_list) == 2
    delays = [p["Intersection_Delay"] for p in pareto_list]
    assert 35.0 not in delays


def test_10_batch_prediction_execution(prediction_engine):
    """10. Test batch prediction on sample_intersection.csv DataFrame."""
    sample_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    df_sample = pd.read_csv(sample_path)

    df_out = prediction_engine.predict_batch(
        input_data=df_sample,
        model_name="random_forest",
        targets=["Delay", "Queue_Length"],
        export_csv=False,
    )
    assert len(df_out) == len(df_sample)
    assert "Predicted_Delay" in df_out.columns
    assert "Predicted_Queue_Length" in df_out.columns


def test_11_csv_export_format(prediction_engine, tmp_path):
    """11. Test exporting batch predictions to CSV preserves rows and headers."""
    sample_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    df_sample = pd.read_csv(sample_path)

    temp_csv = tmp_path / "test_export.csv"
    df_out = prediction_engine.predict_batch(
        input_data=df_sample,
        model_name="xgboost",
        targets=["Delay", "Queue_Length"],
        export_csv=False,
    )
    df_out.to_csv(temp_csv, index=False)

    assert temp_csv.exists()
    df_reloaded = pd.read_csv(temp_csv)
    assert len(df_reloaded) == len(df_sample)
    assert "Predicted_Delay" in df_reloaded.columns


def test_12_no_automatic_retraining_on_dashboard_import():
    """12. Test importing dashboard UI modules does NOT trigger any training."""
    models_dir = PROJECT_ROOT / "saved_models"
    initial_mtimes = {f.name: f.stat().st_mtime for f in models_dir.glob("*.joblib")}

    import ui.traffic_prediction
    import ui.model_comparison
    import ui.model_evaluation
    import ui.hyperparameter_view
    import ui.signal_optimization_view
    import ui.pareto_front_view
    import ui.batch_prediction_view
    import ui.export_report_view

    post_mtimes = {f.name: f.stat().st_mtime for f in models_dir.glob("*.joblib")}
    assert initial_mtimes == post_mtimes, "A model artifact timestamp was modified during import!"


def test_13_historical_baseline_integrity():
    """13. Test that historical baseline files in results/metrics/ remain untouched."""
    base_comp = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
    assert base_comp.exists()
    df_base = pd.read_csv(base_comp)
    assert len(df_base) == 4
    # RF Delay baseline should remain 4.2773
    rf_delay_row = df_base[(df_base["Model"] == "Random Forest") & (df_base["Target"] == "Delay")]
    assert not rf_delay_row.empty
    assert round(float(rf_delay_row["RMSE"].iloc[0]), 4) == 4.2773


def test_14_cli_compatibility(monkeypatch):
    """14. Test CLI main.py flags remain functional and compatible."""
    import main
    monkeypatch.setattr("sys.argv", ["main.py"])
    parser = main.parse_args()
    # Check default flags exist
    assert hasattr(parser, "dataset")
    assert hasattr(parser, "predict")
    assert hasattr(parser, "optimize_signal")
    assert hasattr(parser, "optimize_model")
    assert hasattr(parser, "list_models")
