"""Automated Tests for Fix B: Mathematical Alignment of Red Time and Residuals (10 Verification Checks)."""

from pathlib import Path
import pandas as pd
import pytest

from preprocessing.preprocessing import TrafficInputTransformer
from ui.components import compute_derived_signal_features
from ui.model_evaluation import compute_model_residuals


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def predictions_df():
    """Load actual test set predictions artifact."""
    csv_path = PROJECT_ROOT / "results" / "predictions" / "test_set_predictions.csv"
    assert csv_path.exists(), f"Artifact not found at {csv_path}"
    return pd.read_csv(csv_path)


def test_01_red_time_formula_matches_generator():
    """1. Test that Red_Time derivation satisfies physical balance C = g + r + L."""
    cycle_time = 90.0
    green_time = 40.0
    lost_time = 4.5

    r, lam, is_valid, err = compute_derived_signal_features(
        cycle_time=cycle_time,
        effective_green=green_time,
        lost_time=lost_time,
    )

    assert is_valid is True
    assert err is None
    # r = C - g - L = 90.0 - 40.0 - 4.5 = 45.5s
    assert pytest.approx(45.5, abs=0.05) == r
    # lam = g / C = 40.0 / 90.0 = 0.444
    assert pytest.approx(0.444, abs=0.001) == lam
    # Exact balance verification
    assert pytest.approx(cycle_time, abs=0.05) == (green_time + r + lost_time)


def test_02_red_time_non_negative():
    """2. Test that derived Red_Time is strictly non-negative for all feasible configurations."""
    test_cases = [
        (60.0, 20.0, 3.0),
        (90.0, 45.0, 4.5),
        (120.0, 60.0, 6.0),
        (150.0, 70.0, 5.0),
    ]
    for c, g, l in test_cases:
        r, lam, is_valid, err = compute_derived_signal_features(c, g, l)
        assert is_valid is True
        assert r > 0, f"Red time must be positive, got {r} for C={c}, g={g}, L={l}"
        assert 0 < lam < 1.0


def test_03_invalid_cycle_timing_rejected():
    """3. Test that invalid cycle timing inputs (g + L >= C or negative values) are rejected."""
    # Case 1: Green + Lost >= Cycle (resulting in negative or zero red time)
    r, lam, is_valid, err = compute_derived_signal_features(
        cycle_time=90.0,
        effective_green=86.0,
        lost_time=5.0,  # 86 + 5 = 91 > 90
    )
    assert is_valid is False
    assert "melebihi atau sama dengan Waktu siklus" in err
    assert r == 0.0

    # Case 2: Negative cycle time
    r2, lam2, is_valid2, err2 = compute_derived_signal_features(-90.0, 30.0, 4.0)
    assert is_valid2 is False
    assert "Cycle_Time" in err2

    # Case 3: Negative lost time
    r3, lam3, is_valid3, err3 = compute_derived_signal_features(90.0, 30.0, -4.0)
    assert is_valid3 is False
    assert "Lost_Time" in err3


def test_04_menu3_and_menu4_consistent_derivation():
    """4. Test that Menu 3 and Menu 4 share exact identical derivation logic via compute_derived_signal_features."""
    from ui.traffic_prediction import compute_derived_signal_features as m3_func
    from ui.model_comparison import compute_derived_signal_features as m4_func

    # Both imported functions must be identical
    assert m3_func is compute_derived_signal_features
    assert m4_func is compute_derived_signal_features

    # Test identical outputs across sample inputs
    res3 = m3_func(90.0, 40.0, 4.5)
    res4 = m4_func(90.0, 40.0, 4.5)
    assert res3 == res4


def test_05_eight_feature_structure_preserved_for_model():
    """5. Test that the 8-variable feature schema required by the model is strictly preserved."""
    expected_features = TrafficInputTransformer.DEFAULT_FEATURES
    assert len(expected_features) == 8

    # Ensure Lost_Time is NOT in the feature schema
    assert "Lost_Time" not in expected_features

    # Sample input dictionary prepared for prediction
    cycle = 90.0
    green = 40.0
    lost = 4.5
    r, lam, valid, _ = compute_derived_signal_features(cycle, green, lost)

    sample_dict = {
        "Traffic_Volume": 850.0,
        "Capacity": 1000.0,
        "Degree_of_Saturation": 0.85,
        "Cycle_Time": cycle,
        "Effective_Green_Time": green,
        "Red_Time": r,
        "Green_Ratio": lam,
        "Approach_Lanes": 2,
    }

    # Verify every key matches expected features
    for feat in expected_features:
        assert feat in sample_dict
    assert len(sample_dict) == 8


def test_06_residual_computed_as_actual_minus_predicted(predictions_df):
    """6. Test that residuals are strictly computed as Actual - Predicted (e = y - y_hat)."""
    res_delay = compute_model_residuals(predictions_df, target="Delay")
    rf_res = res_delay["rf_residuals"]
    xgb_res = res_delay["xgb_residuals"]

    # Verify element-wise Actual - Predicted
    expected_rf_delay_res = predictions_df["Actual_Delay"] - predictions_df["Predicted_Delay_RF"]
    expected_xgb_delay_res = predictions_df["Actual_Delay"] - predictions_df["Predicted_Delay_XGB"]

    pd.testing.assert_series_equal(rf_res, expected_rf_delay_res)
    pd.testing.assert_series_equal(xgb_res, expected_xgb_delay_res)


def test_07_positive_residual_indicates_underestimation():
    """7. Test mathematical property: positive residual e > 0 means Actual > Predicted (Underestimation)."""
    # Create mock observation where Actual > Predicted
    mock_df = pd.DataFrame({
        "Actual_Delay": [50.0],
        "Predicted_Delay_RF": [42.0],
        "Predicted_Delay_XGB": [45.0],
    })
    res_out = compute_model_residuals(mock_df, target="Delay")
    assert res_out["rf_residuals"].iloc[0] == +8.0
    assert res_out["xgb_residuals"].iloc[0] == +5.0
    # Positive residual: model under-predicted the real delay
    assert res_out["rf_residuals"].iloc[0] > 0
    assert mock_df["Actual_Delay"].iloc[0] > mock_df["Predicted_Delay_RF"].iloc[0]


def test_08_negative_residual_indicates_overestimation():
    """8. Test mathematical property: negative residual e < 0 means Actual < Predicted (Overestimation)."""
    # Create mock observation where Actual < Predicted
    mock_df = pd.DataFrame({
        "Actual_Delay": [35.0],
        "Predicted_Delay_RF": [42.0],
        "Predicted_Delay_XGB": [40.0],
    })
    res_out = compute_model_residuals(mock_df, target="Delay")
    assert res_out["rf_residuals"].iloc[0] == -7.0
    assert res_out["xgb_residuals"].iloc[0] == -5.0
    # Negative residual: model over-predicted the real delay
    assert res_out["rf_residuals"].iloc[0] < 0
    assert mock_df["Actual_Delay"].iloc[0] < mock_df["Predicted_Delay_RF"].iloc[0]


def test_09_all_four_combinations_correct_residuals(predictions_df):
    """9. Test residual computation across all 4 combinations (RF/XGB Delay and RF/XGB Queue)."""
    # 1 & 2: Delay combinations
    res_delay = compute_model_residuals(predictions_df, target="Delay")
    assert len(res_delay["rf_residuals"]) == 300
    assert len(res_delay["xgb_residuals"]) == 300
    assert "detik/smp" in res_delay["unit"]

    # 3 & 4: Queue Length combinations
    res_queue = compute_model_residuals(predictions_df, target="Queue_Length")
    assert len(res_queue["rf_residuals"]) == 300
    assert len(res_queue["xgb_residuals"]) == 300
    assert "meter" in res_queue["unit"]

    expected_rf_queue = predictions_df["Actual_Queue_Length"] - predictions_df["Predicted_Queue_RF"]
    expected_xgb_queue = predictions_df["Actual_Queue_Length"] - predictions_df["Predicted_Queue_XGB"]
    pd.testing.assert_series_equal(res_queue["rf_residuals"], expected_rf_queue)
    pd.testing.assert_series_equal(res_queue["xgb_residuals"], expected_xgb_queue)


def test_10_historical_evaluation_artifacts_unchanged():
    """10. Test that test_set_predictions.csv and baseline metrics files were not modified."""
    preds_file = PROJECT_ROOT / "results" / "predictions" / "test_set_predictions.csv"
    assert preds_file.exists()
    assert preds_file.stat().st_size == 24235

    base_file = PROJECT_ROOT / "results" / "metrics" / "model_comparison.csv"
    assert base_file.exists()
    assert base_file.stat().st_size == 595
