"""Unit tests for simulation metrics reconciliation, delay populations, and phase-based Red_Time."""

import pandas as pd
import pytest

from simulation.simulation_config import SignalTimingPlan, create_simulation_config
from simulation.simulation_metrics import SimulationMetricsCalculator
from ui.components import compute_derived_signal_features
from optimization.optimization_constraints import ApproachConfig as OptApproachConfig, recompute_approach_performance


# =============================================================================
# 1. TESTS FOR DELAY POPULATIONS & OPERATIONAL DEFINITION
# =============================================================================

def test_delay_completed_vehicles():
    """1. Test that completed vehicles calculate delay strictly as (t_arr - t_dep) - t_free_flow."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    # Free flow time = 220 / 13.89 = 15.8387s (~15.84s)
    records = [
        {
            "id": "v_comp_1",
            "approach": "Northbound",
            "phase_id": 1,
            "depart_time": 10.0,
            "arrival_time": 35.84,  # Actual travel time = 25.84s -> Delay = 10.0s
            "arrived": True,
            "stopped_time_s": 8.0,
            "max_stopped_ahead": 1,
        },
        {
            "id": "v_comp_free",
            "approach": "Northbound",
            "phase_id": 1,
            "depart_time": 20.0,
            "arrival_time": 35.84,  # Actual travel time = 15.84s -> Delay = 0.0s
            "arrived": True,
            "stopped_time_s": 0.0,
            "max_stopped_ahead": 0,
        },
    ]
    summary = calc.compute_summary(records, duration_s=180.0, scenario_name="test_completed")
    assert summary["total_inflow"] == 2
    assert summary["total_outflow"] == 2
    assert summary["completion_rate_pct"] == 100.0
    assert summary["completed_mean_delay_s"] == pytest.approx(5.0, abs=0.1)
    assert summary["completed_mean_travel_time_s"] == pytest.approx(20.84, abs=0.1)


def test_delay_in_network_vehicles():
    """2. Test that uncompleted vehicles still in network calculate delay from elapsed time and position."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    # Simulation duration = 180s. Vehicle departed at t = 140s (elapsed = 40s)
    # Position = 138.9m (free-flow to pos = 138.9 / 13.89 = 10.0s)
    # Accumulated delay = 40.0 - 10.0 = 30.0s
    records = [
        {
            "id": "v_net_1",
            "approach": "Southbound",
            "phase_id": 1,
            "depart_time": 140.0,
            "arrival_time": None,
            "arrived": False,
            "pos": 138.9,
            "stopped_time_s": 25.0,
            "max_stopped_ahead": 2,
        }
    ]
    summary = calc.compute_summary(records, duration_s=180.0, scenario_name="test_in_net")
    assert summary["total_inflow"] == 1
    assert summary["total_outflow"] == 0
    assert summary["completion_rate_pct"] == 0.0
    assert summary["in_network_count"] == 1
    # Delay must be kinematic accumulated delay (30.0s) or at least stopped time (25.0s), never synthetic 12s!
    assert summary["in_network_mean_delay_s"] >= 25.0
    assert summary["in_network_mean_delay_s"] == pytest.approx(30.0, abs=0.5)


def test_delay_slow_vehicle_not_stopped():
    """3. Test that a vehicle that crawled without stopping (stopped_time=0) still registers deceleration delay."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    # Departed at t=0, traversed 111.12m in 20s (crawled at ~5.5 m/s without stopping)
    # Free flow time to 111.12m = 111.12 / 13.89 = 8.0s
    # Deceleration delay = 20.0 - 8.0 = 12.0s even though stopped_time_s is 0!
    records = [
        {
            "id": "v_slow_crawl",
            "approach": "Eastbound",
            "phase_id": 2,
            "depart_time": 0.0,
            "arrival_time": None,
            "arrived": False,
            "pos": 111.12,
            "stopped_time_s": 0.0,
            "max_stopped_ahead": 0,
        }
    ]
    summary = calc.compute_summary(records, duration_s=20.0, scenario_name="test_slow")
    assert summary["in_network_mean_delay_s"] == pytest.approx(12.0, abs=0.5)


def test_delay_stopped_at_red_light():
    """4. Test that a vehicle stopped at a red light accumulates stopped time."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    records = [
        {
            "id": "v_red_stop",
            "approach": "Westbound",
            "phase_id": 2,
            "depart_time": 100.0,
            "arrival_time": None,
            "arrived": False,
            "pos": 195.0,  # At stop line
            "stopped_time_s": 42.0,
            "max_stopped_ahead": 3,
        }
    ]
    summary = calc.compute_summary(records, duration_s=180.0, scenario_name="test_stopped")
    assert summary["mean_stopped_time_s"] == 42.0
    assert summary["in_network_mean_delay_s"] >= 42.0


def test_delay_unentered_vehicles_excluded():
    """5. Test that vehicles scheduled beyond simulation duration have 0 delay and do not distort metrics."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    records = [
        {
            "id": "v_future",
            "approach": "Northbound",
            "phase_id": 1,
            "depart_time": 190.0,  # Scheduled after duration 180s
            "arrival_time": None,
            "arrived": False,
            "pos": 0.0,
            "stopped_time_s": 0.0,
            "max_stopped_ahead": 0,
        }
    ]
    summary = calc.compute_summary(records, duration_s=180.0, scenario_name="test_future")
    assert summary["mean_delay_s"] == 0.0
    assert summary["total_outflow"] == 0


# =============================================================================
# 2. TESTS FOR PHASE-BASED RED_TIME CONSISTENCY
# =============================================================================

def test_red_time_baseline_phase_values():
    """6. Test Baseline Red_Time: C=90, g1=42, g2=42, y=3 -> r1=45, r2=45."""
    cycle = 90.0
    g1 = 42.0
    g2 = 42.0
    y = 3.0

    # Phase 1: r1 = C - g1 - y1
    r1, lam1, valid1, _ = compute_derived_signal_features(cycle, g1, lost_time=y)
    assert valid1 is True
    assert r1 == 45.0
    assert lam1 == round(42.0 / 90.0, 3)

    # Phase 2: r2 = C - g2 - y2
    r2, lam2, valid2, _ = compute_derived_signal_features(cycle, g2, lost_time=y)
    assert valid2 is True
    assert r2 == 45.0
    assert lam2 == round(42.0 / 90.0, 3)

    # Validate SignalTimingPlan dataclass properties
    plan = SignalTimingPlan(cycle_time=cycle, phase_1_green=g1, phase_2_green=g2, yellow_time=y)
    assert plan.phase_1_red == 45.0
    assert plan.phase_2_red == 45.0
    assert plan.validate_balance() is True


def test_red_time_optimized_phase_values():
    """7. Test Optimized Red_Time: C=90, g1=44, g2=40, y=3 -> r1=43, r2=47."""
    cycle = 90.0
    g1 = 44.0
    g2 = 40.0
    y = 3.0

    # Phase 1: r1 = C - g1 - y1 = 90 - 44 - 3 = 43.0s
    r1, lam1, valid1, _ = compute_derived_signal_features(cycle, g1, lost_time=y)
    assert valid1 is True
    assert r1 == 43.0
    assert lam1 == round(44.0 / 90.0, 3)

    # Phase 2: r2 = C - g2 - y2 = 90 - 40 - 3 = 47.0s
    r2, lam2, valid2, _ = compute_derived_signal_features(cycle, g2, lost_time=y)
    assert valid2 is True
    assert r2 == 47.0
    assert lam2 == round(40.0 / 90.0, 3)

    # Validate SignalTimingPlan dataclass properties
    plan = SignalTimingPlan(cycle_time=cycle, phase_1_green=g1, phase_2_green=g2, yellow_time=y)
    assert plan.phase_1_red == 43.0
    assert plan.phase_2_red == 47.0
    assert plan.validate_balance() is True

    # Validate recompute_approach_performance for both phases
    app_p1 = OptApproachConfig("App_P1", 1, 950.0, 1100.0, 0.864, cycle, 42.0, 45.0, 0.467, 2)
    perf_p1 = recompute_approach_performance(app_p1, new_green=44.0, cycle_time=cycle, lost_time_total=6.0)
    assert perf_p1["Red_Time"] == 43.0
    assert perf_p1["Effective_Green_Time"] == 44.0

    app_p2 = OptApproachConfig("App_P2", 2, 750.0, 1050.0, 0.714, cycle, 42.0, 45.0, 0.467, 2)
    perf_p2 = recompute_approach_performance(app_p2, new_green=40.0, cycle_time=cycle, lost_time_total=6.0)
    assert perf_p2["Red_Time"] == 47.0
    assert perf_p2["Effective_Green_Time"] == 40.0


# =============================================================================
# 3. TESTS FOR QUEUE LABELS & AGGREGATE DEFINITIONS
# =============================================================================

def test_queue_labels_and_aggregates():
    """8. Test that queue summary cleanly distinguishes approach-level vs aggregate intersection queues."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    records = [
        {"id": "v1", "approach": "Northbound", "phase_id": 1, "depart_time": 5.0, "arrival_time": 25.0, "arrived": True, "max_stopped_ahead": 2},
        {"id": "v2", "approach": "Southbound", "phase_id": 1, "depart_time": 5.0, "arrival_time": 25.0, "arrived": True, "max_stopped_ahead": 4},
        {"id": "v3", "approach": "Eastbound", "phase_id": 2, "depart_time": 5.0, "arrival_time": 25.0, "arrived": True, "max_stopped_ahead": 1},
        {"id": "v4", "approach": "Westbound", "phase_id": 2, "depart_time": 5.0, "arrival_time": 25.0, "arrived": True, "max_stopped_ahead": 3},
    ]
    summary = calc.compute_summary(records, duration_s=60.0, scenario_name="test_queue_labels")

    # Northbound max = 2*7.5 = 15m, mean = 6.8m
    # Southbound max = 4*7.5 = 30m, mean = 13.5m
    # Eastbound max = 1*7.5 = 7.5m, mean = 3.4m
    # Westbound max = 3*7.5 = 22.5m, mean = 10.1m
    # Aggregate sum of means = 6.8 + 13.5 + 3.4 + 10.1 = 33.8m
    # Aggregate sum of max = 15 + 30 + 7.5 + 22.5 = 75.0m
    assert "aggregate_mean_queue_m" in summary
    assert "aggregate_max_queue_m" in summary
    assert "mean_queue_per_approach_m" in summary

    assert summary["aggregate_mean_queue_m"] == pytest.approx(33.8, abs=0.2)
    assert summary["aggregate_max_queue_m"] == pytest.approx(75.0, abs=0.2)
    assert summary["mean_queue_per_approach_m"] == pytest.approx(33.8 / 4.0, abs=0.2)

    # Check DataFrame column naming in approach_summary_df
    df = summary["approach_summary_df"]
    assert "Rata-rata Antrean Pendekat (m)" in df.columns
    assert "Antrean Maksimum Pendekat (m)" in df.columns
    # Ensure neither column implies total intersection
    assert "Total Antrean" not in df.columns[6]


# =============================================================================
# 4. TESTS FOR DELAY POPULATION DISTINCTION & MODEL FEATURES INTEGRITY
# =============================================================================

def test_delay_distinction_completed_vs_in_network_populations():
    """9. Test that completed and in-network delays are distinguished and pooled correctly."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    # 2 completed vehicles: travel_time 25.84s (delay 10.0s) and 35.84s (delay 20.0s) -> mean = 15.0s
    # 1 in-network vehicle: departed 150s, pos 138.9m at duration 180s (elapsed 30s, ff 10s) -> delay = 20.0s
    records = [
        {"id": "c1", "approach": "Northbound", "phase_id": 1, "depart_time": 0.0, "arrival_time": 25.84, "arrived": True, "stopped_time_s": 5.0, "max_stopped_ahead": 1},
        {"id": "c2", "approach": "Northbound", "phase_id": 1, "depart_time": 0.0, "arrival_time": 35.84, "arrived": True, "stopped_time_s": 15.0, "max_stopped_ahead": 1},
        {"id": "net1", "approach": "Southbound", "phase_id": 1, "depart_time": 150.0, "arrival_time": None, "arrived": False, "pos": 138.9, "stopped_time_s": 18.0, "max_stopped_ahead": 2},
    ]
    summary = calc.compute_summary(records, duration_s=180.0, scenario_name="test_pop_distinction")
    
    assert summary["total_inflow"] == 3
    assert summary["total_outflow"] == 2
    assert summary["in_network_count"] == 1
    
    # Completed mean delay must be strictly 15.0s
    assert summary["completed_mean_delay_s"] == pytest.approx(15.0, abs=0.1)
    
    # In-network delay must be strictly 20.0s
    assert summary["in_network_mean_delay_s"] == pytest.approx(20.0, abs=0.1)
    
    # Pooled mean_delay must be (10 + 20 + 20) / 3 = 16.67s
    assert summary["mean_delay_s"] == pytest.approx(50.0 / 3.0, abs=0.1)


def test_delay_impedance_by_leading_vehicle():
    """10. Test that a vehicle impeded by a queue accumulates stopped time and delay."""
    calc = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)
    # Trailing vehicle behind a stopped lead vehicle, stopped for 28 seconds
    records = [
        {
            "id": "v_trail_impeded",
            "approach": "Eastbound",
            "phase_id": 2,
            "depart_time": 10.0,
            "arrival_time": None,
            "arrived": False,
            "pos": 180.0,  # 20m before stop line due to queue ahead
            "stopped_time_s": 28.0,
            "max_stopped_ahead": 3,
        }
    ]
    summary = calc.compute_summary(records, duration_s=60.0, scenario_name="test_impedance")
    assert summary["mean_stopped_time_s"] == 28.0
    # Elapsed = 50s. Free-flow to 180m = 180 / 13.89 = 12.96s. Kinematic delay = 50 - 12.96 = 37.04s
    assert summary["in_network_mean_delay_s"] == pytest.approx(37.04, abs=0.5)


def test_true_eight_model_features_integrity():
    """11. Verify exact eight project features in transformer and models, rejecting erroneous schema."""
    from preprocessing.preprocessing import TrafficInputTransformer, REQUIRED_COLUMNS
    from prediction.prediction_engine import TrafficPredictionEngine
    import json
    from pathlib import Path

    EXPECTED_8_FEATURES = [
        "Traffic_Volume",
        "Capacity",
        "Degree_of_Saturation",
        "Cycle_Time",
        "Effective_Green_Time",
        "Red_Time",
        "Green_Ratio",
        "Approach_Lanes",
    ]
    
    ERRONEOUS_FEATURES = [
        "Speed_Limit",
        "Number_of_Lanes",
        "Traffic_Signal_Compliance",
        "Weather_Condition_Score",
        "Total_Volume",
        "Approach_Flow_Rate",
    ]

    # Check TrafficInputTransformer
    assert TrafficInputTransformer.DEFAULT_FEATURES == EXPECTED_8_FEATURES
    for err_feat in ERRONEOUS_FEATURES:
        assert err_feat not in TrafficInputTransformer.DEFAULT_FEATURES

    # Check REQUIRED_COLUMNS in preprocessing
    assert REQUIRED_COLUMNS[:8] == EXPECTED_8_FEATURES

    # Check metadata JSON of saved models
    models_dir = Path("saved_models")
    json_files = list(models_dir.glob("*.json"))
    assert len(json_files) > 0

    for jf in json_files:
        with open(jf, "r") as f:
            meta = json.load(f)
        feat_list = meta.get("feature_names", [])
        if feat_list:
            assert feat_list == EXPECTED_8_FEATURES, f"Mismatch in {jf}: {feat_list}"
            for err_feat in ERRONEOUS_FEATURES:
                assert err_feat not in feat_list

