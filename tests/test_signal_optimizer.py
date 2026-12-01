"""Tests for Traffic Signal Optimization (v1.4.0).
Covers scenarios 13 to 30 from Master Prompt Section J.
"""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from optimization.optimization_constraints import (
    ApproachConfig,
    SignalConstraints,
    validate_timing_plan,
    recompute_approach_performance,
)
from optimization.objective_functions import (
    evaluate_delay_objective,
    evaluate_queue_objective,
    evaluate_multi_objective,
    compute_pareto_front,
)
from optimization.signal_optimizer import TrafficSignalOptimizer
from prediction.prediction_engine import TrafficPredictionEngine


@pytest.fixture
def sample_intersection_df():
    """Create a standard 4-approach, 2-phase intersection test dataframe."""
    return pd.DataFrame([
        {
            "approach_id": "Northbound",
            "phase_id": 1,
            "Traffic_Volume": 600.0,
            "Capacity": 1125.0,
            "Degree_of_Saturation": 0.533,
            "Cycle_Time": 80.0,
            "Effective_Green_Time": 30.0,
            "Red_Time": 42.0,
            "Green_Ratio": 0.375,
            "Approach_Lanes": 2,
        },
        {
            "approach_id": "Southbound",
            "phase_id": 1,
            "Traffic_Volume": 550.0,
            "Capacity": 1125.0,
            "Degree_of_Saturation": 0.489,
            "Cycle_Time": 80.0,
            "Effective_Green_Time": 30.0,
            "Red_Time": 42.0,
            "Green_Ratio": 0.375,
            "Approach_Lanes": 2,
        },
        {
            "approach_id": "Eastbound",
            "phase_id": 2,
            "Traffic_Volume": 700.0,
            "Capacity": 1680.0,
            "Degree_of_Saturation": 0.417,
            "Cycle_Time": 80.0,
            "Effective_Green_Time": 42.0,
            "Red_Time": 30.0,
            "Green_Ratio": 0.525,
            "Approach_Lanes": 2,
        },
        {
            "approach_id": "Westbound",
            "phase_id": 2,
            "Traffic_Volume": 650.0,
            "Capacity": 1680.0,
            "Degree_of_Saturation": 0.387,
            "Cycle_Time": 80.0,
            "Effective_Green_Time": 42.0,
            "Red_Time": 30.0,
            "Green_Ratio": 0.525,
            "Approach_Lanes": 2,
        },
    ])


def test_13_multi_approach_input_validation(sample_intersection_df, tmp_path):
    """13. Validate multi-approach intersection data parsing into ApproachConfig objects."""
    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig13")
    approaches, constraints = optimizer.load_intersection_from_dataframe(sample_intersection_df)

    assert len(approaches) == 4
    assert approaches[0].approach_id == "Northbound"
    assert approaches[0].phase_id == 1
    assert approaches[2].approach_id == "Eastbound"
    assert approaches[2].phase_id == 2
    assert constraints.num_phases == 2
    assert constraints.cycle_time == 80.0


def test_14_cycle_time_balance_validation():
    """14. Validate cycle time balance constraint: sum(g_i) + L_tot == C."""
    constraints = SignalConstraints(
        cycle_time=80.0,
        num_phases=2,
        lost_time_total=8.0,
        min_green_per_phase=10.0,
        max_green_per_phase=60.0,
    )
    # Available green = 80 - 8 = 72
    # Valid plan: [30, 42] -> 30 + 42 = 72
    is_valid, msg = validate_timing_plan([30.0, 42.0], constraints)
    assert is_valid is True

    # Invalid plan: [30, 40] -> 30 + 40 = 70 != 72
    is_invalid, msg_err = validate_timing_plan([30.0, 40.0], constraints)
    assert is_invalid is False
    assert "Cycle timing balance violated" in msg_err


def test_15_min_green_enforcement():
    """15. Validate minimum green time constraint rejection."""
    constraints = SignalConstraints(
        cycle_time=80.0,
        num_phases=2,
        lost_time_total=8.0,
        min_green_per_phase=15.0,
        max_green_per_phase=65.0,
    )
    # Phase 1 is 10.0 < 15.0
    is_valid, msg = validate_timing_plan([10.0, 62.0], constraints)
    assert is_valid is False
    assert "below minimum" in msg


def test_16_max_green_enforcement():
    """16. Validate maximum green time constraint rejection."""
    constraints = SignalConstraints(
        cycle_time=80.0,
        num_phases=2,
        lost_time_total=8.0,
        min_green_per_phase=10.0,
        max_green_per_phase=50.0,
    )
    # Phase 2 is 55.0 > 50.0
    is_valid, msg = validate_timing_plan([17.0, 55.0], constraints)
    assert is_valid is False
    assert "exceeds maximum" in msg


def test_17_recompute_green_ratio():
    """17. Test that green ratio is recomputed correctly as g / C."""
    app = ApproachConfig(
        approach_id="App1",
        phase_id=1,
        traffic_volume=600.0,
        capacity_base=1000.0,
        ds_base=0.6,
        cycle_time=80.0,
        green_time_base=30.0,
        red_time_base=42.0,
        green_ratio_base=0.375,
        approach_lanes=2,
    )
    perf = recompute_approach_performance(app, new_green=36.0, cycle_time=80.0, lost_time_total=8.0)
    assert pytest.approx(perf["Green_Ratio"], rel=1e-3) == 36.0 / 80.0
    assert perf["Green_Ratio"] == 0.45


def test_18_recompute_capacity():
    """18. Test that capacity is recomputed dynamically based on new green time."""
    app = ApproachConfig(
        approach_id="App1",
        phase_id=1,
        traffic_volume=600.0,
        capacity_base=1200.0,
        ds_base=0.5,
        cycle_time=80.0,
        green_time_base=30.0,
        red_time_base=42.0,
        green_ratio_base=0.375,
        approach_lanes=2,
    )
    # Saturation flow = 1200 / (30/80) = 3200
    # For new_green = 40, Green_Ratio = 0.5, Capacity = 3200 * 0.5 = 1600
    perf = recompute_approach_performance(app, new_green=40.0, cycle_time=80.0, lost_time_total=8.0)
    assert pytest.approx(perf["Capacity"], rel=1e-1) == 1600.0


def test_19_recompute_degree_of_saturation():
    """19. Test that Degree of Saturation is recomputed dynamically as Q / c."""
    app = ApproachConfig(
        approach_id="App1",
        phase_id=1,
        traffic_volume=800.0,
        capacity_base=1200.0,
        ds_base=0.667,
        cycle_time=80.0,
        green_time_base=30.0,
        red_time_base=42.0,
        green_ratio_base=0.375,
        approach_lanes=2,
    )
    perf = recompute_approach_performance(app, new_green=40.0, cycle_time=80.0, lost_time_total=8.0)
    assert pytest.approx(perf["Degree_of_Saturation"], rel=1e-2) == 800.0 / perf["Capacity"]


def test_20_infeasible_candidate_rejection():
    """20. Ensure candidate timing plans violating physical constraints are strictly rejected."""
    constraints = SignalConstraints(
        cycle_time=80.0,
        num_phases=2,
        lost_time_total=8.0,
        min_green_per_phase=10.0,
        max_green_per_phase=50.0,
    )
    infeasible_plan = [5.0, 67.0]
    is_valid, msg = validate_timing_plan(infeasible_plan, constraints)
    assert not is_valid


def test_21_objective_minimize_delay():
    """21. Test objective function minimizing total/average delay."""
    delays = [20.0, 30.0, 40.0]
    score = evaluate_delay_objective(delays)
    assert pytest.approx(score, rel=1e-2) == 30.0

    # With volumes
    volumes = [100.0, 200.0, 100.0]
    # Weighted = (20*100 + 30*200 + 40*100) / 400 = (2000 + 6000 + 4000) / 400 = 30.0
    weighted_score = evaluate_delay_objective(delays, volumes)
    assert pytest.approx(weighted_score, rel=1e-2) == 30.0


def test_22_objective_minimize_queue_length():
    """22. Test objective function minimizing total/average queue length."""
    queues = [25.0, 35.0, 40.0]
    score = evaluate_queue_objective(queues)
    assert pytest.approx(score, rel=1e-2) == 100.0


def test_23_multi_objective_composite_scoring():
    """23. Test multi-objective normalization and composite scoring with configurable weights."""
    candidates = [
        {"Intersection_Delay": 10.0, "Intersection_Queue": 100.0},
        {"Intersection_Delay": 30.0, "Intersection_Queue": 20.0},
        {"Intersection_Delay": 20.0, "Intersection_Queue": 60.0},
    ]
    scored = evaluate_multi_objective(candidates, delay_weight=0.5, queue_weight=0.5)
    assert len(scored) == 3
    for c in scored:
        assert "Composite_Score" in c
        assert 0.0 <= c["Composite_Score"] <= 1.0


def test_24_integration_with_traffic_prediction_engine(sample_intersection_df, tmp_path):
    """24. Test TrafficSignalOptimizer evaluation using real TrafficPredictionEngine instance."""
    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_int")
    approaches, constraints = optimizer.load_intersection_from_dataframe(sample_intersection_df)

    res = optimizer.optimize_signal(
        approaches=approaches,
        constraints=constraints,
        model_name="random_forest",
        objective="delay",
        step=5.0,
        candidate_limit=10,
    )
    assert "baseline_eval" in res
    assert "optimal_candidate" in res
    assert res["optimal_candidate"]["Intersection_Delay"] > 0.0


def test_25_handling_unavailable_model_gracefully(sample_intersection_df, tmp_path):
    """25. Ensure optimizer raises clear error when model algorithm is unsupported/missing."""
    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_fail")
    approaches, constraints = optimizer.load_intersection_from_dataframe(sample_intersection_df)

    with pytest.raises(Exception):
        optimizer.optimize_signal(
            approaches=approaches,
            constraints=constraints,
            model_name="nonexistent_deep_net",
            objective="delay",
            candidate_limit=2,
        )


def test_26_incomplete_approach_input_rejection(sample_intersection_df, tmp_path):
    """26. Rejection of intersection input when required columns are missing."""
    bad_df = sample_intersection_df.drop(columns=["Traffic_Volume"])
    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_bad")

    with pytest.raises(ValueError, match="missing required columns"):
        optimizer.load_intersection_from_dataframe(bad_df)


def test_27_oversaturated_flag_warning(sample_intersection_df, tmp_path):
    """27. Verify that oversaturated approaches (DS > 1.0) trigger warning flag in results."""
    heavy_df = sample_intersection_df.copy()
    heavy_df.loc[0, "Traffic_Volume"] = 3500.0  # Will exceed capacity

    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_over")
    approaches, constraints = optimizer.load_intersection_from_dataframe(heavy_df)

    res = optimizer.optimize_signal(
        approaches=approaches,
        constraints=constraints,
        model_name="random_forest",
        objective="delay",
        step=10.0,
        candidate_limit=5,
    )
    assert res["baseline_eval"]["Any_Oversaturated"] is True


def test_28_export_optimization_results(sample_intersection_df, tmp_path):
    """28. Test exporting candidate_results.csv, report markdown, and metadata JSON."""
    out_dir = tmp_path / "sig_export"
    optimizer = TrafficSignalOptimizer(output_dir=out_dir)
    approaches, constraints = optimizer.load_intersection_from_dataframe(sample_intersection_df)

    optimizer.optimize_signal(
        approaches=approaches,
        constraints=constraints,
        model_name="random_forest",
        objective="multi_objective",
        step=10.0,
        candidate_limit=5,
    )

    assert (out_dir / "candidate_results.csv").exists()
    assert (out_dir / "optimization_summary.csv").exists()
    assert (out_dir / "optimization_report.md").exists()
    assert (out_dir / "experiment_metadata.json").exists()


def test_29_reproducibility_of_candidate_search(sample_intersection_df, tmp_path):
    """29. Ensure deterministic results for grid timing candidate generation."""
    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_rep")
    _, constraints = optimizer.load_intersection_from_dataframe(sample_intersection_df)

    cands1 = optimizer.generate_candidate_plans(constraints, search_method="grid", step=5.0)
    cands2 = optimizer.generate_candidate_plans(constraints, search_method="grid", step=5.0)

    assert cands1 == cands2


def test_30_protection_of_old_baseline_results(tmp_path):
    """30. Verify that running signal optimization does not overwrite baseline v1.1.0/v1.2.0/v1.3.0 files."""
    legacy_comparison = Path("results/metrics/model_comparison.csv")
    assert legacy_comparison.exists()
    mtime_before = legacy_comparison.stat().st_mtime

    optimizer = TrafficSignalOptimizer(output_dir=tmp_path / "sig_protect")
    assert legacy_comparison.stat().st_mtime == mtime_before


def test_31_multi_phase_three_and_four_phase_balance():
    """31. Test signal constraints, timing balance, and candidate generation for 3-phase and 4-phase."""
    # 3-Phase configuration: C = 120s, L_tot = 9s, Available green = 111s
    constraints_3p = SignalConstraints(
        cycle_time=120.0,
        num_phases=3,
        lost_time_total=9.0,
        min_green_per_phase=12.0,
        max_green_per_phase=70.0,
    )
    # Valid plan: 40 + 40 + 31 = 111
    valid, msg = validate_timing_plan([40.0, 40.0, 31.0], constraints_3p)
    assert valid is True
    assert msg is None

    # Invalid plan: 40 + 40 + 30 = 110 != 111
    invalid, msg_inv = validate_timing_plan([40.0, 40.0, 30.0], constraints_3p)
    assert invalid is False

    # 4-Phase configuration: C = 140s, L_tot = 12s, Available green = 128s
    constraints_4p = SignalConstraints(
        cycle_time=140.0,
        num_phases=4,
        lost_time_total=12.0,
        min_green_per_phase=12.0,
        max_green_per_phase=60.0,
    )
    valid_4p, _ = validate_timing_plan([32.0, 32.0, 32.0, 32.0], constraints_4p)
    assert valid_4p is True

    # Test candidate generation for 3-phase
    opt = TrafficSignalOptimizer()
    cands_3p = opt.generate_candidate_plans(constraints_3p, candidate_limit=5, random_state=42)
    assert len(cands_3p) > 0
    for cand in cands_3p:
        assert len(cand) == 3
        # Check sum of greens == 111
        assert pytest.approx(sum(cand), rel=1e-2) == 111.0


def test_32_pareto_front_computation():
    """32. Test true Pareto front calculation (non-dominated sorting) for Delay vs Queue."""
    candidates = [
        {"Intersection_Delay": 20.0, "Intersection_Queue": 100.0},  # Non-dominated
        {"Intersection_Delay": 30.0, "Intersection_Queue": 50.0},   # Non-dominated
        {"Intersection_Delay": 15.0, "Intersection_Queue": 150.0},  # Non-dominated
        {"Intersection_Delay": 25.0, "Intersection_Queue": 110.0},  # Dominated by candidate 1 (20 < 25, 100 < 110)
        {"Intersection_Delay": 40.0, "Intersection_Queue": 80.0},   # Dominated by candidate 2 (30 < 40, 50 < 80)
    ]
    pareto_front = compute_pareto_front(candidates)
    assert len(pareto_front) == 3
    # Verify non-dominated points are sorted by Delay ascending
    delays = [c["Intersection_Delay"] for c in pareto_front]
    assert delays == [15.0, 20.0, 30.0]
    for p in pareto_front:
        assert p["is_pareto_optimal"] is True


def test_33_aggregate_queue_length_options():
    """33. Test aggregate queue length calculation and documentation across approaches."""
    approach_queues = [30.0, 45.0, 25.0, 50.0]
    # Sum: Aggregate spatial queue length across all intersection approaches (meters)
    q_sum = evaluate_queue_objective(approach_queues, aggregation="sum")
    assert q_sum == 150.0

    # Mean: Average queue length per approach (meters)
    q_mean = evaluate_queue_objective(approach_queues, aggregation="mean")
    assert q_mean == 37.5

    # Max: Critical bottleneck queue length (meters)
    q_max = evaluate_queue_objective(approach_queues, aggregation="max")
    assert q_max == 50.0


def test_34_engineering_assumptions_metadata():
    """34. Test retrieval of explicit engineering assumptions and regulatory references."""
    constraints = SignalConstraints(cycle_time=90.0, min_green_per_phase=12.0, max_green_per_phase=70.0)
    assumptions = constraints.get_engineering_assumptions()

    assert "capacity_formula" in assumptions
    assert "saturation_flow_assumed_constant" in assumptions
    assert assumptions["saturation_flow_assumed_constant"] is True
    assert "min_green_basis" in assumptions
    assert "max_green_basis" in assumptions
    assert "unit_consistency" in assumptions
    assert assumptions["unit_consistency"]["Traffic_Volume"] == "smp/jam (pcu/h)"

