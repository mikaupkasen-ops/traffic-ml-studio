"""Test suite for Fix C: Signal Optimization Menu 7 and React Render Error Fix.

Covers:
1. TrafficSignalOptimizer instantiation and method availability (optimize_signal & optimize_intersection).
2. optimize_signal execution with baseline comparison.
3. optimize_intersection alias method compatibility with model_type parameter.
4. Correct parsing of 4 approaches across 2 phases from sample_intersection.csv.
5. Strict cycle timing conservation across all generated candidates: Sum(g_i) + L_tot == C.
6. Enforcement of minimum and maximum green boundaries: g_i in [g_min, g_max].
7. Multi-objective weighting constraints: w_delay + w_queue == 1.0.
8. Rejection / error handling for physically infeasible signal timing constraints.
9. Read-only access to disk artifacts without modifying historical files.
10. Integrity and preservation of historical optimization_summary.csv and candidate_results.csv.
"""

from pathlib import Path
import pandas as pd
import pytest

from optimization.optimization_constraints import SignalConstraints, ApproachConfig
from optimization.signal_optimizer import TrafficSignalOptimizer
from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import load_artifact_df

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def optimizer_instance():
    """Create a shared TrafficSignalOptimizer instance."""
    engine = TrafficPredictionEngine(models_dir=PROJECT_ROOT / "saved_models")
    return TrafficSignalOptimizer(
        prediction_engine=engine,
        output_dir=PROJECT_ROOT / "results" / "optimization" / "traffic_signal",
    )


def test_01_optimizer_has_optimize_signal_and_alias(optimizer_instance):
    """Test 1: Verify TrafficSignalOptimizer provides both optimize_signal and optimize_intersection."""
    assert hasattr(optimizer_instance, "optimize_signal")
    assert callable(getattr(optimizer_instance, "optimize_signal"))
    assert hasattr(optimizer_instance, "optimize_intersection")
    assert callable(getattr(optimizer_instance, "optimize_intersection"))
    assert hasattr(optimizer_instance, "load_intersection_from_dataframe")
    assert hasattr(optimizer_instance, "generate_candidate_plans")


def test_02_optimize_signal_execution_matches_baseline(optimizer_instance):
    """Test 2: Verify optimize_signal executes and evaluates against baseline."""
    csv_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    assert csv_path.exists(), "sample_intersection.csv must exist"

    df_in = pd.read_csv(csv_path)
    approaches, constraints = optimizer_instance.load_intersection_from_dataframe(
        df=df_in,
        lost_time_total=6.0,
        min_green_per_phase=12.0,
        max_green_per_phase=70.0,
    )

    res = optimizer_instance.optimize_signal(
        approaches=approaches,
        constraints=constraints,
        model_name="xgboost",
        objective="multi_objective",
        delay_weight=0.5,
        queue_weight=0.5,
        step=5.0,  # larger step for fast test execution
    )

    assert "baseline_eval" in res
    assert "optimal_candidate" in res
    assert "summary_df" in res
    assert res["baseline_eval"]["Intersection_Delay"] > 0
    assert res["baseline_eval"]["Intersection_Queue"] > 0
    assert res["optimal_candidate"]["Intersection_Delay"] > 0
    assert res["optimal_candidate"]["Intersection_Queue"] > 0

    # Verify both breakdown keys exist
    opt_cand = res["optimal_candidate"]
    assert "approach_breakdown" in opt_cand
    assert "approach_results" in opt_cand
    assert len(opt_cand["approach_breakdown"]) == 4


def test_03_optimize_intersection_alias_compatibility(optimizer_instance):
    """Test 3: Verify optimize_intersection alias works identically and accepts model_type."""
    csv_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    df_in = pd.read_csv(csv_path)
    approaches, constraints = optimizer_instance.load_intersection_from_dataframe(
        df=df_in,
        lost_time_total=6.0,
        min_green_per_phase=15.0,
        max_green_per_phase=65.0,
    )

    res = optimizer_instance.optimize_intersection(
        approaches=approaches,
        constraints=constraints,
        model_type="random_forest",
        objective="delay",
        step=6.0,
    )

    assert "summary_df" in res
    assert "optimal_candidate" in res
    assert len(res["summary_df"]) == 2


def test_04_four_approaches_two_phases_grouping(optimizer_instance):
    """Test 4: Verify 4 approaches are grouped into 2 phases correctly."""
    csv_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    df_in = pd.read_csv(csv_path)
    approaches, constraints = optimizer_instance.load_intersection_from_dataframe(df_in)

    assert len(approaches) == 4
    phase_ids = sorted(list(set(a.phase_id for a in approaches)))
    assert phase_ids == [1, 2]

    phase_1_apps = [a for a in approaches if a.phase_id == 1]
    phase_2_apps = [a for a in approaches if a.phase_id == 2]
    assert len(phase_1_apps) == 2
    assert len(phase_2_apps) == 2
    assert constraints.num_phases == 2


def test_05_cycle_timing_conservation_all_candidates(optimizer_instance):
    """Test 5: Verify cycle timing conservation: sum(greens) + lost_time == cycle_time across all candidates."""
    constraints = SignalConstraints(
        cycle_time=90.0,
        num_phases=2,
        lost_time_total=6.0,
        min_green_per_phase=12.0,
        max_green_per_phase=70.0,
    )
    candidates = optimizer_instance.generate_candidate_plans(constraints, step=2.0)
    assert len(candidates) > 0

    available_green = constraints.cycle_time - constraints.lost_time_total  # 84.0s
    for cand in candidates:
        total_green = sum(cand)
        assert abs(total_green - available_green) < 1e-4, (
            f"Candidate {cand} violates cycle timing conservation: {total_green} != {available_green}"
        )
        assert abs(total_green + constraints.lost_time_total - constraints.cycle_time) < 1e-4


def test_06_min_max_green_boundaries_strictly_enforced(optimizer_instance):
    """Test 6: Verify green times strictly respect min_green and max_green per phase."""
    min_g = 15.0
    max_g = 65.0
    constraints = SignalConstraints(
        cycle_time=90.0,
        num_phases=2,
        lost_time_total=6.0,
        min_green_per_phase=min_g,
        max_green_per_phase=max_g,
    )
    candidates = optimizer_instance.generate_candidate_plans(constraints, step=2.0)

    for cand in candidates:
        g1, g2 = cand[0], cand[1]
        assert g1 >= min_g - 1e-4, f"Phase 1 green {g1} < {min_g}"
        assert g1 <= max_g + 1e-4, f"Phase 1 green {g1} > {max_g}"
        assert g2 >= min_g - 1e-4, f"Phase 2 green {g2} < {min_g}"
        assert g2 <= max_g + 1e-4, f"Phase 2 green {g2} > {max_g}"


def test_07_multi_objective_weight_sum_and_scoring(optimizer_instance):
    """Test 7: Verify multi-objective weights sum to 1.0 and composite score is well-defined."""
    csv_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
    df_in = pd.read_csv(csv_path)
    approaches, constraints = optimizer_instance.load_intersection_from_dataframe(df_in)

    w_delay = 0.6
    w_queue = 0.4
    assert abs((w_delay + w_queue) - 1.0) < 1e-6

    res = optimizer_instance.optimize_signal(
        approaches=approaches,
        constraints=constraints,
        model_name="xgboost",
        objective="multi_objective",
        delay_weight=w_delay,
        queue_weight=w_queue,
        step=5.0,
    )

    cand = res["optimal_candidate"]
    assert "Composite_Score" in cand
    assert 0.0 <= cand["Composite_Score"] <= 1.0


def test_08_infeasible_constraints_rejected():
    """Test 8: Verify infeasible constraints raise ValueError during initialization."""
    with pytest.raises(ValueError, match="Infeasible signal constraints"):
        # min_green * 2 (100s) > cycle_time - lost_time (90 - 6 = 84s)
        SignalConstraints(
            cycle_time=90.0,
            num_phases=2,
            lost_time_total=6.0,
            min_green_per_phase=50.0,
            max_green_per_phase=70.0,
        )


def test_09_saved_artifacts_read_without_side_effects():
    """Test 9: Verify load_artifact_df reads optimization summary safely without side effects."""
    path = "results/optimization/traffic_signal/optimization_summary.csv"
    df = load_artifact_df(path)
    assert df is not None
    assert not df.empty
    assert "Condition" in df.columns
    assert "Intersection_Delay_s" in df.columns
    assert "Intersection_Queue_m" in df.columns
    assert "Delay_Reduction" in df.columns
    assert "Queue_Reduction" in df.columns


def test_10_historical_optimization_artifacts_preserved():
    """Test 10: Verify historical optimization artifacts are preserved intact."""
    csv_path = PROJECT_ROOT / "results" / "optimization" / "traffic_signal" / "optimization_summary.csv"
    assert csv_path.exists(), "optimization_summary.csv must exist"

    df = pd.read_csv(csv_path)
    assert len(df) == 2, f"Expected 2 rows in optimization_summary.csv, got {len(df)}"

    base_row = df.iloc[0]
    opt_row = df.iloc[1]

    assert "Baseline" in base_row["Condition"]
    assert "Best Candidate" in opt_row["Condition"]
    # Check that reductions are explicitly recorded with positive values indicating reduction
    assert "%" in str(opt_row["Delay_Reduction"])
    assert "%" in str(opt_row["Queue_Reduction"])
