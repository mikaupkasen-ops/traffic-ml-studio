"""Unit tests for simulation.simulation_metrics."""

import pandas as pd
import pytest

from simulation.simulation_metrics import SimulationMetricsCalculator


def test_compute_summary_empty():
    calc = SimulationMetricsCalculator()
    summary = calc.compute_summary([], duration_s=90.0, scenario_name="test")
    assert summary["scenario"] == "test"
    assert summary["total_inflow"] == 0
    assert summary["total_outflow"] == 0
    assert summary["mean_delay_s"] == 0.0


def test_compute_summary_with_vehicles():
    calc = SimulationMetricsCalculator(arm_length_m=200.0, speed_limit_mps=13.89)
    # Free flow travel time ~14.40s
    records = [
        {
            "id": "v1",
            "approach": "Northbound",
            "phase_id": 1,
            "depart": 5.0,
            "arrival_time": 25.0,  # travel time = 20.0s -> delay ~5.6s
            "arrived": True,
            "waiting_time_s": 4.0,
            "max_queue_behind_m": 12.0,
        },
        {
            "id": "v2",
            "approach": "Northbound",
            "phase_id": 1,
            "depart": 8.0,
            "arrival_time": 30.0,  # travel time = 22.0s -> delay ~7.6s
            "arrived": True,
            "waiting_time_s": 6.0,
            "max_queue_behind_m": 15.0,
        },
        {
            "id": "v3",
            "approach": "Eastbound",
            "phase_id": 2,
            "depart": 15.0,
            "arrival_time": None,  # in network
            "arrived": False,
            "waiting_time_s": 10.0,
            "max_queue_behind_m": 25.0,
        },
    ]

    summary = calc.compute_summary(records, duration_s=60.0, scenario_name="test_run")
    assert summary["total_inflow"] == 3
    assert summary["total_outflow"] == 2
    assert summary["completion_rate_pct"] == pytest.approx(66.7, abs=0.1)
    assert summary["mean_delay_s"] > 0
    assert "Northbound" in summary["approaches"]
    assert "Eastbound" in summary["approaches"]
    assert isinstance(summary["approach_summary_df"], pd.DataFrame)
    assert len(summary["approach_summary_df"]) == 2


def test_compare_scenarios():
    calc = SimulationMetricsCalculator()
    baseline = {
        "mean_delay_s": 24.50,
        "mean_queue_m": 35.0,
        "throughput_vph": 1200.0,
    }
    optimized = {
        "mean_delay_s": 20.10,
        "mean_queue_m": 28.0,
        "throughput_vph": 1280.0,
    }

    comp = calc.compare_scenarios(baseline, optimized)
    assert comp["delay_reduction_s"] == pytest.approx(4.40, abs=0.01)
    assert comp["delay_reduction_pct"] > 0
    assert comp["queue_reduction_m"] == pytest.approx(7.0, abs=0.1)
    assert comp["throughput_increase_vph"] == pytest.approx(80.0, abs=0.1)
    assert isinstance(comp["comparison_df"], pd.DataFrame)
    assert len(comp["comparison_df"]) == 3
