"""Integration tests for end-to-end traffic simulation module."""

import json
from pathlib import Path
import tempfile
import pytest

from simulation.simulation_config import create_simulation_config, SignalTimingPlan
from simulation.simulation_runner import SimulationRunner
from simulation.simulation_metrics import SimulationMetricsCalculator


@pytest.fixture
def temp_results_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


def test_create_simulation_config():
    config_base = create_simulation_config(scenario_name="baseline", duration_s=60.0)
    assert config_base.scenario_name == "baseline"
    assert config_base.duration_s == 60.0
    assert len(config_base.approaches) == 4
    assert config_base.timing_plan.phase_1_green == 42.0
    assert config_base.timing_plan.phase_2_green == 42.0

    config_opt = create_simulation_config(scenario_name="optimized", duration_s=60.0)
    assert config_opt.scenario_name == "optimized"
    assert config_opt.timing_plan.phase_1_green == 44.0
    assert config_opt.timing_plan.phase_2_green == 40.0


def test_end_to_end_simulation_run(temp_results_dir):
    runner = SimulationRunner(results_dir=temp_results_dir)
    config = create_simulation_config(scenario_name="test_integration", duration_s=15.0, random_seed=42)

    progress_steps = []
    def on_progress(p, msg):
        progress_steps.append((p, msg))

    result = runner.run_simulation(config=config, progress_callback=on_progress)

    # Validate output structure
    assert "run_id" in result
    assert "summary" in result
    assert "frames" in result
    assert "vehicle_records" in result
    assert "engine_used" in result

    # Validate frames
    frames = result["frames"]
    assert len(frames) == 15
    f0 = frames[0]
    assert "time_s" in f0
    assert "tl_state" in f0
    assert "vehicles" in f0

    # Validate vehicle visual format
    if len(f0["vehicles"]) > 0:
        veh = f0["vehicles"][0]
        assert "x" in veh
        assert "y" in veh
        assert "speed" in veh
        assert "is_stopped" in veh

    # Validate saved metadata artifact
    scenario_dir = temp_results_dir / "test_integration"
    assert scenario_dir.exists()
    json_files = list(scenario_dir.glob("*.json"))
    assert len(json_files) == 1

    with open(json_files[0], "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["scenario"] == "test_integration"
    assert meta["duration_s"] == 15.0
    assert "mean_delay_s" in meta
    assert len(progress_steps) > 0


def test_end_to_end_baseline_vs_optimized_comparison(temp_results_dir):
    runner = SimulationRunner(results_dir=temp_results_dir)

    base_config = create_simulation_config(scenario_name="baseline", duration_s=30.0, random_seed=42)
    opt_config = create_simulation_config(scenario_name="optimized", duration_s=30.0, random_seed=42)

    res_base = runner.run_simulation(config=base_config)
    res_opt = runner.run_simulation(config=opt_config)

    calc = SimulationMetricsCalculator()
    comp = calc.compare_scenarios(res_base["summary"], res_opt["summary"])

    assert "delay_reduction_s" in comp
    assert "queue_reduction_m" in comp
    assert "throughput_increase_vph" in comp
    assert len(comp["comparison_df"]) == 3


def test_menu_11_importable():
    # Verify Menu 11 can be imported without syntax or import errors
    from ui.simulation_view import render_simulation_page
    assert callable(render_simulation_page)
