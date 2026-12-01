"""Unit tests for simulation.traffic_light_controller."""

import pytest

from simulation.traffic_light_controller import TrafficLightController
from simulation.simulation_config import SignalTimingPlan


@pytest.fixture
def baseline_controller():
    plan = SignalTimingPlan(
        cycle_time=90.0,
        phase_1_green=42.0,
        phase_2_green=42.0,
        yellow_time=3.0,
    )
    return TrafficLightController(plan)


def test_traffic_light_controller_p1_green(baseline_controller):
    state = baseline_controller.get_state(10.0)
    assert state["phase_id"] == 1
    assert state["state_type"] == "green"
    assert state["ns_state"] == "green"
    assert state["ew_state"] == "red"
    assert state["northbound"] == "green"
    assert state["southbound"] == "green"
    assert state["eastbound"] == "red"
    assert state["westbound"] == "red"
    assert state["remaining_s"] == 32.0


def test_traffic_light_controller_p1_yellow(baseline_controller):
    state = baseline_controller.get_state(43.5)
    assert state["phase_id"] == 1
    assert state["state_type"] == "yellow"
    assert state["ns_state"] == "yellow"
    assert state["ew_state"] == "red"
    assert state["remaining_s"] == 1.5


def test_traffic_light_controller_p2_green(baseline_controller):
    state = baseline_controller.get_state(50.0)
    assert state["phase_id"] == 2
    assert state["state_type"] == "green"
    assert state["ns_state"] == "red"
    assert state["ew_state"] == "green"
    assert state["eastbound"] == "green"
    assert state["westbound"] == "green"


def test_traffic_light_controller_p2_yellow(baseline_controller):
    state = baseline_controller.get_state(88.0)
    assert state["phase_id"] == 2
    assert state["state_type"] == "yellow"
    assert state["ns_state"] == "red"
    assert state["ew_state"] == "yellow"


def test_traffic_light_controller_cycle_wraparound(baseline_controller):
    # At t = 95.0s -> cycle_pos = 5.0s (P1 green)
    state = baseline_controller.get_state(95.0)
    assert state["phase_id"] == 1
    assert state["state_type"] == "green"
    assert state["cycle_pos_s"] == 5.0


def test_traffic_light_controller_sumo_signal_strings(baseline_controller):
    s_green_1 = baseline_controller.get_signal_string_sumo(10.0)
    assert s_green_1 == "GGGGGGGGrrrrrrrr"
    assert len(s_green_1) == 16

    s_yellow_1 = baseline_controller.get_signal_string_sumo(43.0)
    assert s_yellow_1 == "yyyyyyyyrrrrrrrr"
    assert len(s_yellow_1) == 16

    s_green_2 = baseline_controller.get_signal_string_sumo(60.0)
    assert s_green_2 == "rrrrrrrrGGGGGGGG"
    assert len(s_green_2) == 16

    s_yellow_2 = baseline_controller.get_signal_string_sumo(88.0)
    assert s_yellow_2 == "rrrrrrrryyyyyyyy"
    assert len(s_yellow_2) == 16
