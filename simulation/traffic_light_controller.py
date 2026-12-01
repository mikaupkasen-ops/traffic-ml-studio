"""Traffic Light Controller: 2-Phase Signal State Engine for Micro-simulation."""

from typing import Dict
from simulation.simulation_config import SignalTimingPlan


class TrafficLightController:
    """Manages cycle timing, phase transitions, and approach signal states."""

    def __init__(self, timing_plan: SignalTimingPlan):
        self.timing_plan = timing_plan
        self.cycle_time = timing_plan.cycle_time
        self.g1 = timing_plan.phase_1_green
        self.y1 = timing_plan.yellow_time
        self.g2 = timing_plan.phase_2_green
        self.y2 = timing_plan.yellow_time

    def get_state(self, time_s: float) -> Dict:
        """Calculate exact signal states and remaining duration at any timestamp."""
        cycle_pos = time_s % self.cycle_time

        # Interval boundary points
        t_p1_end = self.g1
        t_y1_end = t_p1_end + self.y1
        t_p2_end = t_y1_end + self.g2
        t_y2_end = self.cycle_time

        if cycle_pos < t_p1_end:
            # Phase 1 Green (Northbound & Southbound)
            return {
                "phase_id": 1,
                "phase_name": "Fase 1 (Utara - Selatan Hijau)",
                "state_type": "green",
                "ns_state": "green",
                "ew_state": "red",
                "northbound": "green",
                "southbound": "green",
                "eastbound": "red",
                "westbound": "red",
                "remaining_s": round(t_p1_end - cycle_pos, 1),
                "cycle_pos_s": round(cycle_pos, 1),
                "cycle_time_s": self.cycle_time,
            }
        elif cycle_pos < t_y1_end:
            # Phase 1 Yellow Transition
            return {
                "phase_id": 1,
                "phase_name": "Transisi Fase 1 (Kuning Utara - Selatan)",
                "state_type": "yellow",
                "ns_state": "yellow",
                "ew_state": "red",
                "northbound": "yellow",
                "southbound": "yellow",
                "eastbound": "red",
                "westbound": "red",
                "remaining_s": round(t_y1_end - cycle_pos, 1),
                "cycle_pos_s": round(cycle_pos, 1),
                "cycle_time_s": self.cycle_time,
            }
        elif cycle_pos < t_p2_end:
            # Phase 2 Green (Eastbound & Westbound)
            return {
                "phase_id": 2,
                "phase_name": "Fase 2 (Timur - Barat Hijau)",
                "state_type": "green",
                "ns_state": "red",
                "ew_state": "green",
                "northbound": "red",
                "southbound": "red",
                "eastbound": "green",
                "westbound": "green",
                "remaining_s": round(t_p2_end - cycle_pos, 1),
                "cycle_pos_s": round(cycle_pos, 1),
                "cycle_time_s": self.cycle_time,
            }
        else:
            # Phase 2 Yellow Transition
            return {
                "phase_id": 2,
                "phase_name": "Transisi Fase 2 (Kuning Timur - Barat)",
                "state_type": "yellow",
                "ns_state": "red",
                "ew_state": "yellow",
                "northbound": "red",
                "southbound": "red",
                "eastbound": "yellow",
                "westbound": "yellow",
                "remaining_s": round(t_y2_end - cycle_pos, 1),
                "cycle_pos_s": round(cycle_pos, 1),
                "cycle_time_s": self.cycle_time,
            }

    def get_signal_string_sumo(self, time_s: float) -> str:
        """Get 16-character SUMO signal state string."""
        state = self.get_state(time_s)
        if state["state_type"] == "green":
            return "GGGGGGGGrrrrrrrr" if state["phase_id"] == 1 else "rrrrrrrrGGGGGGGG"
        else:
            return "yyyyyyyyrrrrrrrr" if state["phase_id"] == 1 else "rrrrrrrryyyyyyyy"
