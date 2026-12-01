"""Traffic Signal Constraints and Approach Configuration Module (v1.4.0).

Defines:
- ApproachConfig: Encapsulates baseline intersection approach parameters and movement demands.
- SignalConstraints: Physical and operational constraints for multi-phase signalized intersections.
- Validation functions for signal timing balance (Cycle = Sum(Green) + Lost_Time).
- Capacity, Degree of Saturation, and timing recomputation functions.
"""

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ApproachConfig:
    """Represents a specific approach leg of a signalized intersection."""

    approach_id: str
    phase_id: int
    traffic_volume: float  # Q (pcu/h)
    capacity_base: float   # c_base (pcu/h)
    ds_base: float         # DS_base (x)
    cycle_time: float      # C (seconds)
    green_time_base: float # g_base (seconds)
    red_time_base: float   # r_base (seconds)
    green_ratio_base: float# lambda_base (g/C)
    approach_lanes: int    # N (lanes)
    saturation_flow: Optional[float] = None  # S (pcu/h)

    def __post_init__(self):
        if self.traffic_volume < 0:
            raise ValueError(f"Approach '{self.approach_id}': traffic_volume cannot be negative.")
        if self.capacity_base <= 0:
            raise ValueError(f"Approach '{self.approach_id}': capacity_base must be positive.")
        if self.cycle_time <= 0:
            raise ValueError(f"Approach '{self.approach_id}': cycle_time must be positive.")
        if self.green_time_base <= 0:
            raise ValueError(f"Approach '{self.approach_id}': green_time_base must be positive.")
        if self.approach_lanes < 1:
            raise ValueError(f"Approach '{self.approach_id}': approach_lanes must be >= 1.")

        # Estimate saturation flow rate if not provided: s = c / (g / C)
        if self.saturation_flow is None or self.saturation_flow <= 0:
            implied_s = self.capacity_base / (self.green_time_base / self.cycle_time)
            self.saturation_flow = round(implied_s, 1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert approach config to dictionary."""
        return {
            "approach_id": self.approach_id,
            "phase_id": self.phase_id,
            "Traffic_Volume": self.traffic_volume,
            "Capacity": self.capacity_base,
            "Degree_of_Saturation": self.ds_base,
            "Cycle_Time": self.cycle_time,
            "Effective_Green_Time": self.green_time_base,
            "Red_Time": self.red_time_base,
            "Green_Ratio": self.green_ratio_base,
            "Approach_Lanes": self.approach_lanes,
            "Saturation_Flow": self.saturation_flow,
        }


@dataclass
class SignalConstraints:
    """Defines physical, operational, and safety boundaries for signal timing optimization.

    Engineering Notes & Assumptions:
    - min_green_per_phase: Nilai acuan default operasional (bukan batas keselamatan universal).
      Dikonfigurasi sebagai default operasional awal yang dapat disesuaikan berdasarkan karakteristik fase,
      analisis teknis simpang, dan pertimbangan kebutuhan waktu penyeberangan pejalan kaki atau reaksi pengemudi.
      Dapat dikonfigurasi per fase (phase_min_greens) atau secara global sesuai kondisi geometrik lapangan.
    - max_green_per_phase: Batas atas default operasional (bukan batas mutlak universal).
      Dikonfigurasi untuk membatasi penumpukan antrean pada fase konflik yang berpotensi menimbulkan tundaan berlebih.
    - lost_time_total: Total waktu hilang antar-fase dalam satu siklus (L_tot = sum(l_i)).
      Sesuai persamaan neraca waktu siklus: C = sum(g_i) + L_tot.
    """

    cycle_time: float = 90.0
    num_phases: int = 2
    lost_time_total: float = 6.0       # L_total = sum(amber + all_red - start_lag)
    amber_time: float = 3.0            # yellow change interval (seconds)
    all_red_time: float = 1.0          # clearance interval (seconds)
    min_green_per_phase: float = 12.0  # operational reference default (configurable)
    max_green_per_phase: float = 70.0  # operational upper bound (configurable)
    green_time_step: float = 2.0       # discrete search step (seconds)
    phase_min_greens: Dict[int, float] = field(default_factory=dict)
    phase_max_greens: Dict[int, float] = field(default_factory=dict)

    def get_engineering_assumptions(self) -> Dict[str, Any]:
        """Return explicit dictionary of technical assumptions and regulatory basis."""
        return {
            "capacity_formula": "C_new = S * (g_new / C) = C_base * (g_new / g_base)",
            "saturation_flow_assumed_constant": True,
            "saturation_flow_rationale": (
                "Arus jenuh (S) diasumsikan konstan untuk variasi waktu hijau operasional "
                "karena geometri pendekat dan komposisi kendaraan diasumsikan tidak berubah."
            ),
            "effective_lanes_constant": True,
            "green_time_definition": "Effective green time (g) dalam detik.",
            "cycle_balance_equation": "Cycle_Time = Sum(Green_Phase_i) + Total_Lost_Time",
            "unit_consistency": {
                "Traffic_Volume": "smp/jam (pcu/h)",
                "Capacity": "smp/jam (pcu/h)",
                "Degree_of_Saturation": "rasio tanpa satuan (Q/c)",
                "Timing": "detik (seconds)",
                "Delay": "detik/smp (seconds/pcu)",
                "Queue_Length": "meter (m) per pendekat",
            },
            "min_green_basis": (
                f"Default min_green ({self.min_green_per_phase}s) merupakan konfigurasi default operasional "
                "yang dapat disesuaikan berdasarkan karakteristik fase dan hasil analisis teknis simpang. "
                "Bukan batas keselamatan universal."
            ),
            "max_green_basis": (
                f"Default max_green ({self.max_green_per_phase}s) merupakan batas atas default operasional "
                "untuk membatasi penumpukan antrean pada fase konflik. Bukan batas keselamatan universal."
            ),
        }

    def __post_init__(self):
        if self.cycle_time <= 0:
            raise ValueError("cycle_time must be positive.")
        if self.num_phases < 2:
            raise ValueError("num_phases must be at least 2.")
        if self.lost_time_total <= 0:
            raise ValueError("lost_time_total must be positive.")
        if self.min_green_per_phase <= 0:
            raise ValueError("min_green_per_phase must be positive.")

        total_available_green = self.cycle_time - self.lost_time_total
        min_required_total_green = self.num_phases * self.min_green_per_phase
        if min_required_total_green > total_available_green:
            raise ValueError(
                f"Infeasible signal constraints: Total minimum green ({min_required_total_green}s) "
                f"exceeds available cycle time after lost time ({total_available_green}s for C={self.cycle_time}s)."
            )

    def get_min_green(self, phase_id: int) -> float:
        """Get minimum green time for specified phase."""
        return self.phase_min_greens.get(phase_id, self.min_green_per_phase)

    def get_max_green(self, phase_id: int) -> float:
        """Get maximum green time for specified phase."""
        return self.phase_max_greens.get(phase_id, self.max_green_per_phase)


def validate_timing_plan(
    phase_greens: List[float],
    constraints: SignalConstraints,
) -> Tuple[bool, Optional[str]]:
    """Validate whether an allocated green timing plan satisfies all physical constraints.

    Parameters
    ----------
    phase_greens : list of float
        Green times assigned to each phase (length must equal constraints.num_phases).
    constraints : SignalConstraints
        Signal timing boundaries.

    Returns
    -------
    (is_valid, reason) : tuple of (bool, str or None)
    """
    if len(phase_greens) != constraints.num_phases:
        return False, f"Expected {constraints.num_phases} phase green values, got {len(phase_greens)}."

    # 1. Check phase minimums and maximums
    for idx, g_val in enumerate(phase_greens):
        phase_id = idx + 1
        min_g = constraints.get_min_green(phase_id)
        max_g = constraints.get_max_green(phase_id)

        if g_val < min_g - 1e-4:
            return False, f"Phase {phase_id} green ({g_val:.1f}s) is below minimum ({min_g:.1f}s)."
        if g_val > max_g + 1e-4:
            return False, f"Phase {phase_id} green ({g_val:.1f}s) exceeds maximum ({max_g:.1f}s)."

    # 2. Check total cycle timing balance: Sum(g_i) + L_total == Cycle_Time
    total_green = sum(phase_greens)
    expected_green = constraints.cycle_time - constraints.lost_time_total
    if abs(total_green - expected_green) > 0.5:
        return False, (
            f"Cycle timing balance violated: Total green ({total_green:.1f}s) + Lost time "
            f"({constraints.lost_time_total:.1f}s) = {total_green + constraints.lost_time_total:.1f}s "
            f"!= Cycle time ({constraints.cycle_time:.1f}s)."
        )

    return True, None


def recompute_approach_performance(
    approach: ApproachConfig,
    new_green: float,
    cycle_time: float,
    lost_time_total: float,
) -> Dict[str, Any]:
    """Recompute capacity, degree of saturation, red time, and green ratio under a new green time.

    Engineering Assumptions:
    - Saturation flow rate S (pcu/h) and number of lanes remain constant.
    - Capacity scales linearly with green ratio: c_new = S * (g_new / C) = c_base * (g_new / g_base).
    - Degree of Saturation: DS_new = Traffic_Volume / c_new.
    - Red Time: r_new = C - g_new - (lost_time_total / num_phases) or C - g_new - L_phase.
    """
    if new_green <= 0:
        raise ValueError("new_green must be positive (> 0).")

    green_ratio_new = round(new_green / cycle_time, 3)

    # Proportional capacity recomputation: c_new = S * (g / C)
    if approach.saturation_flow is not None and approach.saturation_flow > 0:
        capacity_new = round(approach.saturation_flow * green_ratio_new, 1)
    else:
        capacity_new = round(approach.capacity_base * (new_green / approach.green_time_base), 1)

    capacity_new = max(capacity_new, 10.0)  # Bound to avoid zero division

    # Degree of saturation recomputation: DS = Q / c
    ds_new = round(approach.traffic_volume / capacity_new, 3)

    # Red time recomputation (phase-based: r = C - g - y)
    phase_lost = (lost_time_total / 2.0) if (lost_time_total is not None and lost_time_total > 0) else 3.0
    red_time_new = round(max(0.0, cycle_time - new_green - phase_lost), 1)

    is_oversaturated = ds_new > 1.0
    # Training domain boundary for synthetic dummy_traffic.csv is DS min=0.250, max=1.419.
    # Note: is_extrapolated is a single-feature range check on Degree_of_Saturation, NOT a comprehensive
    # multivariate domain check. Combinations of other features (Cycle_Time, Lanes, etc.) are not checked here.
    is_extrapolated = ds_new > 1.42

    return {
        "approach_id": approach.approach_id,
        "phase_id": approach.phase_id,
        "Traffic_Volume": approach.traffic_volume,
        "Capacity": capacity_new,
        "Degree_of_Saturation": ds_new,
        "Cycle_Time": cycle_time,
        "Effective_Green_Time": round(new_green, 1),
        "Red_Time": red_time_new,
        "Green_Ratio": green_ratio_new,
        "Approach_Lanes": approach.approach_lanes,
        "Is_Oversaturated": is_oversaturated,
        "Is_Extrapolated": is_extrapolated,
    }
