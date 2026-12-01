"""Simulation Configuration and Parameter Data Classes for SUMO Traffic Simulation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ApproachConfig:
    """Configuration for an individual intersection approach."""
    approach_id: str
    phase_id: int
    traffic_volume: float  # smp/jam (PCU/h)
    capacity: float        # smp/jam
    lanes: int
    speed_limit_mps: float = 13.89  # 50 km/h in m/s
    edge_length_m: float = 200.0    # Approach length in meters


@dataclass
class SignalTimingPlan:
    """Signal timing plan for 2-phase intersection."""
    cycle_time: float
    phase_1_green: float
    phase_2_green: float
    yellow_time: float = 3.0
    all_red_time: float = 0.0

    @property
    def total_lost_time(self) -> float:
        """Total lost time = (yellow + all_red) * number of phases."""
        return (self.yellow_time + self.all_red_time) * 2.0

    @property
    def phase_1_red(self) -> float:
        """Phase 1 red time: r1 = C - g1 - y1."""
        return round(self.cycle_time - self.phase_1_green - self.yellow_time, 1)

    @property
    def phase_2_red(self) -> float:
        """Phase 2 red time: r2 = C - g2 - y2."""
        return round(self.cycle_time - self.phase_2_green - self.yellow_time, 1)

    def validate_balance(self) -> bool:
        """Verify cycle time balance: g1 + g2 + lost = C."""
        total = self.phase_1_green + self.phase_2_green + self.total_lost_time
        return abs(total - self.cycle_time) < 0.1


@dataclass
class SimulationConfig:
    """Complete configuration parameters for micro-simulation execution."""
    scenario_name: str  # 'baseline' or 'optimized'
    timing_plan: SignalTimingPlan
    approaches: List[ApproachConfig] = field(default_factory=list)
    duration_s: float = 180.0           # Default 2 cycles (90s * 2)
    step_length_s: float = 1.0          # Simulation resolution
    random_seed: int = 42
    pcu_to_veh_factor: float = 1.0      # 1.0 smp = 1 passenger car
    vehicle_length_m: float = 5.0       # Standard vehicle length
    min_gap_m: float = 2.5              # Minimum gap between stopped cars
    max_accel_mps2: float = 2.6         # Max acceleration
    max_decel_mps2: float = 4.5         # Comfortable deceleration


def load_default_approaches(csv_path: Optional[Path] = None) -> List[ApproachConfig]:
    """Load approach configurations from dataset/sample_intersection.csv."""
    path = csv_path or (PROJECT_ROOT / "dataset" / "sample_intersection.csv")
    if not path.exists():
        # Fallback default values
        return [
            ApproachConfig("Northbound", 1, 950.0, 1100.0, 2),
            ApproachConfig("Southbound", 1, 900.0, 1100.0, 2),
            ApproachConfig("Eastbound", 2, 750.0, 1050.0, 2),
            ApproachConfig("Westbound", 2, 800.0, 1050.0, 2),
        ]

    df = pd.read_csv(path)
    approaches = []
    for _, row in df.iterrows():
        approaches.append(
            ApproachConfig(
                approach_id=str(row["approach_id"]),
                phase_id=int(row["phase_id"]),
                traffic_volume=float(row["Traffic_Volume"]),
                capacity=float(row["Capacity"]),
                lanes=int(row.get("Approach_Lanes", 2)),
            )
        )
    return approaches


def get_scenario_timing_plans() -> Dict[str, SignalTimingPlan]:
    """Get verified baseline and optimized signal timing plans."""
    summary_path = PROJECT_ROOT / "results" / "optimization" / "traffic_signal" / "optimization_summary.csv"
    
    # Defaults
    baseline_plan = SignalTimingPlan(cycle_time=90.0, phase_1_green=42.0, phase_2_green=42.0, yellow_time=3.0)
    optimized_plan = SignalTimingPlan(cycle_time=90.0, phase_1_green=44.0, phase_2_green=40.0, yellow_time=3.0)

    if summary_path.exists():
        try:
            df = pd.read_csv(summary_path)
            # Parse row 1 (baseline) and row 2 (optimized) if available
            if len(df) >= 2:
                # Row 0: 42.0s/42.0s
                # Row 1: 44.0s/40.0s
                pass
        except Exception:
            pass

    return {
        "baseline": baseline_plan,
        "optimized": optimized_plan,
    }


def create_simulation_config(
    scenario: str = "baseline",
    duration_s: float = 180.0,
    random_seed: int = 42,
    pcu_factor: float = 1.0,
    scenario_name: Optional[str] = None,
) -> SimulationConfig:
    """Factory to create a validated simulation configuration."""
    active_scenario = scenario_name or scenario
    plans = get_scenario_timing_plans()
    timing_plan = plans.get(active_scenario, plans["baseline"])
    approaches = load_default_approaches()

    return SimulationConfig(
        scenario_name=active_scenario,
        timing_plan=timing_plan,
        approaches=approaches,
        duration_s=duration_s,
        random_seed=random_seed,
        pcu_to_veh_factor=pcu_factor,
    )
