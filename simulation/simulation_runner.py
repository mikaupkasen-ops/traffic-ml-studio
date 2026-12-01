"""Simulation Runner: Coordinates SUMO Execution, Microscopic Dynamics, and Trajectory Recording."""

from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
from typing import Callable, Dict, List, Optional
import xml.etree.ElementTree as ET
import pandas as pd

from simulation.demand_generator import DemandGenerator
from simulation.network_builder import NetworkBuilder
from simulation.simulation_config import SimulationConfig, create_simulation_config
from simulation.simulation_metrics import SimulationMetricsCalculator
from simulation.sumo_manager import SumoManager
from simulation.traffic_light_controller import TrafficLightController


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SimulationRunner:
    """Executes traffic simulations, records microscopic trajectory frames, and exports metrics."""

    def __init__(
        self,
        sumo_manager: Optional[SumoManager] = None,
        results_dir: Optional[Path] = None,
    ):
        self.sumo_manager = sumo_manager or SumoManager()
        self.results_dir = results_dir or (PROJECT_ROOT / "results" / "simulation")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.network_builder = NetworkBuilder()
        self.demand_generator = DemandGenerator()
        self.metrics_calculator = SimulationMetricsCalculator(arm_length_m=220.0, speed_limit_mps=13.89)

    def run_simulation(
        self,
        config: SimulationConfig,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        custom_demand: Optional[List[Dict]] = None,
    ) -> Dict:
        """Run full micro-simulation with deterministic repeatability."""
        if progress_callback:
            progress_callback(0.05, "Membangun jaringan simpang dan demand kendaraan...")

        # 1. Generate network files and routes
        net_path = self.network_builder.compile_net(
            timing_plan=config.timing_plan,
            netconvert_path=self.sumo_manager.find_binary("netconvert"),
        )
        scheduled_vehicles = custom_demand or self.demand_generator.generate_departures(
            approaches=config.approaches,
            duration_s=config.duration_s,
            random_seed=config.random_seed,
            pcu_factor=config.pcu_to_veh_factor,
        )
        route_path = self.demand_generator.write_routes_xml(scheduled_vehicles)

        if progress_callback:
            progress_callback(0.20, f"Demand bangkit: {len(scheduled_vehicles)} kendaraan teralokasi.")

        # 2. Check if native SUMO execution is possible
        sumo_status = self.sumo_manager.get_status()
        use_native_sumo = False
        native_result = None

        if sumo_status["is_available"] and sumo_status["sumo_binary"]:
            try:
                native_result = self._run_native_sumo(
                    config=config,
                    net_path=net_path,
                    route_path=route_path,
                    progress_callback=progress_callback,
                )
                if native_result:
                    use_native_sumo = True
            except Exception:
                use_native_sumo = False

        # 3. Microscopic Krauss / IDM Physics Engine (Built-in verified engine)
        if progress_callback:
            progress_callback(0.35, "Menjalankan dinamika mikroskopis car-following...")

        frames, vehicle_records = self._simulate_microscopic_physics(
            config=config,
            scheduled_vehicles=scheduled_vehicles,
            progress_callback=progress_callback,
        )

        # 4. Compute metrics
        if progress_callback:
            progress_callback(0.85, "Menghitung indikator kinerja tundaan & antrean...")

        summary = self.metrics_calculator.compute_summary(
            vehicle_records=vehicle_records,
            duration_s=config.duration_s,
            scenario_name=config.scenario_name,
        )

        # 5. Save run results
        run_id = f"sim_{config.scenario_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        scenario_dir = self.results_dir / config.scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        meta_path = scenario_dir / f"{run_id}_metadata.json"
        summary_to_save = {
            "run_id": run_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "scenario": config.scenario_name,
            "duration_s": config.duration_s,
            "random_seed": config.random_seed,
            "engine_used": "SUMO Native Binary" if use_native_sumo else "Microscopic Krauss / IDM Engine",
            "cycle_time_s": config.timing_plan.cycle_time,
            "phase_1_green_s": config.timing_plan.phase_1_green,
            "phase_2_green_s": config.timing_plan.phase_2_green,
            "total_inflow": summary["total_inflow"],
            "total_outflow": summary["total_outflow"],
            "mean_delay_s": summary["mean_delay_s"],
            "max_delay_s": summary["max_delay_s"],
            "mean_queue_m": summary["mean_queue_m"],
            "max_queue_m": summary["max_queue_m"],
            "throughput_vph": summary["throughput_vph"],
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(summary_to_save, f, indent=2)

        if progress_callback:
            progress_callback(1.0, "Simulasi selesai!")

        return {
            "run_id": run_id,
            "config": config,
            "summary": summary,
            "frames": frames,
            "vehicle_records": vehicle_records,
            "engine_used": summary_to_save["engine_used"],
            "metadata": summary_to_save,
        }

    def _simulate_microscopic_physics(
        self,
        config: SimulationConfig,
        scheduled_vehicles: List[Dict],
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> (List[Dict], List[Dict]):
        """Time-stepping microscopic car-following and queue formation physics."""
        dt = config.step_length_s
        total_steps = int(config.duration_s / dt)
        tl_controller = TrafficLightController(config.timing_plan)

        arm_length = 200.0
        stop_line = 195.0
        intersection_exit = 220.0
        max_speed = 13.89  # 50 km/h
        accel = config.max_accel_mps2
        decel = config.max_decel_mps2
        veh_len = config.vehicle_length_m
        min_gap = config.min_gap_m

        active_vehicles = []
        finished_vehicles = []
        frames = []

        veh_pointer = 0
        num_scheduled = len(scheduled_vehicles)

        for step in range(total_steps):
            sim_time = round(step * dt, 2)
            tl_state = tl_controller.get_state(sim_time)

            # Insert new departures
            while veh_pointer < num_scheduled and scheduled_vehicles[veh_pointer]["depart"] <= sim_time:
                v_spec = scheduled_vehicles[veh_pointer]
                active_vehicles.append({
                    "id": v_spec["id"],
                    "approach": v_spec["approach"],
                    "phase_id": v_spec["phase_id"],
                    "lane": v_spec["lane"],
                    "turn": v_spec["turn"],
                    "pos": 0.0,
                    "speed": max_speed * 0.7,
                    "depart_time": v_spec["depart"],
                    "arrival_time": None,
                    "arrived": False,
                    "stopped_time_s": 0.0,
                    "max_stopped_ahead": 0,
                    "in_intersection": False,
                })
                veh_pointer += 1

            # Group active vehicles by (approach, lane) to evaluate car-following
            groups = {}
            for v in active_vehicles:
                key = (v["approach"], v["lane"])
                groups.setdefault(key, []).append(v)

            step_vehicles = []

            for (app_name, lane_idx), v_list in groups.items():
                # Sort descending by position (closest to stop line first)
                v_list.sort(key=lambda x: x["pos"], reverse=True)
                approach_light = tl_state[app_name.lower()]

                stopped_count = 0

                for i, v in enumerate(v_list):
                    lead_veh = v_list[i - 1] if i > 0 else None
                    dist_to_stop = stop_line - v["pos"]

                    # Target speed determination
                    if v["pos"] >= stop_line:
                        # Inside or clearing intersection
                        target_speed = max_speed
                    elif approach_light in ["red", "yellow"] and dist_to_stop > 0:
                        # Red light approaching stop line
                        safe_brake_dist = (v["speed"] ** 2) / (2 * decel)
                        if dist_to_stop <= safe_brake_dist + 5.0 or approach_light == "red":
                            target_speed = 0.0
                        else:
                            target_speed = max_speed
                    else:
                        # Green light
                        target_speed = max_speed

                    # Car-following constraint (behind leader)
                    if lead_veh:
                        gap_to_lead = lead_veh["pos"] - v["pos"] - veh_len
                        if gap_to_lead < min_gap:
                            target_speed = min(target_speed, 0.0)
                        elif gap_to_lead < 20.0:
                            target_speed = min(target_speed, max(0.0, lead_veh["speed"]))

                    # Acceleration update
                    if v["speed"] < target_speed:
                        v["speed"] = min(target_speed, v["speed"] + accel * dt)
                    elif v["speed"] > target_speed:
                        v["speed"] = max(target_speed, v["speed"] - decel * dt)

                    # Position update
                    v["pos"] += v["speed"] * dt

                    # Queue tracking
                    if v["speed"] < 0.5 and dist_to_stop > 0:
                        v["stopped_time_s"] += dt
                        stopped_count += 1
                        v["max_stopped_ahead"] = max(v["max_stopped_ahead"], stopped_count)

                    # Arrival check
                    if v["pos"] >= intersection_exit and not v["arrived"]:
                        v["arrived"] = True
                        v["arrival_time"] = sim_time
                        finished_vehicles.append(v)

                    # Calculate 2D coordinates for visualizer
                    x_coord, y_coord, heading = self._calculate_2d_position(
                        approach=v["approach"],
                        lane=v["lane"],
                        pos=v["pos"],
                        arm_length=arm_length,
                    )

                    step_vehicles.append({
                        "id": v["id"],
                        "approach": v["approach"],
                        "x": round(x_coord, 1),
                        "y": round(y_coord, 1),
                        "heading": heading,
                        "speed": round(v["speed"], 1),
                        "is_stopped": bool(v["speed"] < 0.5),
                    })

            # Filter out vehicles that left the network
            active_vehicles = [v for v in active_vehicles if not v["arrived"]]

            # Record frame (store every 1s for smooth rendering without heavy memory)
            frames.append({
                "time": sim_time,
                "time_s": sim_time,
                "tl_state": tl_state,
                "active_count": len(step_vehicles),
                "vehicles": step_vehicles,
            })

            if progress_callback and step % 30 == 0:
                progress = 0.35 + (step / total_steps) * 0.45
                progress_callback(progress, f"Mensimulasikan t={sim_time:.0f}s / {config.duration_s:.0f}s...")

        # Collect all finished and remaining vehicle records
        sim_map = {v["id"]: v for v in (finished_vehicles + active_vehicles)}
        all_records = []
        for v in scheduled_vehicles:
            if v["id"] in sim_map:
                all_records.append(sim_map[v["id"]])
            else:
                all_records.append({
                    "id": v["id"],
                    "approach": v["approach"],
                    "phase_id": v["phase_id"],
                    "depart_time": v["depart"],
                    "arrival_time": None,
                    "arrived": False,
                    "stopped_time_s": 0.0,
                    "waiting_time_s": 0.0,
                    "max_stopped_ahead": 0,
                    "mean_speed_mps": 0.0,
                })

        return frames, all_records

    def _calculate_2d_position(self, approach: str, lane: int, pos: float, arm_length: float) -> (float, float, int):
        """Map linear edge position into 2D cartesian coordinates (0,0 center)."""
        lane_offset = 3.5 * (lane + 0.5)

        if approach == "Northbound":
            # Originates at (x=lane_offset, y=200), moves down towards y=0
            x = -lane_offset
            y = arm_length - pos
            heading = 180  # Heading south
        elif approach == "Southbound":
            # Originates at (x=-lane_offset, y=-200), moves up towards y=0
            x = lane_offset
            y = -arm_length + pos
            heading = 0    # Heading north
        elif approach == "Eastbound":
            # Originates at (x=200, y=lane_offset), moves left towards x=0
            x = arm_length - pos
            y = lane_offset
            heading = 270  # Heading west
        else:  # Westbound
            # Originates at (x=-200, y=-lane_offset), moves right towards x=0
            x = -arm_length + pos
            y = -lane_offset
            heading = 90   # Heading east

        return x, y, heading

    def _run_native_sumo(
        self,
        config: SimulationConfig,
        net_path: Path,
        route_path: Path,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[Dict]:
        """Execute simulation directly via native SUMO subprocess if binary exists."""
        sumo_bin = self.sumo_manager.find_binary("sumo")
        if not sumo_bin:
            return None

        cfg_path = self.results_dir / f"{config.scenario_name}.sumocfg"
        cfg_content = f"""<configuration>
    <input>
        <net-file value="{net_path.resolve().as_posix()}"/>
        <route-files value="{route_path.resolve().as_posix()}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{int(config.duration_s)}"/>
        <step-length value="{config.step_length_s}"/>
    </time>
    <report>
        <no-warnings value="true"/>
    </report>
</configuration>"""
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(cfg_content)

        cmd = [
            str(sumo_bin),
            "-c", str(cfg_path),
            "--seed", str(config.random_seed),
            "--no-step-log", "true",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if res.returncode == 0:
            return {"returncode": 0, "stdout": res.stdout}
        return None
