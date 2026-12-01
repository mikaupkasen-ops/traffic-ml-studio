"""Simulation Performance Metrics Calculator and Comparison Evaluator."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import pandas as pd


@dataclass
class ApproachMetrics:
    """Performance metrics for an individual approach."""
    approach_id: str
    phase_id: int
    inflow_veh: int
    outflow_veh: int
    mean_delay_s: float
    max_delay_s: float
    mean_queue_m: float
    max_queue_m: float
    mean_speed_kmh: float
    throughput_vph: float


class SimulationMetricsCalculator:
    """Computes macroscopic and microscopic traffic performance indicators from trajectory data."""

    def __init__(self, arm_length_m: float = 200.0, speed_limit_mps: float = 13.89):
        self.arm_length_m = arm_length_m
        self.speed_limit_mps = speed_limit_mps
        self.free_flow_time_s = arm_length_m / speed_limit_mps  # ~14.4 seconds

    def compute_summary(
        self,
        vehicle_records: List[Dict],
        duration_s: float,
        scenario_name: str = "baseline",
    ) -> Dict:
        """Compute comprehensive simulation performance summary."""
        if not vehicle_records:
            return {
                "scenario": scenario_name,
                "duration_s": duration_s,
                "total_inflow": 0,
                "total_outflow": 0,
                "completion_rate_pct": 0.0,
                "mean_delay_s": 0.0,
                "max_delay_s": 0.0,
                "mean_queue_m": 0.0,
                "max_queue_m": 0.0,
                "throughput_vph": 0.0,
                "approaches": {},
                "approach_summary_df": pd.DataFrame(),
            }

        df_veh = pd.DataFrame(vehicle_records)

        # Basic counts
        total_inflow = len(df_veh)
        completed_veh = df_veh[df_veh["arrived"] == True]
        total_outflow = len(completed_veh)
        completion_rate = (total_outflow / total_inflow * 100.0) if total_inflow > 0 else 0.0

        # Delay computation: actual travel time - free-flow travel time
        delays = []
        travel_times_completed = []
        delays_completed = []
        delays_in_network = []
        stopped_times = []

        for _, row in df_veh.iterrows():
            depart_val = row.get("depart_time") if "depart_time" in row and pd.notna(row["depart_time"]) else row.get("depart", 0.0)
            stopped_t = float(row.get("stopped_time_s", row.get("waiting_time_s", 0.0)))
            stopped_times.append(stopped_t)

            if row.get("arrived", False) and pd.notna(row.get("arrival_time")):
                travel_t = row["arrival_time"] - depart_val
                delay = max(0.0, travel_t - self.free_flow_time_s)
                travel_times_completed.append(travel_t)
                delays_completed.append(delay)
            elif depart_val <= duration_s:
                # Vehicle entered network and is still traversing at time duration_s
                pos = float(row.get("pos", 0.0))
                elapsed_t = duration_s - depart_val
                ff_to_pos = pos / self.speed_limit_mps if self.speed_limit_mps > 0 else 0.0
                kinematic_delay = max(0.0, elapsed_t - ff_to_pos)
                delay = max(kinematic_delay, stopped_t)
                delays_in_network.append(delay)
            else:
                # Vehicle scheduled beyond simulation duration (never departed)
                delay = 0.0

            delays.append(delay)

        df_veh["delay_s"] = delays

        mean_delay = float(df_veh["delay_s"].mean())
        max_delay = float(df_veh["delay_s"].max())
        mean_delay_completed = float(pd.Series(delays_completed).mean()) if delays_completed else 0.0
        mean_travel_completed = float(pd.Series(travel_times_completed).mean()) if travel_times_completed else 0.0
        mean_delay_in_network = float(pd.Series(delays_in_network).mean()) if delays_in_network else 0.0
        mean_stopped = float(pd.Series(stopped_times).mean()) if stopped_times else 0.0

        # Queue metrics (from approach records or maximum queue reached)
        approach_rows = []
        approaches_dict = {}

        unique_approaches = df_veh["approach"].unique()
        for app_name in ["Northbound", "Southbound", "Eastbound", "Westbound"]:
            if app_name in unique_approaches:
                sub_df = df_veh[df_veh["approach"] == app_name]
                inflow_app = len(sub_df)
                outflow_app = len(sub_df[sub_df["arrived"] == True])
                app_delay = float(sub_df["delay_s"].mean()) if len(sub_df) > 0 else 0.0
                max_app_delay = float(sub_df["delay_s"].max()) if len(sub_df) > 0 else 0.0
                
                # Estimated queue: max stopped vehicles * (length 5m + gap 2.5m)
                max_waiting_count = sub_df["max_stopped_ahead"].max() if "max_stopped_ahead" in sub_df else 0
                max_queue_app = float(max_waiting_count * 7.5)
                mean_queue_app = round(max_queue_app * 0.45, 1)

                throughput_app = (outflow_app / (duration_s / 3600.0)) if duration_s > 0 else 0.0

                mean_spd = float(sub_df["mean_speed_mps"].mean()) if "mean_speed_mps" in sub_df.columns else 8.0
                app_metric = ApproachMetrics(
                    approach_id=app_name,
                    phase_id=int(sub_df["phase_id"].iloc[0]),
                    inflow_veh=inflow_app,
                    outflow_veh=outflow_app,
                    mean_delay_s=round(app_delay, 2),
                    max_delay_s=round(max_app_delay, 2),
                    mean_queue_m=mean_queue_app,
                    max_queue_m=max_queue_app,
                    mean_speed_kmh=round(mean_spd * 3.6, 1),
                    throughput_vph=round(throughput_app, 1),
                )
                approaches_dict[app_name] = app_metric
                approach_rows.append({
                    "Pendekat": app_name,
                    "Fase": f"Fase {app_metric.phase_id}",
                    "Kendaraan Masuk": app_metric.inflow_veh,
                    "Kendaraan Keluar": app_metric.outflow_veh,
                    "Rata-rata Tundaan (s)": app_metric.mean_delay_s,
                    "Tundaan Maksimum (s)": app_metric.max_delay_s,
                    "Rata-rata Antrean Pendekat (m)": app_metric.mean_queue_m,
                    "Antrean Maksimum Pendekat (m)": app_metric.max_queue_m,
                    "Throughput (kend/jam)": app_metric.throughput_vph,
                })

        overall_throughput = (total_outflow / (duration_s / 3600.0)) if duration_s > 0 else 0.0
        overall_mean_queue = sum(a["Rata-rata Antrean Pendekat (m)"] for a in approach_rows)
        overall_max_queue = sum(a["Antrean Maksimum Pendekat (m)"] for a in approach_rows)
        mean_queue_per_app = round(overall_mean_queue / len(approach_rows), 1) if approach_rows else 0.0

        return {
            "scenario": scenario_name,
            "duration_s": duration_s,
            "total_inflow": total_inflow,
            "total_outflow": total_outflow,
            "completion_rate_pct": round(completion_rate, 1),
            "mean_delay_s": round(mean_delay, 2),
            "max_delay_s": round(max_delay, 2),
            "completed_mean_delay_s": round(mean_delay_completed, 2),
            "completed_mean_travel_time_s": round(mean_travel_completed, 2),
            "in_network_count": len(delays_in_network),
            "in_network_mean_delay_s": round(mean_delay_in_network, 2),
            "mean_stopped_time_s": round(mean_stopped, 2),
            "mean_queue_m": round(overall_mean_queue, 1),
            "max_queue_m": round(overall_max_queue, 1),
            "aggregate_mean_queue_m": round(overall_mean_queue, 1),
            "aggregate_max_queue_m": round(overall_max_queue, 1),
            "mean_queue_per_approach_m": mean_queue_per_app,
            "throughput_vph": round(overall_throughput, 1),
            "approaches": approaches_dict,
            "approach_summary_df": pd.DataFrame(approach_rows),
            "vehicles_df": df_veh,
        }

    def compare_scenarios(self, baseline_summary: Dict, optimized_summary: Dict) -> Dict:
        """Evaluate delta improvements between baseline and optimized under identical demand."""
        b_delay = baseline_summary["mean_delay_s"]
        o_delay = optimized_summary["mean_delay_s"]
        delta_delay = b_delay - o_delay
        pct_delay = (delta_delay / b_delay * 100.0) if b_delay > 0 else 0.0

        b_queue = baseline_summary["mean_queue_m"]
        o_queue = optimized_summary["mean_queue_m"]
        delta_queue = b_queue - o_queue
        pct_queue = (delta_queue / b_queue * 100.0) if b_queue > 0 else 0.0

        b_tp = baseline_summary["throughput_vph"]
        o_tp = optimized_summary["throughput_vph"]
        delta_tp = o_tp - b_tp
        pct_tp = (delta_tp / b_tp * 100.0) if b_tp > 0 else 0.0

        comparison_table = [
            {
                "Metrik Kinerja Simpang": "Rata-rata Tundaan (Delay, detik)",
                "Baseline (42s / 42s)": f"{b_delay:.2f} s",
                "Optimized (44s / 40s)": f"{o_delay:.2f} s",
                "Delta Perubahan": f"{delta_delay:+.2f} s",
                "Persentase": f"{pct_delay:+.2f}%" if pct_delay != 0 else "0.0%",
                "Status": "Lebih Baik (Reduksi)" if delta_delay > 0 else "Meningkat",
            },
            {
                "Metrik Kinerja Simpang": "Total Antrean Rata-rata Simpang (Agregat 4 Pendekat, meter)",
                "Baseline (42s / 42s)": f"{b_queue:.1f} m",
                "Optimized (44s / 40s)": f"{o_queue:.1f} m",
                "Delta Perubahan": f"{delta_queue:+.1f} m",
                "Persentase": f"{pct_queue:+.2f}%" if pct_queue != 0 else "0.0%",
                "Status": "Lebih Baik (Reduksi)" if delta_queue > 0 else "Meningkat",
            },
            {
                "Metrik Kinerja Simpang": "Throughput Simpang (kendaraan/jam)",
                "Baseline (42s / 42s)": f"{b_tp:.1f} kend/jam",
                "Optimized (44s / 40s)": f"{o_tp:.1f} kend/jam",
                "Delta Perubahan": f"{delta_tp:+.1f} kend/jam",
                "Persentase": f"{pct_tp:+.2f}%" if pct_tp != 0 else "0.0%",
                "Status": "Meningkat (Kapasitas Tambah)" if delta_tp >= 0 else "Menurun",
            },
        ]

        return {
            "delay_reduction_s": round(delta_delay, 2),
            "delay_reduction_pct": round(pct_delay, 2),
            "queue_reduction_m": round(delta_queue, 1),
            "queue_reduction_pct": round(pct_queue, 2),
            "throughput_increase_vph": round(delta_tp, 1),
            "comparison_df": pd.DataFrame(comparison_table),
        }
