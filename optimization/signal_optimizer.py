"""Traffic Signal Optimization Engine Module (v1.4.0).

Supports:
- Evaluating alternative green time allocations for multi-approach signalized intersections.
- Recalculating capacity, degree of saturation, and red time based on traffic flow fundamentals.
- Systematic exploration of feasible green time partitions (Grid Search & Randomized Search).
- Multi-objective optimization balancing Delay (s/pcu) and Queue Length (meters).
- Strict cycle timing balance enforcement: Sum(Green) + Lost_Time == Cycle_Time.
- Warning flags for oversaturated conditions (DS > 1.0) and extrapolation beyond training support.
- Academic 300 DPI visualizations and formal markdown reporting.
"""

from collections import defaultdict
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimization.objective_functions import (
    evaluate_delay_objective,
    evaluate_multi_objective,
    evaluate_queue_objective,
    compute_pareto_front,
)
from optimization.optimization_constraints import (
    ApproachConfig,
    SignalConstraints,
    recompute_approach_performance,
    validate_timing_plan,
)
from prediction.prediction_engine import TrafficPredictionEngine

logger = logging.getLogger(__name__)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        row_vals = [str(val) for val in row]
        lines.append("| " + " | ".join(row_vals) + " |")
    return "\n".join(lines)


class TrafficSignalOptimizer:
    """Evaluates and optimizes green time allocations for signalized intersections using trained ML models."""

    def __init__(
        self,
        prediction_engine: Optional[TrafficPredictionEngine] = None,
        output_dir: Union[str, Path] = "results/optimization/traffic_signal",
        models_dir: Union[str, Path] = "saved_models",
    ):
        """Initialize TrafficSignalOptimizer."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "figures").mkdir(parents=True, exist_ok=True)

        self.engine = prediction_engine or TrafficPredictionEngine(models_dir=models_dir)

    def load_intersection_from_dataframe(
        self,
        df: pd.DataFrame,
        lost_time_total: Optional[float] = None,
        min_green_per_phase: float = 12.0,
        max_green_per_phase: float = 70.0,
    ) -> Tuple[List[ApproachConfig], SignalConstraints]:
        """Parse DataFrame into ApproachConfig objects and construct baseline SignalConstraints.

        Expected columns in df:
        - 'approach_id' (or index if missing)
        - 'phase_id' (or auto-assigned based on approach rows)
        - 'Traffic_Volume', 'Capacity', 'Degree_of_Saturation', 'Cycle_Time'
        - 'Effective_Green_Time', 'Red_Time', 'Green_Ratio', 'Approach_Lanes'
        """
        required_cols = [
            "Traffic_Volume",
            "Capacity",
            "Degree_of_Saturation",
            "Cycle_Time",
            "Effective_Green_Time",
            "Red_Time",
            "Green_Ratio",
            "Approach_Lanes",
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Input intersection DataFrame is missing required columns: {missing}")

        approaches = []
        cycle_time = float(df["Cycle_Time"].iloc[0])

        for idx, row in df.iterrows():
            app_id = str(row.get("approach_id", f"Approach_{idx + 1}"))
            phase_id = int(row.get("phase_id", (idx % 2) + 1))

            app = ApproachConfig(
                approach_id=app_id,
                phase_id=phase_id,
                traffic_volume=float(row["Traffic_Volume"]),
                capacity_base=float(row["Capacity"]),
                ds_base=float(row["Degree_of_Saturation"]),
                cycle_time=float(row["Cycle_Time"]),
                green_time_base=float(row["Effective_Green_Time"]),
                red_time_base=float(row["Red_Time"]),
                green_ratio_base=float(row["Green_Ratio"]),
                approach_lanes=int(row["Approach_Lanes"]),
            )
            approaches.append(app)

        # Unique phases in the intersection
        unique_phases = sorted(list(set(app.phase_id for app in approaches)))
        num_phases = len(unique_phases)

        # Group baseline green times per phase
        phase_greens_map = {}
        for app in approaches:
            if app.phase_id not in phase_greens_map:
                phase_greens_map[app.phase_id] = app.green_time_base

        base_total_green = sum(phase_greens_map.values())
        if lost_time_total is None:
            # Implied lost time from cycle balance: L = C - sum(g_i)
            implied_l = max(3.0, cycle_time - base_total_green)
            lost_time_total = round(implied_l, 1)

        constraints = SignalConstraints(
            cycle_time=cycle_time,
            num_phases=num_phases,
            lost_time_total=lost_time_total,
            min_green_per_phase=min_green_per_phase,
            max_green_per_phase=max_green_per_phase,
        )

        return approaches, constraints

    def load_intersection_from_csv(
        self,
        csv_path: Union[str, Path],
        lost_time_total: Optional[float] = None,
        min_green_per_phase: float = 12.0,
        max_green_per_phase: float = 70.0,
    ) -> Tuple[List[ApproachConfig], SignalConstraints]:
        """Load intersection approach data from CSV file."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Intersection baseline CSV not found at: {path.resolve()}")
        df = pd.read_csv(path)
        return self.load_intersection_from_dataframe(
            df=df,
            lost_time_total=lost_time_total,
            min_green_per_phase=min_green_per_phase,
            max_green_per_phase=max_green_per_phase,
        )

    def generate_candidate_plans(
        self,
        constraints: SignalConstraints,
        search_method: str = "grid",
        step: float = 2.0,
        candidate_limit: int = 100,
        random_state: int = 42,
    ) -> List[List[float]]:
        """Generate feasible green time partition candidates that satisfy cycle timing balance."""
        available_green = constraints.cycle_time - constraints.lost_time_total
        candidates = []

        if constraints.num_phases == 2:
            # 2-Phase Partition: g1 in [min_g, max_g], g2 = available_green - g1
            min_g1 = constraints.get_min_green(1)
            max_g1 = constraints.get_max_green(1)
            min_g2 = constraints.get_min_green(2)
            max_g2 = constraints.get_max_green(2)

            low = max(min_g1, available_green - max_g2)
            high = min(max_g1, available_green - min_g2)

            if search_method == "randomized":
                rng = np.random.default_rng(random_state)
                sampled_g1 = rng.uniform(low, high, size=candidate_limit)
                for g1 in sampled_g1:
                    g1_r = round(float(g1), 1)
                    g2_r = round(float(available_green - g1_r), 1)
                    valid, _ = validate_timing_plan([g1_r, g2_r], constraints)
                    if valid:
                        candidates.append([g1_r, g2_r])
            else:
                # Grid search
                current_g1 = low
                while current_g1 <= high + 1e-4:
                    g1_r = round(current_g1, 1)
                    g2_r = round(float(available_green - g1_r), 1)
                    valid, _ = validate_timing_plan([g1_r, g2_r], constraints)
                    if valid:
                        candidates.append([g1_r, g2_r])
                    current_g1 += step
                    if len(candidates) >= candidate_limit:
                        break

        else:
            # Multi-phase (3+ phases): Dirichlet / Simplex random or recursive grid
            rng = np.random.default_rng(random_state)
            min_greens = np.array([constraints.get_min_green(p + 1) for p in range(constraints.num_phases)])
            excess_green = available_green - np.sum(min_greens)

            if excess_green < 0:
                return []

            for _ in range(candidate_limit * 3):
                # Sample random simplex proportions
                weights = rng.dirichlet(np.ones(constraints.num_phases))
                sampled_greens = min_greens + (weights * excess_green)
                sampled_greens = np.round(sampled_greens, 1)
                # Adjust last phase to ensure exact timing balance
                sampled_greens[-1] = round(available_green - np.sum(sampled_greens[:-1]), 1)

                valid, _ = validate_timing_plan(sampled_greens.tolist(), constraints)
                if valid:
                    candidates.append(sampled_greens.tolist())
                    if len(candidates) >= candidate_limit:
                        break

        return candidates

    def evaluate_candidate_plan(
        self,
        phase_greens: List[float],
        approaches: List[ApproachConfig],
        constraints: SignalConstraints,
        model_name: str = "random_forest",
        source_type: Optional[str] = "synthetic",
    ) -> Dict[str, Any]:
        """Evaluate a specific candidate green timing plan across all intersection approaches."""
        # 1. Map assigned green time to each phase
        phase_green_map = {p + 1: phase_greens[p] for p in range(len(phase_greens))}

        approach_results = []
        predicted_delays = []
        predicted_queues = []
        approach_volumes = []
        any_oversaturated = False
        any_extrapolated = False

        for app in approaches:
            new_green = phase_green_map[app.phase_id]
            perf = recompute_approach_performance(
                approach=app,
                new_green=new_green,
                cycle_time=constraints.cycle_time,
                lost_time_total=constraints.lost_time_total,
            )

            if perf["Is_Oversaturated"]:
                any_oversaturated = True
            if perf.get("Is_Extrapolated", False):
                any_extrapolated = True

            # Format DataFrame for prediction engine
            row_dict = {
                "Traffic_Volume": perf["Traffic_Volume"],
                "Capacity": perf["Capacity"],
                "Degree_of_Saturation": perf["Degree_of_Saturation"],
                "Cycle_Time": perf["Cycle_Time"],
                "Effective_Green_Time": perf["Effective_Green_Time"],
                "Red_Time": perf["Red_Time"],
                "Green_Ratio": perf["Green_Ratio"],
                "Approach_Lanes": perf["Approach_Lanes"],
            }
            df_in = pd.DataFrame([row_dict])

            # Predict Delay and Queue Length
            pred_single = self.engine.predict_single(
                input_data=df_in,
                model_name=model_name,
                targets=["Delay", "Queue_Length"],
                source_type=source_type,
            )

            d_val = pred_single["predictions"]["Delay"]["value"]
            q_val = pred_single["predictions"]["Queue_Length"]["value"]

            predicted_delays.append(d_val)
            predicted_queues.append(q_val)
            approach_volumes.append(app.traffic_volume)

            approach_results.append({
                "approach_id": app.approach_id,
                "phase_id": app.phase_id,
                "Green_Time": new_green,
                "Capacity": perf["Capacity"],
                "Degree_of_Saturation": perf["Degree_of_Saturation"],
                "Predicted_Delay": d_val,
                "Predicted_Queue": q_val,
                "Is_Oversaturated": perf["Is_Oversaturated"],
                "Is_Extrapolated": perf.get("Is_Extrapolated", False),
            })

        # Calculate aggregated intersection metrics
        tot_delay = evaluate_delay_objective(predicted_delays, approach_volumes)
        # Aggregate queue length across all approaches in meters
        tot_queue = evaluate_queue_objective(predicted_queues, aggregation="sum")

        return {
            "phase_greens": phase_greens,
            "Intersection_Delay": tot_delay,
            "Intersection_Queue": tot_queue,
            "Any_Oversaturated": any_oversaturated,
            "Any_Extrapolated": any_extrapolated,
            "approach_breakdown": approach_results,
            "approach_results": approach_results,
        }

    def optimize_signal(
        self,
        approaches: List[ApproachConfig],
        constraints: SignalConstraints,
        model_name: str = "random_forest",
        source_type: Optional[str] = "synthetic",
        objective: str = "multi_objective",
        delay_weight: float = 0.5,
        queue_weight: float = 0.5,
        search_method: str = "grid",
        step: float = 2.0,
        candidate_limit: int = 100,
    ) -> Dict[str, Any]:
        """Perform comprehensive traffic signal optimization search and compare against baseline."""
        start_time = time.time()
        logger.info(
            f"Starting Traffic Signal Optimization: {constraints.num_phases} phases, "
            f"Cycle={constraints.cycle_time}s, Objective={objective.upper()}, Model={model_name}"
        )

        # 1. Evaluate Baseline Signal Timing Plan
        # Extract baseline green times per phase
        baseline_phase_greens = []
        phase_done = set()
        for app in approaches:
            if app.phase_id not in phase_done:
                baseline_phase_greens.append(app.green_time_base)
                phase_done.add(app.phase_id)

        baseline_eval = self.evaluate_candidate_plan(
            phase_greens=baseline_phase_greens,
            approaches=approaches,
            constraints=constraints,
            model_name=model_name,
            source_type=source_type,
        )

        # 2. Generate and Evaluate Feasible Candidate Timing Plans
        raw_candidates = self.generate_candidate_plans(
            constraints=constraints,
            search_method=search_method,
            step=step,
            candidate_limit=candidate_limit,
        )

        if not raw_candidates:
            raise RuntimeError("No feasible green time allocation candidates could be generated.")

        evaluated_candidates = []
        for cand in raw_candidates:
            ev = self.evaluate_candidate_plan(
                phase_greens=cand,
                approaches=approaches,
                constraints=constraints,
                model_name=model_name,
                source_type=source_type,
            )
            ev["Phase_Greens_Str"] = "/".join(f"{g:.1f}s" for g in cand)
            evaluated_candidates.append(ev)

        # 3. Calculate Multi-Objective Composite Scores & Identify Pareto Frontier
        evaluated_candidates = evaluate_multi_objective(
            candidates_records=evaluated_candidates,
            delay_weight=delay_weight,
            queue_weight=queue_weight,
        )
        pareto_candidates = compute_pareto_front(evaluated_candidates)

        # 4. Identify Best Candidates for Each Objective
        best_delay_cand = min(evaluated_candidates, key=lambda c: c["Intersection_Delay"])
        best_queue_cand = min(evaluated_candidates, key=lambda c: c["Intersection_Queue"])
        best_multi_cand = min(evaluated_candidates, key=lambda c: c["Composite_Score"])

        if objective.lower() == "delay":
            chosen_cand = best_delay_cand
            objective_desc = "Minimize Delay"
        elif "queue" in objective.lower():
            chosen_cand = best_queue_cand
            objective_desc = "Minimize Aggregate Queue Length"
        else:
            chosen_cand = best_multi_cand
            objective_desc = f"Weighted Objective (w_delay={delay_weight:.2f}, w_queue={queue_weight:.2f})"

        # 5. Compute Deltas vs Baseline
        delay_base = baseline_eval["Intersection_Delay"]
        delay_opt = chosen_cand["Intersection_Delay"]
        delay_delta = round(delay_base - delay_opt, 2)
        delay_pct = round((delay_delta / delay_base) * 100, 2) if delay_base > 0 else 0.0

        queue_base = baseline_eval["Intersection_Queue"]
        queue_opt = chosen_cand["Intersection_Queue"]
        queue_delta = round(queue_base - queue_opt, 2)
        queue_pct = round((queue_delta / queue_base) * 100, 2) if queue_base > 0 else 0.0

        total_elapsed = round(time.time() - start_time, 2)

        # 6. Build Summary Table
        summary_rows = [
            {
                "Condition": "Baseline Timing Plan",
                "Phase_Greens": "/".join(f"{g:.1f}s" for g in baseline_phase_greens),
                "Intersection_Delay_s": delay_base,
                "Intersection_Queue_m": queue_base,
                "Delay_Reduction": "0.0s (0.0%)",
                "Queue_Reduction": "0.0m (0.0%)",
                "Has_Oversaturation": baseline_eval["Any_Oversaturated"],
                "Has_Extrapolation": baseline_eval.get("Any_Extrapolated", False),
            },
            {
                "Condition": f"Best Candidate under {objective_desc}",
                "Phase_Greens": chosen_cand["Phase_Greens_Str"],
                "Intersection_Delay_s": delay_opt,
                "Intersection_Queue_m": queue_opt,
                "Delay_Reduction": f"{delay_delta:+.2f}s ({delay_pct:+.2f}%)",
                "Queue_Reduction": f"{queue_delta:+.2f}m ({queue_pct:+.2f}%)",
                "Has_Oversaturation": chosen_cand["Any_Oversaturated"],
                "Has_Extrapolation": chosen_cand.get("Any_Extrapolated", False),
            },
        ]
        df_summary = pd.DataFrame(summary_rows)

        # 7. Export Artifacts to results/optimization/traffic_signal/
        # Export candidate results CSV
        cand_export_rows = []
        for c in evaluated_candidates:
            cand_export_rows.append({
                "Phase_Greens": c["Phase_Greens_Str"],
                "Intersection_Delay": c["Intersection_Delay"],
                "Intersection_Queue": c["Intersection_Queue"],
                "Composite_Score": c.get("Composite_Score", 0.0),
                "Is_Pareto_Optimal": c.get("is_pareto_optimal", False),
                "Any_Oversaturated": c["Any_Oversaturated"],
                "Any_Extrapolated": c.get("Any_Extrapolated", False),
            })
        df_candidates = pd.DataFrame(cand_export_rows).sort_values(by="Intersection_Delay")
        df_candidates.to_csv(self.output_dir / "candidate_results.csv", index=False)
        df_summary.to_csv(self.output_dir / "optimization_summary.csv", index=False)

        # Export metadata JSON
        meta_payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_used": model_name,
            "objective_selected": objective_desc,
            "num_phases": constraints.num_phases,
            "cycle_time": constraints.cycle_time,
            "lost_time_total": constraints.lost_time_total,
            "search_method": search_method,
            "candidates_evaluated": len(evaluated_candidates),
            "pareto_front_count": len(pareto_candidates),
            "total_elapsed_s": total_elapsed,
            "engineering_assumptions": constraints.get_engineering_assumptions(),
            "baseline_performance": {
                "greens": baseline_phase_greens,
                "delay": delay_base,
                "queue": queue_base,
            },
            "optimal_performance": {
                "greens": chosen_cand["phase_greens"],
                "delay": delay_opt,
                "queue": queue_opt,
                "delay_delta": delay_delta,
                "delay_pct": delay_pct,
                "queue_delta": queue_delta,
                "queue_pct": queue_pct,
            },
            "software_version": "v1.4.0",
        }
        with open(self.output_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)

        # 8. Generate Academic Visualizations (300 DPI Agg)
        self._generate_signal_plots(df_candidates, baseline_eval, chosen_cand, pareto_candidates)

        # 9. Generate Formal Markdown Report
        report_file = self.output_dir / "optimization_report.md"
        self._write_markdown_report(report_file, df_summary, baseline_eval, chosen_cand, approaches, meta_payload)

        logger.info(
            f"Traffic Signal Optimization Complete. Delay: {delay_base}s -> {delay_opt}s ({delay_pct:+.2f}%), "
            f"Queue: {queue_base}m -> {queue_opt}m ({queue_pct:+.2f}%)"
        )

        return {
            "baseline_eval": baseline_eval,
            "optimal_candidate": chosen_cand,
            "best_delay_candidate": best_delay_cand,
            "best_queue_candidate": best_queue_cand,
            "best_multi_candidate": best_multi_cand,
            "summary_df": df_summary,
            "candidates_df": df_candidates,
            "metadata": meta_payload,
            "output_dir": str(self.output_dir),
        }

    def optimize_intersection(
        self,
        approaches: List[ApproachConfig],
        constraints: SignalConstraints,
        model_type: Optional[str] = None,
        model_name: str = "random_forest",
        source_type: Optional[str] = "synthetic",
        objective: str = "multi_objective",
        delay_weight: float = 0.5,
        queue_weight: float = 0.5,
        search_method: str = "grid",
        step: float = 2.0,
        candidate_limit: int = 100,
        **kwargs,
    ) -> Dict[str, Any]:
        """Convenience alias for optimize_signal supporting model_type keyword argument."""
        effective_model = model_type or model_name
        return self.optimize_signal(
            approaches=approaches,
            constraints=constraints,
            model_name=effective_model,
            source_type=source_type,
            objective=objective,
            delay_weight=delay_weight,
            queue_weight=queue_weight,
            search_method=search_method,
            step=step,
            candidate_limit=candidate_limit,
        )

    def _generate_signal_plots(
        self,
        df_candidates: pd.DataFrame,
        baseline_eval: Dict[str, Any],
        chosen_cand: Dict[str, Any],
        pareto_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Create academic figures illustrating signal timing trade-offs, Pareto frontier, and baseline comparison."""
        fig_dir = self.output_dir / "figures"

        # 1. Trade-off Scatter Plot: Delay vs Queue Length with Pareto Frontier
        plt.figure(figsize=(9, 6.5))
        plt.scatter(
            df_candidates["Intersection_Delay"],
            df_candidates["Intersection_Queue"],
            c=df_candidates["Composite_Score"],
            cmap="viridis",
            alpha=0.6,
            s=55,
            label="Feasible Candidate Plans",
        )

        # Plot Pareto Frontier if available
        if pareto_candidates and len(pareto_candidates) > 0:
            pareto_sorted = sorted(pareto_candidates, key=lambda c: c["Intersection_Delay"])
            p_delays = [c["Intersection_Delay"] for c in pareto_sorted]
            p_queues = [c["Intersection_Queue"] for c in pareto_sorted]
            plt.plot(
                p_delays,
                p_queues,
                color="#1f77b4",
                linestyle="--",
                linewidth=2.0,
                alpha=0.85,
                label=f"Pareto Frontier ({len(pareto_candidates)} Non-dominated)",
                zorder=4,
            )
            plt.scatter(
                p_delays,
                p_queues,
                color="#1f77b4",
                s=80,
                edgecolor="navy",
                linewidth=1.2,
                zorder=4,
            )

        # Highlight Baseline
        plt.scatter(
            [baseline_eval["Intersection_Delay"]],
            [baseline_eval["Intersection_Queue"]],
            color="#d62728",
            s=180,
            marker="*",
            edgecolor="black",
            linewidth=1.2,
            label="Baseline Timing Plan",
            zorder=6,
        )
        # Highlight Best Weighted Candidate
        plt.scatter(
            [chosen_cand["Intersection_Delay"]],
            [chosen_cand["Intersection_Queue"]],
            color="#ff7f0e",
            s=160,
            marker="D",
            edgecolor="black",
            linewidth=1.2,
            label="Best Weighted Candidate",
            zorder=6,
        )
        plt.colorbar(label="Normalized Composite Score")
        plt.xlabel("Intersection Delay (detik/smp)", fontweight="bold")
        plt.ylabel("Aggregate Queue Length (meter)", fontweight="bold")
        plt.title("Traffic Signal Optimization: Delay vs Queue Pareto Trade-off", fontweight="bold", pad=12)
        plt.legend(loc="upper right", framealpha=0.9)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "01_delay_vs_queue_tradeoff.png", dpi=300)
        plt.close()

        # 2. Bar Chart: Baseline vs Optimized Delay and Queue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        # Delay comparison
        axes[0].bar(
            ["Baseline", "Optimal Plan"],
            [baseline_eval["Intersection_Delay"], chosen_cand["Intersection_Delay"]],
            color=["#1f77b4", "#2ca02c"],
            width=0.45,
        )
        axes[0].set_ylabel("Delay (detik/smp)", fontweight="bold")
        axes[0].set_title("Intersection Delay Comparison", fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.5)

        # Queue comparison
        axes[1].bar(
            ["Baseline", "Optimal Plan"],
            [baseline_eval["Intersection_Queue"], chosen_cand["Intersection_Queue"]],
            color=["#ff7f0e", "#d62728"],
            width=0.45,
        )
        axes[1].set_ylabel("Queue Length (meter)", fontweight="bold")
        axes[1].set_title("Intersection Queue Length Comparison", fontweight="bold")
        axes[1].grid(axis="y", linestyle="--", alpha=0.5)

        plt.suptitle("Signal Timing Optimization: Performance Comparison", fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(fig_dir / "02_baseline_vs_optimal_metrics.png", dpi=300)
        plt.close()

    def _write_markdown_report(
        self,
        filepath: Path,
        df_summary: pd.DataFrame,
        baseline_eval: Dict[str, Any],
        chosen_cand: Dict[str, Any],
        approaches: List[ApproachConfig],
        metadata: Dict[str, Any],
    ) -> None:
        """Write formal markdown report detailing traffic signal optimization results."""
        md = []
        md.append("# LAPORAN HASIL TRAFFIC SIGNAL OPTIMIZATION (v1.4.0)\n")
        md.append(f"- **Waktu Eksekusi**: {metadata['timestamp']}")
        md.append(f"- **Model Prediksi**: `{metadata['model_used']}`")
        md.append(f"- **Fungsi Objektif**: `{metadata['objective_selected']}`")
        md.append(f"- **Waktu Siklus (C)**: `{metadata['cycle_time']}` detik | **Lost Time (L)**: `{metadata['lost_time_total']}` detik")
        md.append(f"- **Kandidat Teruji**: `{metadata['candidates_evaluated']}` konfigurasi")
        md.append(f"- **Solusi Pareto (Non-dominated)**: `{metadata.get('pareto_front_count', 'N/A')}` konfigurasi diidentifikasi\n")
        md.append("---\n")

        md.append("## 1. Ringkasan Perbandingan (Baseline vs Best Weighted Candidate)\n")
        md.append(_df_to_markdown(df_summary))
        md.append("\n---\n")

        md.append("## 2. Rincian Kinerja per Pendekat Simpang\n")
        md.append("| Pendekat | Fase | Waktu Hijau | Kapasitas (smp/jam) | DS (x) | Tundaan (detik/smp) | Antrean (meter) | Status Saturasi & Ekstrapolasi |")
        md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|")

        for app in chosen_cand["approach_breakdown"]:
            if app.get("Is_Extrapolated", False):
                sat_status = "[!] Extrapolated (DS > 1.42)"
            elif app["Is_Oversaturated"]:
                sat_status = "[*] Oversaturated (DS > 1.0)"
            else:
                sat_status = "Stable (DS <= 1.0)"

            md.append(
                f"| `{app['approach_id']}` | Phase {app['phase_id']} | `{app['Green_Time']:.1f}s` | "
                f"`{app['Capacity']:.1f}` | `{app['Degree_of_Saturation']:.3f}` | "
                f"`{app['Predicted_Delay']:.2f}` | `{app['Predicted_Queue']:.2f}` | {sat_status} |"
            )

        md.append("\n---\n")
        md.append("## 3. Asumsi Rekayasa Lalu Lintas & Keterbatasan Metodologis\n")
        md.append("1. **Perhitungan Kapasitas Dinamis**: Kapasitas baru dihitung secara proporsional $c_{\\text{new}} = S \\times (g_{\\text{new}} / C) = c_{\\text{base}} \\times (g_{\\text{new}} / g_{\\text{base}})$ dengan asumsi arus jenuh ($S$) dan jumlah lajur efektif pendekat tetap konstan.")
        md.append("2. **Definisi Panjang Antrean**: Metrik antrean simpang dihitung sebagai **Aggregate Queue Length (meter)**, yaitu akumulasi panjang antrean fisik pendekat di simpang, bukan cacah jumlah kendaraan antre.")
        md.append("3. **Keseimbangan Neraca Waktu**: Seluruh kandidat dijamin mematuhi persamaan siklus $\\sum g_i + L_{\\text{total}} = C$.")
        md.append("4. **Kondisi Lewat Jenuh ($DS > 1.0$) & Ekstrapolasi ($DS > 1.42$)**: Peringatan ekstrapolasi (`Has_Extrapolation`) merupakan pemeriksaan berbasis rentang satu fitur univariat $DS$ (data latih sintetis: min 0.250, max 1.419), bukan deteksi ekstrapolasi multivariat menyeluruh. Nilai $DS$ di dalam rentang tidak menjamin seluruh kombinasi fitur berada di dalam domain latih. Pada kondisi lewat jenuh dan ekstrapolasi, model pohon keputusan (RF & XGBoost) dapat memprediksi nilai konstan/plateau sehingga hasil optimasi harus diinterpretasikan dengan hati-hati.")
        md.append("5. **Batas Hijau**: Nilai default min_green (12s) dan max_green (70s) merupakan konfigurasi default operasional yang dapat disesuaikan berdasarkan karakteristik fase dan analisis teknis simpang, bukan batas keselamatan universal.")
        md.append("6. **Validasi Lapangan**: Hasil optimasi ini merupakan **estimasi analitis berbasis model Machine Learning**, bukan jaminan fakta empiris di lapangan tanpa pengujian mikrosimulasi atau kalibrasi survei lapangan.")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
