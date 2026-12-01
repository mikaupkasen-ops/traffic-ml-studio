"""Objective Functions for Traffic Signal Timing Optimization (v1.4.0).

Supports:
1. Minimize Delay: Volume-weighted or average vehicle delay across all intersection approaches.
2. Minimize Queue Length: Total or average physical queue accumulation across all approaches.
3. Multi-Objective Optimization: Normalized, Pareto-aware composite scoring balancing Delay and Queue.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


def evaluate_delay_objective(
    approach_delays: List[float],
    approach_volumes: Optional[List[float]] = None,
) -> float:
    """Compute overall intersection delay objective score (Lower is Better).

    Parameters
    ----------
    approach_delays : list of float
        Predicted delay (detik/smp) for each approach.
    approach_volumes : list of float, optional
        Traffic volume (pcu/h) for each approach. If provided, computes volume-weighted average delay.

    Returns
    -------
    float
        Aggregated delay metric.
    """
    if not approach_delays:
        return 0.0

    if approach_volumes is not None and len(approach_volumes) == len(approach_delays):
        tot_vol = sum(approach_volumes)
        if tot_vol > 0:
            weighted_delay = sum(d * v for d, v in zip(approach_delays, approach_volumes)) / tot_vol
            return round(float(weighted_delay), 2)

    return round(float(np.mean(approach_delays)), 2)


def evaluate_queue_objective(
    approach_queues: List[float],
    aggregation: str = "sum",
) -> float:
    """Compute overall intersection queue length objective score (Lower is Better).

    Technical Definition & Engineering Notes:
    - This metric calculates the Aggregate Queue Length in METERS across all approaches,
      representing the cumulative spatial extent of vehicle queues at the intersection.
    - IMPORTANT: This is NOT the count of queued vehicles (kendaraan antre). Converting to
      vehicle count requires dividing by the average effective vehicle length (pcu spacing ~ 5-6 m/smp).
    - Aggregation types supported:
        * 'sum': Aggregate spatial queue length across all approaches (default).
        * 'mean': Average queue reach across approaches.
        * 'max': Critical bottleneck queue length (longest single approach queue).

    Parameters
    ----------
    approach_queues : list of float
        Predicted physical queue length (meter) for each approach.
    aggregation : str, optional
        'sum', 'mean', or 'max'. Default is 'sum'.

    Returns
    -------
    float
        Aggregated physical queue length metric in meters.
    """
    if not approach_queues:
        return 0.0

    agg_lower = aggregation.lower().strip()
    if agg_lower == "mean":
        return round(float(np.mean(approach_queues)), 2)
    elif agg_lower == "max":
        return round(float(np.max(approach_queues)), 2)
    else:
        # Default: Total aggregate physical queue length in meters
        return round(float(np.sum(approach_queues)), 2)


def compute_pareto_front(
    candidates_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Identify true Pareto-optimal (non-dominated) solutions for Delay vs Queue Length.

    A candidate A strictly dominates candidate B (A < B) if:
        Delay(A) <= Delay(B) AND Queue(A) <= Queue(B)
        AND (Delay(A) < Delay(B) OR Queue(A) < Queue(B))

    A candidate is Pareto-optimal (non-dominated) if no other candidate in the pool dominates it.

    Parameters
    ----------
    candidates_records : list of dict
        Candidate records containing 'Intersection_Delay' and 'Intersection_Queue'.

    Returns
    -------
    list of dict
        Filtered subset of candidate records that lie strictly on the Pareto frontier,
        sorted by Intersection_Delay ascending.
    """
    if not candidates_records:
        return []

    pareto_candidates = []

    for idx, cand_a in enumerate(candidates_records):
        d_a = cand_a.get("Intersection_Delay", float("inf"))
        q_a = cand_a.get("Intersection_Queue", float("inf"))
        is_dominated = False

        for jdx, cand_b in enumerate(candidates_records):
            if idx == jdx:
                continue
            d_b = cand_b.get("Intersection_Delay", float("inf"))
            q_b = cand_b.get("Intersection_Queue", float("inf"))

            # Check if cand_b dominates cand_a
            if (d_b <= d_a and q_b <= q_a) and (d_b < d_a or q_b < q_a):
                is_dominated = True
                break

        cand_a["is_pareto_optimal"] = not is_dominated
        if not is_dominated:
            pareto_candidates.append(cand_a)

    # Sort Pareto front by Delay ascending (which naturally sorts Queue descending)
    pareto_candidates.sort(key=lambda c: c.get("Intersection_Delay", 0.0))
    return pareto_candidates


def evaluate_multi_objective(
    candidates_records: List[Dict[str, Any]],
    delay_weight: float = 0.5,
    queue_weight: float = 0.5,
) -> List[Dict[str, Any]]:
    """Compute normalized composite multi-objective score for all candidate signal plans.

    Normalizes Delay and Queue Length onto a [0.0, 1.0] scale across the candidate pool:
        Normalized_Metric = (Metric - Min) / (Max - Min + eps)
        Composite_Score = delay_weight * Norm_Delay + queue_weight * Norm_Queue

    Parameters
    ----------
    candidates_records : list of dict
        Candidate records containing 'Intersection_Delay' and 'Intersection_Queue'.
    delay_weight : float
        Weight assigned to delay minimization (default: 0.5).
    queue_weight : float
        Weight assigned to queue minimization (default: 0.5).

    Returns
    -------
    list of dict
        Enriched records with 'Norm_Delay', 'Norm_Queue', and 'Composite_Score'.
    """
    if not candidates_records:
        return []

    # Enforce normalized weights
    tot_weight = delay_weight + queue_weight
    if tot_weight <= 0:
        delay_weight, queue_weight = 0.5, 0.5
    else:
        delay_weight = delay_weight / tot_weight
        queue_weight = queue_weight / tot_weight

    delays = [c.get("Intersection_Delay", 0.0) for c in candidates_records]
    queues = [c.get("Intersection_Queue", 0.0) for c in candidates_records]

    d_min, d_max = min(delays), max(delays)
    q_min, q_max = min(queues), max(queues)

    eps = 1e-6
    d_range = (d_max - d_min) if (d_max - d_min) > eps else 1.0
    q_range = (q_max - q_min) if (q_max - q_min) > eps else 1.0

    for rec in candidates_records:
        d_val = rec.get("Intersection_Delay", 0.0)
        q_val = rec.get("Intersection_Queue", 0.0)

        norm_d = (d_val - d_min) / d_range
        norm_q = (q_val - q_min) / q_range
        score = (delay_weight * norm_d) + (queue_weight * norm_q)

        rec["Norm_Delay"] = round(float(norm_d), 4)
        rec["Norm_Queue"] = round(float(norm_q), 4)
        rec["Composite_Score"] = round(float(score), 4)
        rec["Delay_Weight"] = round(float(delay_weight), 2)
        rec["Queue_Weight"] = round(float(queue_weight), 2)

    return candidates_records
