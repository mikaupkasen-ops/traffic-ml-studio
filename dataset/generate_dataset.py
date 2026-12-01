"""Synthetic Traffic Intersection Dataset Generator (Revised Version).

Generates realistic signalized intersection traffic data based on
traffic flow principles with strict physical consistency checks.

Formulation notes:
- Signal timing satisfies exact physical balance: Cycle_Time = Effective_Green + Red_Time + Lost_Time.
- Delay combines a modified Webster (1958) uniform delay term with an Akcelik (1980)-inspired
  overflow delay transition model for oversaturated conditions.
- Queue length is based on red-interval vehicle arrival accumulation and overflow queue per lane.
- Noise is sampled from calibrated Normal (Gaussian) distributions.

Seed: 42
Rows: 1,500
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


def generate_synthetic_traffic_data(
    num_samples: int = 1500,
    random_seed: int = 42,
    output_path: str = "dataset/dummy_traffic.csv",
) -> pd.DataFrame:
    """Generate synthetic signalized intersection dataset with physically consistent parameters.

    Parameters
    ----------
    num_samples : int
        Number of observation rows to generate (default: 1500).
    random_seed : int
        Seed for pseudo-random number generator (default: 42).
    output_path : str
        Relative or absolute path to save the generated CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame containing synthetic features and targets.
    """
    np.random.seed(random_seed)

    # 1. Approach Lanes (1 to 4 lanes)
    lanes = np.random.choice([1, 2, 3, 4], size=num_samples, p=[0.25, 0.45, 0.20, 0.10])

    # 2. Total Cycle Time C (seconds): typically 50 to 140 seconds
    cycle_time = np.random.uniform(50.0, 140.0, size=num_samples).round(1)

    # 3. Lost time per cycle L (seconds: yellow + all-red, typically 3.0 to 6.0 seconds)
    lost_time = np.random.uniform(3.0, 6.0, size=num_samples).round(1)

    # 4. Signal timing bounds:
    # We require minimum effective green g >= 12.0s and minimum red r >= 18.0s.
    # Total available time for green and red: C - L.
    # Therefore: g_max = C - L - 18.0s, and g_min = 12.0s.
    # We sample green ratio lambda in [g_min / C, g_max / C] to guarantee physical consistency
    # without any post-hoc clamping that violates C = g + r + L.
    min_green_s = 12.0
    min_red_s = 18.0

    lambda_min = min_green_s / cycle_time
    lambda_max = (cycle_time - lost_time - min_red_s) / cycle_time

    # Sample green ratio uniformly between valid physical boundaries
    u = np.random.uniform(0.0, 1.0, size=num_samples)
    green_ratio = (lambda_min + u * (lambda_max - lambda_min)).round(3)

    # 5. Effective Green Time g (seconds)
    effective_green = (cycle_time * green_ratio).round(1)

    # 6. Red Time r (seconds): r = C - g - L (guaranteed >= 18.0s and g + r + L == C)
    red_time = (cycle_time - effective_green - lost_time).round(1)

    # Verify physical timing balance
    timing_discrepancy = np.abs(cycle_time - (effective_green + red_time + lost_time))
    if np.any(timing_discrepancy > 0.25):
        raise ValueError("Physical timing balance violation detected in synthetic signal generation.")

    # 7. Saturation Flow Rate S (pcu/hour/lane): typically 1700 - 1950 pcu/h/lane
    saturation_flow_per_lane = np.random.normal(1850.0, 75.0, size=num_samples).round(1)
    total_saturation_flow = (saturation_flow_per_lane * lanes).round(1)

    # 8. Capacity c = S * (g / C) (pcu/hour)
    capacity = (total_saturation_flow * (effective_green / cycle_time)).round(1)

    # 9. Degree of Saturation (DS / x):
    # Sample a multimodal operational distribution:
    # - Undersaturated (x in [0.25, 0.70]) -> 40%
    # - Near capacity (x in [0.70, 0.95]) -> 35%
    # - Oversaturated (x in [0.95, 1.42]) -> 25%
    n_undersat = int(0.40 * num_samples)
    n_nearsat = int(0.35 * num_samples)
    n_oversat = num_samples - n_undersat - n_nearsat

    ds_undersat = np.random.uniform(0.25, 0.70, size=n_undersat)
    ds_nearsat = np.random.uniform(0.70, 0.95, size=n_nearsat)
    ds_oversat = np.random.uniform(0.95, 1.42, size=n_oversat)

    degree_of_saturation = np.concatenate([ds_undersat, ds_nearsat, ds_oversat])
    shuffle_indices = np.random.permutation(num_samples)
    degree_of_saturation = degree_of_saturation[shuffle_indices].round(3)

    # 10. Traffic Volume q = DS * Capacity (pcu/hour)
    traffic_volume = (degree_of_saturation * capacity).round(1)

    # Re-align DS to ensure exact algebraic consistency Q / c == DS
    degree_of_saturation = (traffic_volume / capacity).round(3)

    # 11. Target 1: Delay (seconds/pcu)
    # Note on Traffic Theory vs Synthetic Implementation:
    # - In Webster's original 1958 theory, uniform delay d1 = [C * (1 - lambda)^2] / [2 * (1 - lambda * x)]
    #   is derived under steady-state conditions strictly for x < 1.0.
    # - For this synthetic simulation, denominator is bounded by min(x, 0.98) to prevent
    #   asymptotic divergence at x = 1.0.
    # - Overflow delay d2 adopts an Akcelik (1980) coordinate-transformation structure:
    #   d2 = 900 * T * [(x - 1) + sqrt((x - 1)^2 + (16 * k * x) / (c * T))]
    #   where T = 0.25h (15 min period), k = 0.5 (signal calibration parameter).
    # This combination is a modified synthetic modeling approach, NOT a literal field execution of MKJI/HCM.
    T = 0.25  # 15 minutes
    k = 0.5

    lam = effective_green / cycle_time
    x = degree_of_saturation

    d1 = (0.5 * cycle_time * (1.0 - lam) ** 2) / (1.0 - np.minimum(x, 0.98) * lam)

    # Overflow delay term
    term1 = x - 1.0
    term2 = np.sqrt(term1 ** 2 + (16.0 * k * x) / np.maximum(capacity * T, 50.0))
    d2 = 900.0 * T * (term1 + term2)
    d2 = np.maximum(d2, 0.0)

    # Stochastic noise from Normal (Gaussian) distribution
    noise_delay = np.random.normal(0.0, 2.5, size=num_samples)
    delay = np.maximum(d1 + d2 + noise_delay, 3.0).round(2)

    # 12. Target 2: Queue Length (meters)
    # Note on Traffic Theory vs Synthetic Implementation:
    # - Uniform arrival queue N1 is estimated from arrival rate q (pcu/s) and red time r:
    #   N1 = (q * r) / (1 - q / S)
    # - Overflow residual queue N2 accumulates residual demand:
    #   N2 = max(0, (q_hour - capacity) * T) * 0.7
    # - Total queue per lane = (N1 + N2) / lanes.
    # - Distance footprint in meters uses average space per pcu (6.0 - 7.0 m/pcu)
    #   plus stochastic Gaussian noise.
    # This is a modified queuing model for simulation purposes.
    q_sec = traffic_volume / 3600.0
    s_sec = total_saturation_flow / 3600.0

    n1_queue = (q_sec * red_time) / np.maximum(1.0 - (q_sec / s_sec), 0.08)
    n2_queue = np.maximum(0.0, (traffic_volume - capacity) * T) * 0.7

    total_queue_vehicles = (n1_queue + n2_queue) / lanes
    space_per_vehicle = np.random.uniform(6.0, 7.0, size=num_samples)
    noise_queue = np.random.normal(0.0, 4.0, size=num_samples)

    queue_length = (total_queue_vehicles * space_per_vehicle) + noise_queue
    queue_length = np.maximum(queue_length, 2.0).round(2)

    # Assemble into DataFrame
    df = pd.DataFrame(
        {
            "Traffic_Volume": traffic_volume,
            "Capacity": capacity,
            "Degree_of_Saturation": degree_of_saturation,
            "Cycle_Time": cycle_time,
            "Effective_Green_Time": effective_green,
            "Red_Time": red_time,
            "Green_Ratio": green_ratio,
            "Approach_Lanes": lanes,
            "Delay": delay,
            "Queue_Length": queue_length,
        }
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    print(f"Revised synthetic traffic dataset generated successfully at: {out_file.resolve()}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    generate_synthetic_traffic_data()
