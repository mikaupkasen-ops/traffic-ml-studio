"""SUMO Demand Generator: Converts Traffic_Volume into Microscopic Vehicle Arrivals."""

from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from simulation.simulation_config import ApproachConfig


class DemandGenerator:
    """Generates deterministic microscopic vehicle arrival demand from approach traffic volumes."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("dataset/simulation/demand")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_departures(
        self,
        approaches: List[ApproachConfig],
        duration_s: float = 180.0,
        random_seed: int = 42,
        pcu_factor: float = 1.0,
    ) -> List[Dict]:
        """Generate microscopic vehicle departures using a reproducible pseudo-random seed."""
        rng = random.Random(random_seed)
        vehicles = []

        # Turn distribution: 15% right, 70% thru, 15% left
        turn_options = ["right", "thru", "left"]
        turn_weights = [0.15, 0.70, 0.15]

        # Route mapping (inflow edge -> outflow edge per turn)
        route_map = {
            "Northbound": {"right": ("N_in", "W_out"), "thru": ("N_in", "S_out"), "left": ("N_in", "E_out")},
            "Southbound": {"right": ("S_in", "E_out"), "thru": ("S_in", "N_out"), "left": ("S_in", "W_out")},
            "Eastbound": {"right": ("E_in", "N_out"), "thru": ("E_in", "W_out"), "left": ("E_in", "S_out")},
            "Westbound": {"right": ("W_in", "S_out"), "thru": ("W_in", "E_out"), "left": ("W_in", "N_out")},
        }

        veh_counter = 0
        for app in approaches:
            vol_veh_per_sec = (app.traffic_volume * pcu_factor) / 3600.0
            if vol_veh_per_sec <= 0:
                continue

            mean_headway = 1.0 / vol_veh_per_sec
            current_time = rng.uniform(0.5, mean_headway * 0.8)

            while current_time < duration_s:
                turn = rng.choices(turn_options, weights=turn_weights, k=1)[0]
                edges = route_map[app.approach_id][turn]
                lane_choice = 0 if turn == "right" else (1 if turn == "left" else rng.choice([0, 1]))

                vehicles.append({
                    "id": f"veh_{app.approach_id[:1]}_{veh_counter}",
                    "approach": app.approach_id,
                    "phase_id": app.phase_id,
                    "depart": round(current_time, 2),
                    "from_edge": edges[0],
                    "to_edge": edges[1],
                    "turn": turn,
                    "lane": lane_choice,
                    "vtype": "car",
                })
                veh_counter += 1

                # Headway distribution (Exponential with minimum safety gap of 1.2s)
                headway = max(1.2, rng.expovariate(vol_veh_per_sec))
                current_time += headway

        # Sort all departures chronologically
        vehicles.sort(key=lambda v: v["depart"])
        return vehicles

    def write_routes_xml(
        self,
        vehicles: List[Dict],
        filename: str = "intersection.rou.xml",
    ) -> Path:
        """Write standard SUMO .rou.xml route definition file."""
        file_path = self.output_dir / filename
        root = ET.Element("routes")

        # Standard passenger car vehicle type
        ET.SubElement(
            root,
            "vType",
            id="car",
            accel="2.6",
            decel="4.5",
            sigma="0.5",
            length="5.0",
            minGap="2.5",
            maxSpeed="13.89",
            color="0.15,0.39,0.92",  # Modern primary blue
        )

        # Unique routes
        unique_routes = set((v["from_edge"], v["to_edge"]) for v in vehicles)
        route_ids = {}
        for idx, (f_edge, t_edge) in enumerate(sorted(unique_routes)):
            r_id = f"route_{f_edge}_{t_edge}"
            route_ids[(f_edge, t_edge)] = r_id
            ET.SubElement(root, "route", id=r_id, edges=f"{f_edge} {t_edge}")

        # Vehicle instances
        for v in vehicles:
            r_id = route_ids[(v["from_edge"], v["to_edge"])]
            ET.SubElement(
                root,
                "vehicle",
                id=v["id"],
                type="car",
                route=r_id,
                depart=f"{v['depart']:.2f}",
                departLane=str(v["lane"]),
                departSpeed="10.0",
            )

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(file_path, encoding="utf-8", xml_declaration=True)
        return file_path
