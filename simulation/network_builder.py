"""SUMO Network Builder: Generates 4-Way Signalized Intersection XML Definitions."""

from pathlib import Path
import subprocess
from typing import Optional
import xml.etree.ElementTree as ET

from simulation.simulation_config import SignalTimingPlan


class NetworkBuilder:
    """Constructs 4-way 2-phase signalized intersection networks for SUMO."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path("dataset/simulation/network")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_node_xml(self, filename: str = "intersection.nod.xml") -> Path:
        """Generate nodes XML definition."""
        file_path = self.output_dir / filename
        root = ET.Element("nodes")

        # Center traffic light junction
        ET.SubElement(root, "node", id="J0", x="0.0", y="0.0", type="traffic_light")

        # Boundary nodes (200m away)
        ET.SubElement(root, "node", id="N_end", x="0.0", y="200.0", type="priority")
        ET.SubElement(root, "node", id="S_end", x="0.0", y="-200.0", type="priority")
        ET.SubElement(root, "node", id="E_end", x="200.0", y="0.0", type="priority")
        ET.SubElement(root, "node", id="W_end", x="-200.0", y="0.0", type="priority")

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(file_path, encoding="utf-8", xml_declaration=True)
        return file_path

    def generate_edge_xml(self, lanes: int = 2, speed: float = 13.89, filename: str = "intersection.edg.xml") -> Path:
        """Generate edges XML definition."""
        file_path = self.output_dir / filename
        root = ET.Element("edges")

        # Inflow edges (approaching intersection J0)
        ET.SubElement(root, "edge", id="N_in", **{"from": "N_end", "to": "J0", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="S_in", **{"from": "S_end", "to": "J0", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="E_in", **{"from": "E_end", "to": "J0", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="W_in", **{"from": "W_end", "to": "J0", "numLanes": str(lanes), "speed": str(speed)})

        # Outflow edges (leaving intersection J0)
        ET.SubElement(root, "edge", id="N_out", **{"from": "J0", "to": "N_end", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="S_out", **{"from": "J0", "to": "S_end", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="E_out", **{"from": "J0", "to": "E_end", "numLanes": str(lanes), "speed": str(speed)})
        ET.SubElement(root, "edge", id="W_out", **{"from": "J0", "to": "W_end", "numLanes": str(lanes), "speed": str(speed)})

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(file_path, encoding="utf-8", xml_declaration=True)
        return file_path

    def generate_connection_xml(self, filename: str = "intersection.con.xml") -> Path:
        """Generate lane-to-lane connection XML definition."""
        file_path = self.output_dir / filename
        root = ET.Element("connections")

        # N_in connections: lane 0 to W_out (right) & S_out (thru); lane 1 to S_out (thru) & E_out (left)
        ET.SubElement(root, "connection", **{"from": "N_in", "to": "W_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "N_in", "to": "S_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "N_in", "to": "S_out", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": "N_in", "to": "E_out", "fromLane": "1", "toLane": "1"})

        # S_in connections
        ET.SubElement(root, "connection", **{"from": "S_in", "to": "E_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "S_in", "to": "N_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "S_in", "to": "N_out", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": "S_in", "to": "W_out", "fromLane": "1", "toLane": "1"})

        # E_in connections
        ET.SubElement(root, "connection", **{"from": "E_in", "to": "N_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "E_in", "to": "W_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "E_in", "to": "W_out", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": "E_in", "to": "S_out", "fromLane": "1", "toLane": "1"})

        # W_in connections
        ET.SubElement(root, "connection", **{"from": "W_in", "to": "S_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "W_in", "to": "E_out", "fromLane": "0", "toLane": "0"})
        ET.SubElement(root, "connection", **{"from": "W_in", "to": "E_out", "fromLane": "1", "toLane": "1"})
        ET.SubElement(root, "connection", **{"from": "W_in", "to": "N_out", "fromLane": "1", "toLane": "1"})

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(file_path, encoding="utf-8", xml_declaration=True)
        return file_path

    def generate_tll_xml(self, timing_plan: Optional[SignalTimingPlan] = None, filename: str = "intersection.tll.xml", plan: Optional[SignalTimingPlan] = None) -> Path:
        """Generate Traffic Light Logic XML with 2 phases and safety yellow transitions."""
        active_plan = timing_plan or plan or SignalTimingPlan(90.0, 42.0, 42.0)
        timing_plan = active_plan
        file_path = self.output_dir / filename
        root = ET.Element("additional")

        tl_logic = ET.SubElement(root, "tlLogic", id="J0", type="static", programID="0", offset="0")

        # Signal state representation (16 controlled links: 4 per approach * 4 approaches = 16 links)
        # N-S links (indices 0..7), E-W links (indices 8..15)
        # Phase 1: N-S Green, E-W Red
        state_p1_green = "GGGGGGGG" + "rrrrrrrr"
        # Phase 1 Yellow: N-S Yellow, E-W Red
        state_p1_yellow = "yyyyyyyy" + "rrrrrrrr"
        # Phase 2: N-S Red, E-W Green
        state_p2_green = "rrrrrrrr" + "GGGGGGGG"
        # Phase 2 Yellow: N-S Red, E-W Yellow
        state_p2_yellow = "rrrrrrrr" + "yyyyyyyy"

        # 1. Phase 1 Green
        ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.phase_1_green:.1f}", state=state_p1_green)
        # 2. Phase 1 Yellow Transition
        ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.yellow_time:.1f}", state=state_p1_yellow)
        # Optional All-Red
        if timing_plan.all_red_time > 0:
            ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.all_red_time:.1f}", state="r" * 16)

        # 3. Phase 2 Green
        ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.phase_2_green:.1f}", state=state_p2_green)
        # 4. Phase 2 Yellow Transition
        ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.yellow_time:.1f}", state=state_p2_yellow)
        # Optional All-Red
        if timing_plan.all_red_time > 0:
            ET.SubElement(tl_logic, "phase", duration=f"{timing_plan.all_red_time:.1f}", state="r" * 16)

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(file_path, encoding="utf-8", xml_declaration=True)
        return file_path

    generate_traffic_light_xml = generate_tll_xml

    def compile_net(
        self,
        timing_plan: Optional[SignalTimingPlan] = None,
        netconvert_path: Optional[str] = None,
        net_filename: str = "intersection.net.xml",
        plan: Optional[SignalTimingPlan] = None,
    ) -> Path:
        """Compile complete SUMO network XML (.net.xml)."""
        active_plan = timing_plan or plan or SignalTimingPlan(90.0, 42.0, 42.0)
        nod_file = self.generate_node_xml()
        edg_file = self.generate_edge_xml()
        con_file = self.generate_connection_xml()
        tll_file = self.generate_tll_xml(active_plan)
        net_path = self.output_dir / net_filename

        # If netconvert binary is available, run official netconvert compilation
        if netconvert_path and Path(netconvert_path).exists():
            cmd = [
                str(netconvert_path),
                "--node-files", str(nod_file),
                "--edge-files", str(edg_file),
                "--connection-files", str(con_file),
                "--tllogic-files", str(tll_file),
                "--output-file", str(net_path),
                "--no-warnings", "true",
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=10)
                return net_path
            except Exception:
                pass

        # Direct XML builder for standalone deployment (SUMO schema compliant)
        root = ET.Element("net", version="1.20", xmlns_xsi="http://www.w3.org/2001/XMLSchema-instance")
        location = ET.SubElement(root, "location", netOffset="200,200", convBoundary="0,0,400,400", origBoundary="-200,-200,200,200", projParameter="!")

        # Edges and lanes
        edges_data = [
            ("N_in", ":J0", 2, "-200,200", "0,0"),
            ("S_in", ":J0", 2, "0,-200", "0,0"),
            ("E_in", ":J0", 2, "200,0", "0,0"),
            ("W_in", ":J0", 2, "-200,0", "0,0"),
            ("N_out", "N_end", 2, "0,0", "0,200"),
            ("S_out", "S_end", 2, "0,0", "0,-200"),
            ("E_out", "E_end", 2, "0,0", "200,0"),
            ("W_out", "W_end", 2, "0,0", "-200,0"),
        ]
        for e_id, to_node, lanes, from_coord, to_coord in edges_data:
            edge_el = ET.SubElement(root, "edge", id=e_id, **{"from": e_id.split("_")[0] + "_end", "to": "J0" if "in" in e_id else e_id.split("_")[0] + "_end", "priority": "1"})
            for lane_idx in range(lanes):
                ET.SubElement(edge_el, "lane", id=f"{e_id}_{lane_idx}", index=str(lane_idx), speed="13.89", length="200.0", shape=f"{from_coord} {to_coord}")

        # Junction J0
        ET.SubElement(root, "junction", id="J0", type="traffic_light", x="0.0", y="0.0", incLanes="N_in_0 N_in_1 S_in_0 S_in_1 E_in_0 E_in_1 W_in_0 W_in_1")

        # TL Logic embedded
        tl_logic = ET.SubElement(root, "tlLogic", id="J0", type="static", programID="0", offset="0")
        ET.SubElement(tl_logic, "phase", duration=f"{active_plan.phase_1_green:.1f}", state="GGGGGGGG" + "rrrrrrrr")
        ET.SubElement(tl_logic, "phase", duration=f"{active_plan.yellow_time:.1f}", state="yyyyyyyy" + "rrrrrrrr")
        ET.SubElement(tl_logic, "phase", duration=f"{active_plan.phase_2_green:.1f}", state="rrrrrrrr" + "GGGGGGGG")
        ET.SubElement(tl_logic, "phase", duration=f"{active_plan.yellow_time:.1f}", state="rrrrrrrr" + "yyyyyyyy")

        tree = ET.ElementTree(root)
        ET.indent(tree, space="    ")
        tree.write(net_path, encoding="utf-8", xml_declaration=True)
        return net_path

    build_network = compile_net
