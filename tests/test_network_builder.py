"""Unit tests for simulation.network_builder."""

from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import pytest

from simulation.network_builder import NetworkBuilder
from simulation.simulation_config import SignalTimingPlan


@pytest.fixture
def temp_network_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


def test_generate_node_xml(temp_network_dir):
    builder = NetworkBuilder(output_dir=temp_network_dir)
    nod_file = builder.generate_node_xml("test.nod.xml")

    assert nod_file.exists()
    tree = ET.parse(nod_file)
    root = tree.getroot()
    assert root.tag == "nodes"

    nodes = {node.get("id"): node for node in root.findall("node")}
    assert "J0" in nodes
    assert nodes["J0"].get("type") == "traffic_light"
    assert "N_end" in nodes
    assert "S_end" in nodes
    assert "E_end" in nodes
    assert "W_end" in nodes


def test_generate_edge_xml(temp_network_dir):
    builder = NetworkBuilder(output_dir=temp_network_dir)
    edg_file = builder.generate_edge_xml(lanes=2, speed=13.89, filename="test.edg.xml")

    assert edg_file.exists()
    tree = ET.parse(edg_file)
    root = tree.getroot()
    assert root.tag == "edges"

    edge_ids = [edge.get("id") for edge in root.findall("edge")]
    expected_in = ["N_in", "S_in", "E_in", "W_in"]
    expected_out = ["N_out", "S_out", "E_out", "W_out"]

    for eid in expected_in + expected_out:
        assert eid in edge_ids


def test_generate_connection_xml(temp_network_dir):
    builder = NetworkBuilder(output_dir=temp_network_dir)
    con_file = builder.generate_connection_xml("test.con.xml")

    assert con_file.exists()
    tree = ET.parse(con_file)
    root = tree.getroot()
    assert root.tag == "connections"
    connections = root.findall("connection")
    assert len(connections) >= 8  # At least through and turn connections


def test_generate_traffic_light_xml(temp_network_dir):
    builder = NetworkBuilder(output_dir=temp_network_dir)
    plan = SignalTimingPlan(
        cycle_time=90.0,
        phase_1_green=44.0,
        phase_2_green=40.0,
        yellow_time=3.0,
        all_red_time=0.0,
    )
    tll_file = builder.generate_traffic_light_xml(plan=plan, filename="test.tll.xml")

    assert tll_file.exists()
    tree = ET.parse(tll_file)
    root = tree.getroot()
    tl_logic = root.find("tlLogic")
    assert tl_logic is not None
    assert tl_logic.get("id") == "J0"

    phases = tl_logic.findall("phase")
    assert len(phases) == 4

    durations = [float(p.get("duration")) for p in phases]
    assert durations == [44.0, 3.0, 40.0, 3.0]
    assert sum(durations) == 90.0


def test_build_network_creates_net_file(temp_network_dir):
    builder = NetworkBuilder(output_dir=temp_network_dir)
    plan = SignalTimingPlan(cycle_time=90.0, phase_1_green=42.0, phase_2_green=42.0, yellow_time=3.0)
    net_file = builder.build_network(plan=plan, net_filename="test.net.xml")

    assert net_file.exists()
    assert net_file.suffix == ".xml"
