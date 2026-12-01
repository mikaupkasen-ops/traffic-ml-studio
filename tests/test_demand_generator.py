"""Unit tests for simulation.demand_generator."""

from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import pytest

from simulation.demand_generator import DemandGenerator
from simulation.simulation_config import ApproachConfig


@pytest.fixture
def temp_demand_dir():
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_approaches():
    return [
        ApproachConfig("Northbound", 1, 1200.0, 1800.0, 2),
        ApproachConfig("Southbound", 1, 1100.0, 1800.0, 2),
        ApproachConfig("Eastbound", 2, 900.0, 1800.0, 2),
        ApproachConfig("Westbound", 2, 850.0, 1800.0, 2),
    ]


def test_generate_departures_reproducibility(temp_demand_dir, sample_approaches):
    gen = DemandGenerator(output_dir=temp_demand_dir)

    vehs1 = gen.generate_departures(sample_approaches, duration_s=180.0, random_seed=42)
    vehs2 = gen.generate_departures(sample_approaches, duration_s=180.0, random_seed=42)

    assert len(vehs1) > 0
    assert len(vehs1) == len(vehs2)
    assert [v["id"] for v in vehs1] == [v["id"] for v in vehs2]
    assert [v["depart"] for v in vehs1] == [v["depart"] for v in vehs2]


def test_generate_departures_volume_scaling(temp_demand_dir):
    gen = DemandGenerator(output_dir=temp_demand_dir)

    low_app = [ApproachConfig("Northbound", 1, 300.0, 1800.0, 2)]
    high_app = [ApproachConfig("Northbound", 1, 1500.0, 1800.0, 2)]

    low_vehs = gen.generate_departures(low_app, duration_s=360.0, random_seed=42)
    high_vehs = gen.generate_departures(high_app, duration_s=360.0, random_seed=42)

    assert len(high_vehs) > len(low_vehs) * 3


def test_turn_proportions(temp_demand_dir, sample_approaches):
    gen = DemandGenerator(output_dir=temp_demand_dir)
    vehs = gen.generate_departures(sample_approaches, duration_s=1800.0, random_seed=123)

    assert len(vehs) > 100
    thru_count = sum(1 for v in vehs if v["turn"] == "thru")
    right_count = sum(1 for v in vehs if v["turn"] == "right")
    left_count = sum(1 for v in vehs if v["turn"] == "left")

    total = len(vehs)
    thru_ratio = thru_count / total
    assert 0.60 <= thru_ratio <= 0.80  # Target ~70%
    assert right_count > 0
    assert left_count > 0


def test_write_routes_xml(temp_demand_dir, sample_approaches):
    gen = DemandGenerator(output_dir=temp_demand_dir)
    vehs = gen.generate_departures(sample_approaches, duration_s=90.0, random_seed=42)
    rou_file = gen.write_routes_xml(vehs, filename="test.rou.xml")

    assert rou_file.exists()
    tree = ET.parse(rou_file)
    root = tree.getroot()
    assert root.tag == "routes"

    vtype = root.find("vType")
    assert vtype is not None
    assert vtype.get("id") == "car"

    xml_vehs = root.findall("vehicle")
    assert len(xml_vehs) == len(vehs)
    assert xml_vehs[0].get("id") == vehs[0]["id"]
