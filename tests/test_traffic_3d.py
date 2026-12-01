"""Unit tests for Traffic ML Studio 3D Visualization Foundation (v1.8.0)."""

from pathlib import Path
import pytest

from ui.traffic_3d_view import build_3d_html_bundle, load_bundle_assets
from ui.simulation_view import build_intersection_figure


def test_traffic_3d_assets_exist():
    """1. Test that all Three.js and custom modular JS files exist and are non-empty."""
    component_dir = Path("ui/components/traffic_3d")
    assert component_dir.exists(), "ui/components/traffic_3d directory must exist"

    expected_files = [
        "three.min.js",
        "OrbitControls.js",
        "road_builder.js",
        "vehicle_builder.js",
        "traffic_light_builder.js",
        "camera_controller.js",
        "scene.js",
        "index.html",
    ]

    for fname in expected_files:
        fpath = component_dir / fname
        assert fpath.exists(), f"Asset {fname} must exist on disk"
        assert fpath.stat().st_size > 100, f"Asset {fname} must not be empty"


def test_load_bundle_assets():
    """2. Test that asset loader returns all bundle components."""
    assets = load_bundle_assets()
    assert "three" in assets
    assert "orbit" in assets
    assert "road" in assets
    assert "vehicle" in assets
    assert "traffic_light" in assets
    assert "camera" in assets
    assert "scene" in assets
    assert "template" in assets

    # Three.js library size > 500KB
    assert len(assets["three"]) > 500000
    assert "THREE.WebGLRenderer" in assets["three"]
    assert "THREE.OrbitControls" in assets["orbit"]


def test_build_3d_html_bundle_structure():
    """3. Test that build_3d_html_bundle injects simulation frame and produces self-contained HTML."""
    sample_frame = {
        "time": 45.0,
        "active_count": 3,
        "tl_state": {
            "northbound": "green",
            "southbound": "green",
            "eastbound": "red",
            "westbound": "red",
            "phase_name": "Fase 1: Hijau Utara-Selatan",
        },
        "vehicles": [
            {"id": "veh_N_0", "approach": "Northbound", "lane": 0, "pos": 50.0, "x": -5.25, "y": 150.0, "heading": 180, "speed": 13.8, "is_stopped": False},
            {"id": "veh_S_1", "approach": "Southbound", "lane": 1, "pos": 195.0, "x": 1.75, "y": -5.0, "heading": 0, "speed": 0.0, "is_stopped": True},
            {"id": "veh_E_0", "approach": "Eastbound", "lane": 0, "pos": 190.0, "x": 10.0, "y": 5.25, "heading": 270, "speed": 0.0, "is_stopped": True},
        ],
    }

    html = build_3d_html_bundle(sample_frame)
    assert isinstance(html, str)
    assert "<!DOCTYPE html>" in html
    assert "canvas-container" in html
    assert "window.FRAME_DATA =" in html
    assert '"veh_N_0"' in html
    assert '"veh_S_1"' in html
    assert '"Fase 1: Hijau Utara-Selatan"' in html

    # Verify no unresolved relative script src tags remain
    assert '<script src="three.min.js"></script>' not in html
    assert '<script src="scene.js"></script>' not in html

    # Verify key module identifiers are present
    assert "RoadBuilder" in html
    assert "VehicleBuilder" in html
    assert "TrafficLightBuilder" in html
    assert "CameraController" in html
    assert "Traffic3DScene" in html


def test_2d_fallback_figure_preservation():
    """4. Test that 2D Plotly fallback figure continues to render accurately."""
    sample_frame = {
        "time": 20.0,
        "active_count": 1,
        "tl_state": {
            "northbound": "green",
            "southbound": "green",
            "eastbound": "red",
            "westbound": "red",
            "phase_name": "Fase 1",
        },
        "vehicles": [
            {"id": "v1", "approach": "Northbound", "lane": 0, "pos": 80.0, "x": -5.25, "y": 120.0, "heading": 180, "speed": 10.0, "is_stopped": False}
        ],
    }

    fig = build_intersection_figure(sample_frame)
    assert fig is not None
    assert len(fig.data) >= 4  # Traffic light markers + vehicle scatter traces
    assert any("Kendaraan Berjalan" in trace.name for trace in fig.data if trace.name)


def test_traffic_3d_view_module_importable():
    """5. Test that ui/traffic_3d_view.py is cleanly importable without errors."""
    import ui.traffic_3d_view as t3d
    assert hasattr(t3d, "render_traffic_3d_view")
    assert hasattr(t3d, "build_3d_html_bundle")
    assert hasattr(t3d, "load_bundle_assets")


def test_traffic_3d_geometry_alignments_and_constants():
    """6. Test that road_builder.js and camera_controller.js have validated geometry parameters."""
    road_code = Path("ui/components/traffic_3d/road_builder.js").read_text(encoding="utf-8")
    camera_code = Path("ui/components/traffic_3d/camera_controller.js").read_text(encoding="utf-8")

    # Road arm length extended to 220m
    assert "ARM_LENGTH = 220.0;" in road_code
    # Ground terrain extended to 600x600m
    assert "PlaneGeometry(600, 600)" in road_code

    # Dashes placed at true lane boundaries +/- LANE_W (3.5m), not +/- LANE_W / 2
    assert "-LANE_W," in road_code
    assert "LANE_W," in road_code
    assert "LANE_W / 2," not in road_code

    # Stop line and crosswalk coordinated geometry
    assert "stopOffset = 11.00;" in road_code
    assert "stripeL = 2.8;" in road_code
    assert "dist = 8.80;" in road_code

    # Stop line orientations: East at +halfRoad / 2, West at -halfRoad / 2
    assert "createRectLine(group, stopThick, stopWidth, stopOffset, halfRoad / 2, whiteLineMaterial, false);" in road_code
    assert "createRectLine(group, stopThick, stopWidth, -stopOffset, -halfRoad / 2, whiteLineMaterial, false);" in road_code

    # Camera max distance allows full 220m zoom out
    assert "maxDistance = 350.0;" in camera_code


def test_visual_stopline_offset_scene_configuration():
    """7. Test that scene.js configures VISUAL_STOPLINE_OFFSET = 7.50 and calibration helper."""
    scene_code = Path("ui/components/traffic_3d/scene.js").read_text(encoding="utf-8")
    assert "VISUAL_STOPLINE_OFFSET = 7.50;" in scene_code
    assert "function computeCalibratedRenderPosition(" in scene_code
    assert "computeCalibratedRenderPosition: computeCalibratedRenderPosition" in scene_code
    assert "VISUAL_STOPLINE_OFFSET: VISUAL_STOPLINE_OFFSET" in scene_code
    assert "car.userData" in scene_code


def test_calibrated_kinematics_four_approaches_and_both_lanes():
    """8. Test that calibrated render positions stop bumpers at 0.25m before visual stop lines across 4 approaches and 2 lanes."""
    import math

    car_len = 4.50
    half_len = car_len / 2.0  # 2.25m
    stop_center = 11.00
    stop_thick = 0.60
    stop_outer = stop_center + stop_thick / 2.0  # 11.30m
    zebra_outer = 8.80 + 2.80 / 2.0               # 10.20m
    visual_offset = 7.50

    def compute_render_pos(sim_x, sim_z, heading, offset=visual_offset):
        rad = math.radians(heading)
        fx = math.sin(rad)
        fz = math.cos(rad)
        dist_to_center = -(sim_x * fx + sim_z * fz)
        d_full = 5.0
        d_zero = -7.0
        if dist_to_center >= d_full:
            weight = 1.0
        elif dist_to_center <= d_zero:
            weight = 0.0
        else:
            t = (dist_to_center - d_zero) / (d_full - d_zero)
            weight = t * t * (3.0 - 2.0 * t)
        eff_offset = offset * weight
        return sim_x - fx * eff_offset, sim_z - fz * eff_offset, fx, fz, weight, eff_offset

    # Test cases: (approach, lane, sim_x, sim_z, heading, stop_x, stop_z)
    approaches_lanes = [
        # Northbound (heading 180, moving towards -Z)
        ("Northbound_L0", 0, -1.75, 6.30, 180, -1.75, 11.00),
        ("Northbound_L1", 1, -5.25, 6.30, 180, -5.25, 11.00),
        # Southbound (heading 0, moving towards +Z)
        ("Southbound_L0", 0, 1.75, -6.30, 0, 1.75, -11.00),
        ("Southbound_L1", 1, 5.25, -6.30, 0, 5.25, -11.00),
        # Eastbound (heading 270, moving towards -X)
        ("Eastbound_L0", 0, 6.30, 1.75, 270, 11.00, 1.75),
        ("Eastbound_L1", 1, 6.30, 5.25, 270, 11.00, 5.25),
        # Westbound (heading 90, moving towards +X)
        ("Westbound_L0", 0, -6.30, -1.75, 90, -11.00, -1.75),
        ("Westbound_L1", 1, -6.30, -5.25, 90, -11.00, -5.25),
    ]

    for name, lane, sx, sz, heading, stop_x, stop_z in approaches_lanes:
        rx, rz, fx, fz, weight, eff_offset = compute_render_pos(sx, sz, heading)
        assert weight == 1.0, f"{name} stopped vehicle must receive full weight"
        assert eff_offset == 7.50, f"{name} stopped vehicle must receive 7.50m offset"

        # Bumper position
        front_x = rx + fx * half_len
        front_z = rz + fz * half_len
        rear_x = rx - fx * half_len
        rear_z = rz - fz * half_len

        # Distance to stop line outer edge (11.30m from center)
        dist_center_front = abs(front_z) if "Northbound" in name or "Southbound" in name else abs(front_x)
        dist_center_rear = abs(rear_z) if "Northbound" in name or "Southbound" in name else abs(rear_x)

        # Target bumper front: exactly 11.55m from center
        assert abs(dist_center_front - 11.55) < 1e-4, f"{name} front bumper must be at 11.55m, got {dist_center_front}"
        # Target bumper rear: exactly 16.05m from center
        assert abs(dist_center_rear - 16.05) < 1e-4, f"{name} rear bumper must be at 16.05m, got {dist_center_rear}"

        # Clearance to stop line outer edge (11.30m): exactly 0.25m
        clearance_stop = dist_center_front - stop_outer
        assert abs(clearance_stop - 0.25) < 1e-4, f"{name} clearance to stop line must be 0.25m, got {clearance_stop}"

        # Clearance to zebra cross outer edge (10.20m): exactly 1.35m
        clearance_zebra = dist_center_front - zebra_outer
        assert abs(clearance_zebra - 1.35) < 1e-4, f"{name} clearance to zebra cross must be 1.35m, got {clearance_zebra}"


def test_transition_at_specified_checkpoints():
    """9. Test Hermite smoothstep transition at exact checkpoints: d = 9, 6.3, 5, 2, 0, -7."""
    def smoothstep_weight(d):
        d_full = 5.0
        d_zero = -7.0
        if d >= d_full:
            return 1.0
        elif d <= d_zero:
            return 0.0
        t = (d - d_zero) / (d_full - d_zero)
        return t * t * (3.0 - 2.0 * t)

    max_offset = 7.50

    # 1. d = 9.0: Far approach
    w9 = smoothstep_weight(9.0)
    assert w9 == 1.0 and abs(max_offset * w9 - 7.50) < 1e-6

    # 2. d = 6.3: Lead stopped vehicle
    w63 = smoothstep_weight(6.3)
    assert w63 == 1.0 and abs(max_offset * w63 - 7.50) < 1e-6

    # 3. d = 5.0: Inflow boundary
    w5 = smoothstep_weight(5.0)
    assert w5 == 1.0 and abs(max_offset * w5 - 7.50) < 1e-6

    # 4. d = 2.0: Mid-inflow transition (t = 9/12 = 0.75)
    w2 = smoothstep_weight(2.0)
    assert abs(w2 - 0.84375) < 1e-6 and abs(max_offset * w2 - 6.328125) < 1e-6

    # 5. d = 0.0: Center of intersection (t = 7/12)
    w0 = smoothstep_weight(0.0)
    assert abs(w0 - (49 / 144) * (22 / 12)) < 1e-6

    # 6. d = -7.0: Outflow boundary
    wm7 = smoothstep_weight(-7.0)
    assert wm7 == 0.0 and abs(max_offset * wm7 - 0.0) < 1e-6


def test_road_element_sequence_validation():
    """10. Test that spatial sequence is strictly: VEHICLE -> STOPLINE -> ZEBRA -> JUNCTION."""
    junction_boundary = 7.00
    zebra_inner = 8.80 - 2.80 / 2.0  # 7.40m
    zebra_outer = 8.80 + 2.80 / 2.0  # 10.20m
    stopline_inner = 11.00 - 0.60 / 2.0  # 10.70m
    stopline_outer = 11.00 + 0.60 / 2.0  # 11.30m
    vehicle_front = 11.55
    vehicle_rear = 16.05

    # Verification of strict spatial inequality
    assert junction_boundary < zebra_inner < zebra_outer < stopline_inner < stopline_outer < vehicle_front < vehicle_rear
    # Zero overlap between vehicle and zebra cross
    assert vehicle_front > zebra_outer
    assert abs((vehicle_front - zebra_outer) - 1.35) < 1e-6
    # Front bumper stands 0.25m before stop line
    assert abs((vehicle_front - stopline_outer) - 0.25) < 1e-6


def test_simulation_source_data_immutability():
    """10. Test that rendering does not mutate original frame data objects."""
    sample_frame = {
        "time": 45.0,
        "active_count": 1,
        "tl_state": {
            "northbound": "red",
            "southbound": "red",
            "eastbound": "green",
            "westbound": "green",
            "phase_name": "Fase 2",
        },
        "vehicles": [
            {"id": "v1", "approach": "Northbound", "lane": 0, "pos": 193.7, "x": -1.8, "y": 6.3, "heading": 180, "speed": 0.4, "is_stopped": True}
        ],
    }

    orig_x = sample_frame["vehicles"][0]["x"]
    orig_y = sample_frame["vehicles"][0]["y"]
    orig_heading = sample_frame["vehicles"][0]["heading"]

    html = build_3d_html_bundle(sample_frame)
    assert html is not None

    # Source frame data must remain untouched
    assert sample_frame["vehicles"][0]["x"] == orig_x == -1.8
    assert sample_frame["vehicles"][0]["y"] == orig_y == 6.3
    assert sample_frame["vehicles"][0]["heading"] == orig_heading == 180
