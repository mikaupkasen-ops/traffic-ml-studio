"""Traffic 3D Visualizer Component for Traffic ML Studio (Menu 11).

Embeds an interactive Three.js 3D WebGL scene inside Streamlit:
- 4-way intersection road network with asphalt, lane markings, stop lines, sidewalks.
- Detailed 3D vehicles (body, cabin, tinted windows, wheels with rims, headlights, taillights).
- 3D traffic light gantries with emissive lenses.
- 360-degree orbit camera with zoom, pan, isometric and viewpoint presets.
- 100% self-contained offline architecture (vendored Three.js r128 & OrbitControls).
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, Optional
import streamlit as st
import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMPONENT_DIR = PROJECT_ROOT / "ui" / "components" / "traffic_3d"


def load_bundle_assets() -> Dict[str, str]:
    """Load local Three.js and custom JS modules."""
    files = {
        "three": COMPONENT_DIR / "three.min.js",
        "orbit": COMPONENT_DIR / "OrbitControls.js",
        "road": COMPONENT_DIR / "road_builder.js",
        "vehicle": COMPONENT_DIR / "vehicle_builder.js",
        "traffic_light": COMPONENT_DIR / "traffic_light_builder.js",
        "camera": COMPONENT_DIR / "camera_controller.js",
        "scene": COMPONENT_DIR / "scene.js",
        "template": COMPONENT_DIR / "index.html",
    }

    loaded = {}
    for key, path in files.items():
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                loaded[key] = f.read()
        else:
            loaded[key] = ""

    return loaded


def build_3d_html_bundle(frame_data: Dict[str, Any]) -> str:
    """Build a fully self-contained HTML/JS bundle with injected simulation frame data."""
    assets = load_bundle_assets()
    template = assets.get("template", "")

    # Sanitize and serialize frame data for injection
    json_data = json.dumps(frame_data, ensure_ascii=False)
    injected_data_script = f"window.FRAME_DATA = {json_data};"

    # Replace script references with inline scripts for guaranteed sandbox iframe execution
    scripts_bundle = f"""
    <script>
    // --- THREE.JS CORE ---
    {assets.get('three', '')}
    </script>
    <script>
    // --- ORBIT CONTROLS ---
    {assets.get('orbit', '')}
    </script>
    <script>
    // --- ROAD BUILDER ---
    {assets.get('road', '')}
    </script>
    <script>
    // --- VEHICLE BUILDER ---
    {assets.get('vehicle', '')}
    </script>
    <script>
    // --- TRAFFIC LIGHT BUILDER ---
    {assets.get('traffic_light', '')}
    </script>
    <script>
    // --- CAMERA CONTROLLER ---
    {assets.get('camera', '')}
    </script>
    <script>
    // --- 3D SCENE ---
    {assets.get('scene', '')}
    </script>
    """

    # Remove the external script tags from the template
    clean_template = template
    for script_tag in [
        '<script src="three.min.js"></script>',
        '<script src="OrbitControls.js"></script>',
        '<script src="road_builder.js"></script>',
        '<script src="vehicle_builder.js"></script>',
        '<script src="traffic_light_builder.js"></script>',
        '<script src="camera_controller.js"></script>',
        '<script src="scene.js"></script>',
    ]:
        clean_template = clean_template.replace(script_tag, "")

    # Inject scripts bundle and data into template
    html_content = clean_template.replace("<!-- Core Three.js and OrbitControls Libraries -->", scripts_bundle)
    html_content = html_content.replace("/* __INJECTED_DATA__ */", injected_data_script)

    return html_content


def render_traffic_3d_view(
    current_frame: Dict[str, Any],
    height: int = 580,
    key: Optional[str] = None,
):
    """Render the 3D Three.js intersection visualizer in Streamlit.

    Parameters
    ----------
    current_frame : dict
        Current simulation frame containing 'time', 'tl_state', 'active_count', and 'vehicles'.
    height : int
        Height of the 3D WebGL canvas container in pixels (default: 580).
    key : str, optional
        Unique Streamlit component key.
    """
    html_bundle = build_3d_html_bundle(current_frame)
    components.html(html_bundle, height=height, scrolling=False)
