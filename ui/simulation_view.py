"""Traffic Simulation View for Traffic ML Studio (Menu 11).

Integrates SUMO microscopic traffic simulation and interactive intersection visualizer.
"""

from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulation.simulation_config import create_simulation_config
from simulation.simulation_runner import SimulationRunner
from simulation.sumo_manager import SumoManager
from ui.traffic_3d_view import render_traffic_3d_view
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    BADGE_WARNING,
    CHART_COLORS,
    COLOR_BORDER,
    COLOR_NAVY,
    COLOR_SUCCESS,
    apply_plotly_theme,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def get_sumo_status() -> Dict[str, Any]:
    """Check and cache local SUMO binary availability without shared mutable state."""
    return SumoManager().get_status()


def _create_isolated_runner(temp_root: Path) -> SimulationRunner:
    """Create a per-run SimulationRunner writing transient artifacts only to an isolated temp dir."""
    from simulation.demand_generator import DemandGenerator
    from simulation.network_builder import NetworkBuilder

    runner = SimulationRunner(results_dir=temp_root / "results")
    runner.network_builder = NetworkBuilder(output_dir=temp_root / "network")
    runner.demand_generator = DemandGenerator(output_dir=temp_root / "demand")
    return runner


def get_simulation_runner() -> SimulationRunner:
    """Backward-compatible helper returning a fresh SimulationRunner instance."""
    return SimulationRunner()


def render_simulation_page():
    """Render the full interactive Traffic Simulation and SUMO visualizer page."""
    render_page_header(
        category="SIMULASI",
        menu_number=11,
        title="Simulasi Lalu Lintas SUMO (Traffic Simulation)",
        description="Mesin mikrosimulasi lalu lintas terintegrasi untuk visualisasi pergerakan kendaraan, evaluasi antrean fisik, dan validasi perbandingan sinyal.",
        badges=[
            ("Mikrosimulasi", BADGE_PRIMARY),
            ("Mesin SUMO", BADGE_INFO),
            ("Simpang 4-Pendekat", BADGE_NAVY),
        ],
    )

    render_disclaimer_banner()

    sumo_status = get_sumo_status()

    # 1. Environment Diagnostic Banner
    if sumo_status["is_available"]:
        st.success(
            f"✅ **Mesin SUMO Terdeteksi**: `{sumo_status['sumo_version'] or 'Eclipse SUMO'}` "
            f"berjalan melalui `{sumo_status['sumo_binary']}`.",
            icon="🚦",
        )
    else:
        st.markdown(
            f"""
            <div style="background:#F0F9FF; border:1px solid #BAE6FD; border-left:4px solid #0284C7; border-radius:8px; padding:12px 16px; margin-bottom:14px; font-size:0.85rem;">
                <b style="color:#0369A1;">ℹ️ Status Mesin Simulasi:</b> Sistem saat ini menjalankan <b>Microscopic Kinematic Car-Following Engine</b> bawaan internal (Fisika Car-Following Kinematik & Pembentukan Antrean terverifikasi).
                Binary native Eclipse SUMO tidak terdeteksi di lingkungan server ini; seluruh simulasi dan visualisasi 3D tetap berjalan penuh melalui mesin internal.
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("🛠️ Panduan Pasang Eclipse SUMO (Opsional untuk Eksekusi Lokal)", expanded=False):
            st.markdown(SumoManager().get_installation_guide())

    # 2. Simulation Configuration Form
    st.markdown('<div class="traffic-section-header">1. Parameter Skenario & Kendaraan</div>', unsafe_allow_html=True)
    col_c1, col_c2, col_c3 = st.columns(3)

    with col_c1:
        scenario_mode = st.selectbox(
            "Pilih Skenario Waktu Sinyal:",
            ["baseline", "optimized", "compare_both"],
            format_func=lambda x: "Skenario Baseline (42.0s / 42.0s)" if x == "baseline" else (
                "Skenario Optimized (44.0s / 40.0s)" if x == "optimized" else "Komparasi Keduanya (Bandingkan Langsung)"
            ),
        )
    with col_c2:
        sim_duration = st.slider("Durasi Simulasi (detik):", min_value=90.0, max_value=270.0, value=180.0, step=30.0, help="180 detik setara dengan 2 siklus sinyal penuh.")
    with col_c3:
        random_seed = st.number_input("Random Seed (Reproduksibilitas):", min_value=1, max_value=9999, value=42, step=1)

    # 3. Action Buttons
    col_btn1, col_btn2 = st.columns([2, 2])
    with col_btn1:
        start_btn = st.button("🚀 Mulai Simulasi Lalu Lintas", type="primary", use_container_width=True)
    with col_btn2:
        reset_btn = st.button("🔄 Reset / Bersihkan Sesi", use_container_width=True)

    if reset_btn:
        if "last_simulation_result" in st.session_state:
            del st.session_state["last_simulation_result"]
        if "last_comparison_result" in st.session_state:
            del st.session_state["last_comparison_result"]
        st.rerun()

    # Execution handling
    if start_btn:
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(val: float, msg: str):
            progress_bar.progress(val)
            status_text.text(msg)

        try:
            with tempfile.TemporaryDirectory(prefix="tms_sim_") as tmp_dir:
                runner = _create_isolated_runner(Path(tmp_dir))
                if scenario_mode in ["baseline", "optimized"]:
                    cfg = create_simulation_config(
                        scenario=scenario_mode,
                        duration_s=float(sim_duration),
                        random_seed=int(random_seed),
                    )
                    res = runner.run_simulation(cfg, progress_callback=update_progress)
                    st.session_state["last_simulation_result"] = res
                    st.session_state["last_comparison_result"] = None
                    st.success(f"Simulasi skenario {scenario_mode.upper()} berhasil diselesaikan!")
                else:
                    # Compare both
                    cfg_b = create_simulation_config(scenario="baseline", duration_s=float(sim_duration), random_seed=int(random_seed))
                    res_b = runner.run_simulation(cfg_b, progress_callback=update_progress)

                    cfg_o = create_simulation_config(scenario="optimized", duration_s=float(sim_duration), random_seed=int(random_seed))
                    res_o = runner.run_simulation(cfg_o, progress_callback=update_progress)

                    comp_summary = runner.metrics_calculator.compare_scenarios(res_b["summary"], res_o["summary"])
                    st.session_state["last_simulation_result"] = res_o
                    st.session_state["last_comparison_result"] = {
                        "baseline": res_b,
                        "optimized": res_o,
                        "comparison": comp_summary,
                    }
                    st.success("Komparasi simulasi Baseline vs Optimized selesai dievaluasi!")

            progress_bar.empty()
            status_text.empty()

        except Exception as e:
            st.error(f"Gagal menjalankan simulasi: {e}")

    # =========================================================================
    # 4. Display Simulation Visualizer and Results
    # =========================================================================
    sim_result = st.session_state.get("last_simulation_result")
    comp_result = st.session_state.get("last_comparison_result")

    if sim_result is not None:
        frames = sim_result["frames"]
        summary = sim_result["summary"]
        metadata = sim_result["metadata"]

        st.markdown('<div class="traffic-section-header">2. Visualisasi Interaktif Simpang & Kendaraan Bergerak</div>', unsafe_allow_html=True)

        # Timeline Slider to scrub through frames
        max_frame = len(frames) - 1
        col_t1, col_t2 = st.columns([3, 1])
        with col_t1:
            frame_idx = st.slider(
                "Garis Waktu Simulasi (Detik):",
                min_value=0,
                max_value=max_frame,
                value=min(45, max_frame),
                step=1,
                key="simulation_timeline_scrubber",
                help="Geser untuk melihat posisi kendaraan dan status lampu pada detik tertentu.",
            )
        with col_t2:
            current_frame = frames[frame_idx]
            st.metric("Waktu Simulasi", f"{current_frame['time']:.0f} s", delta=f"Aktif: {current_frame['active_count']} kend")

        # View Mode Toggle (3D Three.js vs 2D Plotly)
        col_v1, col_v2 = st.columns([2, 2])
        with col_v1:
            view_mode = st.radio(
                "Mode Visualisasi Lingkungan Simpang:",
                ["3d", "2d"],
                format_func=lambda x: "🌐 Tampilan 3D Realistis (Three.js)" if x == "3d" else "🗺️ Tampilan 2D Klasik (Plotly)",
                horizontal=True,
                key="simulation_view_mode_toggle",
            )
        with col_v2:
            if view_mode == "3d":
                st.caption("ℹ️ *Fitur 3D Three.js: Orbit kamera 360°, zoom in/out, pan, mobil 3D, marka jalan, dan preset sudut pandang.*")
            else:
                st.caption("ℹ️ *Fitur 2D Plotly: Kanvas skematis 2D dengan posisi titik kendaraan dan lampu sinyal.*")

        if view_mode == "3d":
            try:
                render_traffic_3d_view(current_frame, height=580)
            except Exception as chart_err_3d:
                st.warning(f"Gagal merender kanvas 3D: {chart_err_3d}. Beralih ke tampilan 2D fallback.")
                fig_sim = build_intersection_figure(current_frame)
                st.plotly_chart(fig_sim, use_container_width=True, key="simulation_canvas_plotly_fallback")
        else:
            fig_sim = build_intersection_figure(current_frame)
            try:
                st.plotly_chart(fig_sim, use_container_width=True, key="simulation_canvas_plotly")
            except Exception as chart_err:
                st.warning(f"Gagal merender kanvas simulasi: {chart_err}")

        # Active Signal Status Box
        tl_state = current_frame["tl_state"]
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        with col_s1:
            render_signal_light_badge("Utara (Northbound)", tl_state["northbound"])
        with col_s2:
            render_signal_light_badge("Selatan (Southbound)", tl_state["southbound"])
        with col_s3:
            render_signal_light_badge("Timur (Eastbound)", tl_state["eastbound"])
        with col_s4:
            render_signal_light_badge("Barat (Westbound)", tl_state["westbound"])

        # 5. KPI Performance Cards
        st.markdown('<div class="traffic-section-header">3. Metrik Kinerja Hasil Simulasi</div>', unsafe_allow_html=True)
        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        with col_k1:
            render_kpi_card(
                label="Rata-rata Tundaan",
                value=f"{summary['mean_delay_s']:.2f}",
                unit="detik/kend",
                caption="Tundaan rata-rata kendaraan",
                border_accent=CHART_COLORS["rf"],
            )
        with col_k2:
            render_kpi_card(
                label="Antrean Total Simpang",
                value=f"{summary['mean_queue_m']:.1f}",
                unit="meter",
                caption="Akumulasi rata-rata 4 pendekat",
                border_accent=CHART_COLORS["xgb"],
            )
        with col_k3:
            render_kpi_card(
                label="Throughput Simpang",
                value=f"{summary['throughput_vph']:.1f}",
                unit="kend/jam",
                caption="Kapasitas keluar aktual",
                border_accent=COLOR_SUCCESS,
            )
        with col_k4:
            render_kpi_card(
                label="Kendaraan Dilayani",
                value=f"{summary['total_outflow']} / {summary['total_inflow']}",
                unit="kend",
                caption=f"Tingkat penyelesaian: {summary['completion_rate_pct']}%",
                border_accent=COLOR_NAVY,
            )

        # Approach Breakdown Table
        st.markdown('<div class="traffic-section-header">4. Rincian Kinerja per Pendekat Simpang</div>', unsafe_allow_html=True)
        st.dataframe(summary["approach_summary_df"], use_container_width=True, hide_index=True)

        # 6. Comparison Section (if run in comparison mode)
        if comp_result is not None:
            st.markdown('<div class="traffic-section-header">5. Evaluasi Komparasi: Baseline vs Optimized (Permintaan Identik)</div>', unsafe_allow_html=True)
            comp_data = comp_result["comparison"]
            st.dataframe(comp_data["comparison_df"], use_container_width=True, hide_index=True)

            col_c_met1, col_c_met2 = st.columns(2)
            with col_c_met1:
                render_kpi_card(
                    label="Reduksi Tundaan Simulasi",
                    value=f"{comp_data['delay_reduction_s']:+.2f}",
                    unit="detik",
                    delta=f"{comp_data['delay_reduction_pct']:+.1f}%",
                    delta_type="success" if comp_data["delay_reduction_s"] > 0 else "danger",
                    caption="Skenario Optimized vs Baseline",
                    border_accent=CHART_COLORS["rf"],
                )
            with col_c_met2:
                render_kpi_card(
                    label="Reduksi Antrean Agregat",
                    value=f"{comp_data['queue_reduction_m']:+.1f}",
                    unit="meter",
                    delta=f"{comp_data['queue_reduction_pct']:+.1f}%",
                    delta_type="success" if comp_data["queue_reduction_m"] > 0 else "danger",
                    caption="Total 4 pendekat Optimized vs Baseline",
                    border_accent=CHART_COLORS["xgb"],
                )

        # 7. Export Simulation Data
        st.markdown('<div class="traffic-section-header">6. Ekspor Data Simulasi</div>', unsafe_allow_html=True)
        csv_buffer = io.StringIO()
        summary["approach_summary_df"].to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Unduh Rincian Kinerja Simulasi (.CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"sim_metrics_{metadata['run_id']}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    else:
        st.info("Tekan tombol **'🚀 Mulai Simulasi Lalu Lintas'** untuk menjalankan mikrosimulasi pergerakan kendaraan dan antrean simpang.")


def render_signal_light_badge(name: str, state: str):
    """Render a compact traffic light state pill badge."""
    color_map = {
        "green": ("#16A34A", "HIJAU (JALAN)"),
        "yellow": ("#D97706", "KUNING (TRANSISI)"),
        "red": ("#DC2626", "MERAH (BERHENTI)"),
    }
    bg, label = color_map.get(state, ("#64748B", "OFF"))
    st.markdown(
        f'<div style="background:{bg}; color:white; font-size:0.75rem; font-weight:700; padding:6px 12px; border-radius:6px; text-align:center;">'
        f'{name}: {label}</div>',
        unsafe_allow_html=True,
    )


def build_intersection_figure(frame: Dict) -> go.Figure:
    """Build high-fidelity 2D Plotly canvas for 4-way intersection simulation."""
    fig = go.Figure()

    # 1. Road Geometry (Asphalt surfaces)
    road_half_w = 14.0  # 4 lanes total (2 in, 2 out)
    arm_len = 200.0

    # North-South road corridor
    fig.add_shape(type="rect", x0=-road_half_w, x1=road_half_w, y0=-arm_len, y1=arm_len, fillcolor="#334155", line=dict(width=0), layer="below")
    # East-West road corridor
    fig.add_shape(type="rect", x0=-arm_len, x1=arm_len, y0=-road_half_w, y1=road_half_w, fillcolor="#334155", line=dict(width=0), layer="below")

    # Center intersection junction area
    fig.add_shape(type="rect", x0=-road_half_w, x1=road_half_w, y0=-road_half_w, y1=road_half_w, fillcolor="#1E293B", line=dict(color="#475569", width=1), layer="below")

    # Yellow median lines
    fig.add_shape(type="line", x0=0, x1=0, y0=-arm_len, y1=-road_half_w, line=dict(color="#F59E0B", width=2), layer="below")
    fig.add_shape(type="line", x0=0, x1=0, y0=road_half_w, y1=arm_len, line=dict(color="#F59E0B", width=2), layer="below")
    fig.add_shape(type="line", x0=-arm_len, x1=-road_half_w, y0=0, y1=0, line=dict(color="#F59E0B", width=2), layer="below")
    fig.add_shape(type="line", x0=road_half_w, x1=arm_len, y0=0, y1=0, line=dict(color="#F59E0B", width=2), layer="below")

    # White Stop lines
    fig.add_shape(type="line", x0=-road_half_w, x1=0, y0=road_half_w, y1=road_half_w, line=dict(color="#FFFFFF", width=3), layer="below")  # North stop
    fig.add_shape(type="line", x0=0, x1=road_half_w, y0=-road_half_w, y1=-road_half_w, line=dict(color="#FFFFFF", width=3), layer="below")  # South stop
    fig.add_shape(type="line", x0=road_half_w, x1=road_half_w, y0=0, y1=road_half_w, line=dict(color="#FFFFFF", width=3), layer="below")   # East stop
    fig.add_shape(type="line", x0=-road_half_w, x1=-road_half_w, y0=-road_half_w, y1=0, line=dict(color="#FFFFFF", width=3), layer="below") # West stop

    # 2. Traffic Light Glow Heads
    tl_state = frame["tl_state"]
    light_colors = {"green": "#22C55E", "yellow": "#EAB308", "red": "#EF4444"}

    # Signal lights positioned near stop lines
    fig.add_trace(go.Scatter(x=[-7.0], y=[road_half_w + 3], mode="markers+text", marker=dict(size=14, color=light_colors[tl_state["northbound"]]), text=["N"], textposition="top center", name="Lampu Utara", hoverinfo="none"))
    fig.add_trace(go.Scatter(x=[7.0], y=[-road_half_w - 3], mode="markers+text", marker=dict(size=14, color=light_colors[tl_state["southbound"]]), text=["S"], textposition="bottom center", name="Lampu Selatan", hoverinfo="none"))
    fig.add_trace(go.Scatter(x=[road_half_w + 3], y=[7.0], mode="markers+text", marker=dict(size=14, color=light_colors[tl_state["eastbound"]]), text=["E"], textposition="middle right", name="Lampu Timur", hoverinfo="none"))
    fig.add_trace(go.Scatter(x=[-road_half_w - 3], y=[-7.0], mode="markers+text", marker=dict(size=14, color=light_colors[tl_state["westbound"]]), text=["W"], textposition="middle left", name="Lampu Barat", hoverinfo="none"))

    # 3. Vehicles
    vehicles = frame.get("vehicles", [])
    if vehicles:
        x_mov = [v["x"] for v in vehicles if not v["is_stopped"]]
        y_mov = [v["y"] for v in vehicles if not v["is_stopped"]]
        text_mov = [f"{v['id']}<br>{v['approach']}<br>Speed: {v['speed']} m/s" for v in vehicles if not v["is_stopped"]]

        x_stp = [v["x"] for v in vehicles if v["is_stopped"]]
        y_stp = [v["y"] for v in vehicles if v["is_stopped"]]
        text_stp = [f"{v['id']}<br>{v['approach']}<br>ANTREAN (0 m/s)" for v in vehicles if v["is_stopped"]]

        # Moving vehicles (Blue)
        if x_mov:
            fig.add_trace(go.Scatter(
                x=x_mov,
                y=y_mov,
                mode="markers",
                name="Kendaraan Berjalan",
                marker=dict(size=9, color="#2563EB", symbol="square"),
                text=text_mov,
                hovertemplate="<b>%{text}</b><extra></extra>",
            ))

        # Stopped queue vehicles (Red/Amber)
        if x_stp:
            fig.add_trace(go.Scatter(
                x=x_stp,
                y=y_stp,
                mode="markers",
                name="Kendaraan Mengantre (Stop)",
                marker=dict(size=10, color="#DC2626", symbol="square", line=dict(width=1, color="#FFFFFF")),
                text=text_stp,
                hovertemplate="<b>%{text}</b><extra></extra>",
            ))

    apply_plotly_theme(
        fig,
        title=f"Kanvas Mikrosimulasi Simpang — Detik ke-{frame['time']:.0f} (Fase: {tl_state['phase_name']})",
        xaxis_title="Jarak Barat - Timur (meter)",
        yaxis_title="Jarak Selatan - Utara (meter)",
        height=540,
    )
    fig.update_xaxes(range=[-150, 150], showgrid=True, zeroline=False)
    fig.update_yaxes(range=[-150, 150], showgrid=True, zeroline=False)
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(size=10),
        ),
        margin=dict(t=50, b=80, l=30, r=30),
    )

    return fig
