"""Traffic Signal Timing Optimization View for Traffic ML Studio (Menu 7)."""

import json
from pathlib import Path
import tempfile
import textwrap
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optimization.signal_optimizer import TrafficSignalOptimizer
from ui.components import (
    BADGE_INFO,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    CHART_COLORS,
    apply_plotly_theme,
    get_shared_prediction_engine,
    load_artifact_df,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def get_signal_optimizer() -> TrafficSignalOptimizer:
    """Initialize and cache TrafficSignalOptimizer reusing the shared prediction engine."""
    return TrafficSignalOptimizer(
        prediction_engine=get_shared_prediction_engine(),
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "optimization" / "traffic_signal",
    )


def render_signal_optimization_page():
    """Render the full interactive Traffic Signal Timing Optimization page."""
    render_page_header(
        category="OPTIMASI",
        menu_number=7,
        title="Optimasi Waktu Sinyal",
        description="Pencarian alokasi waktu hijau (g_i) optimal multi-pendekat berbasis Machine Learning yang mematuhi hukum konservasi siklus: Σ g_i + L_tot = C.",
        badges=[
            ("Konservasi Siklus", BADGE_SUCCESS),
            ("Multi-Fase", BADGE_INFO),
            ("Pencarian Kisi Terbatas", BADGE_PRIMARY),
        ],
    )

    render_disclaimer_banner()

    optimizer = get_signal_optimizer()

    # 1. Pilihan Mode Sumber Konfigurasi
    st.markdown('<div class="traffic-section-header">1. Sumber Konfigurasi Simpang</div>', unsafe_allow_html=True)
    preset_choice = st.radio(
        "Pilih Sumber Konfigurasi Simpang:",
        [
            "Gunakan Hasil Optimasi Tersimpan di Disk (Arsip Resmi)",
            "Simulasi Interaktif (dataset/sample_intersection.csv • 4 Pendekat 2 Fase)",
        ],
        index=0,
        horizontal=True,
    )

    # =========================================================================
    # CASE A: Gunakan Hasil Optimasi Tersimpan di Disk (Pure Read-Only Mode)
    # =========================================================================
    if "Tersimpan" in preset_choice:
        st.markdown(
            '<div style="color: #64748B; font-size: 0.82rem; margin-bottom: 12px;">'
            'Mode inspeksi arsip: Membaca artefak historis tersimpan tanpa menjalankan optimasi ulang atau menimpa berkas.'
            '</div>',
            unsafe_allow_html=True,
        )

        summary_path = "results/optimization/traffic_signal/optimization_summary.csv"
        df_saved_sum = load_artifact_df(summary_path)

        if df_saved_sum is not None and not df_saved_sum.empty:
            # Metadata inspection
            meta_path = PROJECT_ROOT / "results" / "optimization" / "traffic_signal" / "experiment_metadata.json"
            if meta_path.exists():
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)

                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    with col_m1:
                        render_kpi_card("Model Evaluator", str(meta.get("model_used", "-")).upper(), unit="", subtitle=f"Objektif: {meta.get('objective_selected', '-')}", accent_color="#2563EB")
                    with col_m2:
                        render_kpi_card("Waktu Siklus (C)", f"{meta.get('cycle_time', '-')}", unit="s", subtitle=f"Total Lost Time: {meta.get('lost_time_total', '-')} s", accent_color="#0F9D91")
                    with col_m3:
                        render_kpi_card("Kandidat Evaluasi", str(meta.get("candidates_evaluated", "-")), unit="rencana", subtitle=f"Metode: {meta.get('search_method', 'grid').upper()}", accent_color="#142D4E")
                    with col_m4:
                        render_kpi_card("Solusi Pareto", str(meta.get("pareto_front_count", "-")), unit="solusi", subtitle=f"Waktu Komputasi: {meta.get('total_elapsed_s', '-')} s", accent_color="#16A34A")
                except Exception:
                    pass

            st.markdown('<div class="traffic-section-header">Hasil Perbandingan Sebelum vs Sesudah Optimasi</div>', unsafe_allow_html=True)
            st.caption(f"Sumber artefak: `{summary_path}`")
            st.dataframe(df_saved_sum, use_container_width=True, hide_index=True)

            # Metric cards from saved artifact rows
            if len(df_saved_sum) >= 2:
                row_base = df_saved_sum.iloc[0]
                row_opt = df_saved_sum.iloc[1]

                delay_base = float(row_base.get("Intersection_Delay_s", 0.0))
                delay_opt = float(row_opt.get("Intersection_Delay_s", 0.0))
                d_delta = round(delay_base - delay_opt, 2)
                d_pct = round((d_delta / delay_base) * 100, 2) if delay_base > 0 else 0.0

                queue_base = float(row_base.get("Intersection_Queue_m", 0.0))
                queue_opt = float(row_opt.get("Intersection_Queue_m", 0.0))
                q_delta = round(queue_base - queue_opt, 2)
                q_pct = round((q_delta / queue_base) * 100, 2) if queue_base > 0 else 0.0

                col_met1, col_met2 = st.columns(2)
                with col_met1:
                    render_kpi_card(
                        title="Tundaan Simpang (Delay)",
                        value=f"{delay_opt:.2f}",
                        unit="s/smp",
                        delta_text=f"Delay Reduction: {d_delta:.2f} s ({d_pct:.1f}%)",
                        delta_positive=True,
                        subtitle=f"Baseline: {delay_base:.2f} s | Optimal: {delay_opt:.2f} s",
                        accent_color="#2563EB",
                    )
                with col_met2:
                    render_kpi_card(
                        title="Panjang Antrean (Queue Length)",
                        value=f"{queue_opt:.2f}",
                        unit="m",
                        delta_text=f"Queue Reduction: {q_delta:.2f} m ({q_pct:.1f}%)",
                        delta_positive=True,
                        subtitle=f"Baseline: {queue_base:.2f} m | Optimal: {queue_opt:.2f} m",
                        accent_color="#0F9D91",
                    )

                # Visual comparison chart
                fig_comp = go.Figure()
                fig_comp.add_trace(go.Bar(
                    name="Sebelum Optimasi (Baseline)",
                    x=["Tundaan Simpang (s)", "Panjang Antrean (m)"],
                    y=[delay_base, queue_base],
                    marker_color=CHART_COLORS["baseline"],
                    text=[f"{delay_base:.2f} s", f"{queue_base:.2f} m"],
                    textposition="auto",
                ))
                fig_comp.add_trace(go.Bar(
                    name="Sesudah Optimasi (Optimal)",
                    x=["Tundaan Simpang (s)", "Panjang Antrean (m)"],
                    y=[delay_opt, queue_opt],
                    marker_color=CHART_COLORS["optimized"],
                    text=[f"{delay_opt:.2f} s", f"{queue_opt:.2f} m"],
                    textposition="auto",
                ))
                apply_plotly_theme(fig_comp, title="Perbandingan Kinerja Simpang: Sebelum vs Sesudah Optimasi", height=320)
                fig_comp.update_layout(barmode="group")
                try:
                    st.plotly_chart(fig_comp, use_container_width=True, key="signal_opt_saved_comparison_chart")
                except Exception as chart_err:
                    st.warning(f"Gagal merender grafik perbandingan sinyal: {chart_err}")

            # Candidate results preview
            df_cand_saved = load_artifact_df("results/optimization/traffic_signal/candidate_results.csv")
            if df_cand_saved is not None and not df_cand_saved.empty:
                st.markdown('<div class="traffic-section-header">Sampel Kandidat Waktu Hijau Teruji</div>', unsafe_allow_html=True)
                st.caption(f"Total kandidat teruji: **{len(df_cand_saved)} rencana sinyal**. Menampilkan 10 kandidat teratas:")
                st.dataframe(df_cand_saved.head(10), use_container_width=True, hide_index=True)

        else:
            st.warning("Artefak hasil optimasi tersimpan belum ditemukan di `results/optimization/traffic_signal/`.")

    # =========================================================================
    # CASE B: Simulasi Interaktif Menggunakan Konfigurasi Simpang Bawaan
    # =========================================================================
    else:
        sample_csv_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"

        if sample_csv_path.exists():
            df_intersection = pd.read_csv(sample_csv_path)
            st.markdown('<div class="traffic-section-header">Data Geometri & Arus Pendekat Simpang (4 Pendekat, 2 Fase)</div>', unsafe_allow_html=True)
            st.dataframe(df_intersection, use_container_width=True, hide_index=True)
        else:
            st.error("Berkas `dataset/sample_intersection.csv` tidak ditemukan.")
            return

        # 2. Pengaturan Parameter Siklus & Batasan Operasional
        st.markdown('<div class="traffic-section-header">2. Parameter Siklus & Batasan Operasional Hijau</div>', unsafe_allow_html=True)

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            cycle_time = st.number_input("Waktu Siklus (C) [detik]:", min_value=50.0, max_value=180.0, value=90.0, step=5.0)
            lost_time = st.number_input("Total Lost Time (L_tot) [detik]:", min_value=2.0, max_value=16.0, value=6.0, step=1.0)
        with col_c2:
            min_green = st.number_input("Waktu Hijau Minimum (g_min) [detik]:", min_value=8.0, max_value=30.0, value=12.0, step=1.0)
            max_green = st.number_input("Waktu Hijau Maksimum (g_max) [detik]:", min_value=40.0, max_value=100.0, value=70.0, step=5.0)
        with col_c3:
            step_green = st.slider("Resolusi Pencarian (Step) [detik]:", min_value=1.0, max_value=5.0, value=2.0, step=1.0)
            model_algo = st.selectbox("Algoritma Evaluator:", ["xgboost", "random_forest"])

        col_obj1, col_obj2 = st.columns([2, 2])
        with col_obj1:
            objective = st.selectbox(
                "Fungsi Objektif Optimasi:",
                ["multi_objective", "delay", "queue_length"],
                format_func=lambda x: "Multi-Objective (Tundaan & Antrean Terbobot)" if x == "multi_objective" else ("Minimasi Tundaan Saja (Delay)" if x == "delay" else "Minimasi Panjang Antrean Saja (Queue)"),
            )
        with col_obj2:
            if objective == "multi_objective":
                w_delay = st.slider("Bobot Tundaan (w_delay):", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
                w_queue = round(1.0 - w_delay, 2)
                st.caption(f"Bobot Antrean otomatis: **{w_queue}** (total bobot = 1.0)")
            else:
                w_delay = 1.0 if objective == "delay" else 0.0
                w_queue = 0.0 if objective == "delay" else 1.0

        # Physical constraint pre-check
        available_green = float(cycle_time) - float(lost_time)
        total_min_green = 2 * float(min_green)
        is_constraints_feasible = total_min_green <= available_green and float(max_green) >= float(min_green)

        if not is_constraints_feasible:
            st.error(
                f"⚠️ Batasan waktu sinyal tidak layak: Total hijau minimum 2 fase ({total_min_green:.1f}s) "
                f"melebihi waktu hijau tersedia ({available_green:.1f}s) untuk siklus {cycle_time:.1f}s dan lost time {lost_time:.1f}s."
            )

        # Execution Button
        st.markdown('<div class="traffic-section-header">3. Eksekusi Optimasi Sinyal</div>', unsafe_allow_html=True)

        if st.button("Jalankan Simulasi Optimasi Waktu Sinyal", type="primary", use_container_width=True, disabled=not is_constraints_feasible):
            try:
                with st.spinner("Mengevaluasi seluruh kandidat alokasi waktu hijau yang layak secara fisik..."):
                    # Jalankan optimasi interaktif pada direktori sementara terisolasi agar
                    # tidak menimpa artefak arsip bersama di results/optimization/traffic_signal/
                    with tempfile.TemporaryDirectory(prefix="traffic_opt_") as tmp_opt_dir:
                        isolated_optimizer = TrafficSignalOptimizer(
                            prediction_engine=get_shared_prediction_engine(),
                            models_dir=PROJECT_ROOT / "saved_models",
                            output_dir=Path(tmp_opt_dir),
                        )
                        approaches, constraints = isolated_optimizer.load_intersection_from_dataframe(
                            df=df_intersection,
                            lost_time_total=float(lost_time),
                            min_green_per_phase=float(min_green),
                            max_green_per_phase=float(max_green),
                        )
                        constraints.cycle_time = float(cycle_time)

                        opt_result = isolated_optimizer.optimize_signal(
                            approaches=approaches,
                            constraints=constraints,
                            model_name=model_algo,
                            objective=objective,
                            delay_weight=float(w_delay),
                            queue_weight=float(w_queue),
                            step=float(step_green),
                        )

                st.session_state["last_signal_opt_result"] = opt_result
                st.success("Simulasi optimasi sinyal berhasil diselesaikan!")

            except Exception as e:
                st.error(f"Gagal menjalankan optimasi sinyal: {e}")

        # Display simulation results
        result_to_show = st.session_state.get("last_signal_opt_result")

        if result_to_show is not None:
            st.markdown('<div class="traffic-section-header">4. Hasil Komparasi: Sebelum vs Sesudah Optimasi</div>', unsafe_allow_html=True)
            summary_df = result_to_show["summary_df"]
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            base_eval = result_to_show["baseline_eval"]
            opt_cand = result_to_show["optimal_candidate"]

            delay_before = base_eval["Intersection_Delay"]
            delay_after = opt_cand["Intersection_Delay"]
            d_delta = delay_before - delay_after
            d_pct = (d_delta / delay_before) * 100 if delay_before > 0 else 0.0

            queue_before = base_eval["Intersection_Queue"]
            queue_after = opt_cand["Intersection_Queue"]
            q_delta = queue_before - queue_after
            q_pct = (q_delta / queue_before) * 100 if queue_before > 0 else 0.0

            col_met1, col_met2 = st.columns(2)
            with col_met1:
                render_kpi_card(
                    title="Tundaan Simpang (Delay)",
                    value=f"{delay_after:.2f}",
                    unit="s/smp",
                    delta_text=f"Delay Reduction: {d_delta:.2f} s ({d_pct:.1f}%)",
                    delta_positive=True,
                    subtitle=f"Baseline: {delay_before:.2f} s | Optimal: {delay_after:.2f} s",
                    accent_color="#2563EB",
                )
            with col_met2:
                render_kpi_card(
                    title="Panjang Antrean (Queue Length)",
                    value=f"{queue_after:.2f}",
                    unit="m",
                    delta_text=f"Queue Reduction: {q_delta:.2f} m ({q_pct:.1f}%)",
                    delta_positive=True,
                    subtitle=f"Baseline: {queue_before:.2f} m | Optimal: {queue_after:.2f} m",
                    accent_color="#0F9D91",
                )

            # Interactive Plotly comparison chart
            fig_sim = go.Figure()
            fig_sim.add_trace(go.Bar(
                name="Sebelum Optimasi (Baseline)",
                x=["Tundaan Simpang (s)", "Panjang Antrean (m)"],
                y=[delay_before, queue_before],
                marker_color=CHART_COLORS["baseline"],
                text=[f"{delay_before:.2f} s", f"{queue_before:.2f} m"],
                textposition="auto",
            ))
            fig_sim.add_trace(go.Bar(
                name="Sesudah Optimasi (Optimal)",
                x=["Tundaan Simpang (s)", "Panjang Antrean (m)"],
                y=[delay_after, queue_after],
                marker_color=CHART_COLORS["optimized"],
                text=[f"{delay_after:.2f} s", f"{queue_after:.2f} m"],
                textposition="auto",
            ))
            apply_plotly_theme(fig_sim, title="Hasil Simulasi: Baseline vs Konfigurasi Optimal", height=320)
            fig_sim.update_layout(barmode="group")
            try:
                st.plotly_chart(fig_sim, use_container_width=True, key="signal_opt_sim_comparison_chart")
            except Exception as chart_err:
                st.warning(f"Gagal merender grafik simulasi: {chart_err}")

            # Per-Approach Detail Table
            st.markdown('<div class="traffic-section-header">5. Rincian Kinerja per Pendekat pada Solusi Optimal</div>', unsafe_allow_html=True)
            breakdown = opt_cand.get("approach_breakdown") or opt_cand.get("approach_results", [])
            approach_rows = []
            for app_res in breakdown:
                approach_rows.append({
                    "Pendekat": app_res["approach_id"],
                    "Fase": f"Fase {app_res['phase_id']}",
                    "Waktu Hijau": f"{app_res['Green_Time']:.1f} s",
                    "Kapasitas Baru": f"{app_res['Capacity']:.1f} smp/jam",
                    "DS Baru": f"{app_res['Degree_of_Saturation']:.3f}",
                    "Tundaan": f"{app_res['Predicted_Delay']:.2f} s",
                    "Panjang Antrean": f"{app_res['Predicted_Queue']:.2f} m",
                    "Status Kejenuhan": "Lewat Jenuh (DS > 1.0)" if app_res["Is_Oversaturated"] else "Stabil (DS <= 1.0)",
                })
            st.dataframe(pd.DataFrame(approach_rows), use_container_width=True, hide_index=True)

        else:
            st.info("Tekan tombol **'Jalankan Simulasi Optimasi Waktu Sinyal'** untuk mengeksekusi optimasi.")

    note_html = textwrap.dedent(r"""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px 18px; margin-top: 24px; font-size: 0.82rem; color: #64748B;">
            <b style="color: #1E293B;">Catatan Rekayasa Lalu Lintas & Batasan Model:</b><br>
            • Kapasitas dan derajat kejenuhan dihitung dinamis dengan formula penyesuaian hijau: 
              \(c_{\text{new}} = c_{\text{base}} \times (g_{\text{new}} / g_{\text{base}})\).<br>
            • Hasil optimasi ini merupakan estimasi analitis berbasis model Machine Learning dan simulasi matematis konservasi siklus, 
              bukan jaminan empiris tanpa kalibrasi mikrosimulasi atau pengujian langsung di persimpangan Kota Kupang.
        </div>
    """).strip()
    st.markdown(note_html, unsafe_allow_html=True)
