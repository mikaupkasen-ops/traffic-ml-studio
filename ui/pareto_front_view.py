"""Pareto Front Visualization View for Traffic ML Studio (Menu 8)."""

from pathlib import Path
import textwrap
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    BADGE_INFO,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    CHART_COLORS,
    apply_plotly_theme,
    load_artifact_df,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render_pareto_front_page():
    """Render the interactive Pareto Front visualization and trade-off explorer."""
    render_page_header(
        category="OPTIMASI",
        menu_number=8,
        title="Garis Depan Pareto",
        description="Eksplorasi kompromi antara Tundaan (detik) dan Panjang Antrean (meter) untuk memilih rencana sinyal terbaik.",
        badges=[
            ("Multi-Objektif", BADGE_INFO),
            ("Solusi Tak Terdominasi", BADGE_SUCCESS),
            ("Analisis Trade-off", BADGE_PRIMARY),
        ],
    )

    render_disclaimer_banner()

    # Attempt to load candidates from session state first, then fallback to disk
    last_opt = st.session_state.get("last_signal_opt_result")
    if last_opt is not None:
        df_candidates = last_opt["candidates_df"]
        st.caption("Sumber kandidat: hasil simulasi interaktif terbaru dari Menu 7.")
    else:
        df_candidates = load_artifact_df("results/optimization/traffic_signal/candidate_results.csv")
        st.caption("Sumber kandidat: arsip resmi (`results/optimization/traffic_signal/candidate_results.csv`).")

    if df_candidates is None or df_candidates.empty:
        st.warning("Data kandidat optimasi belum tersedia. Silakan jalankan simulasi pada Menu 7 terlebih dahulu.")
        return

    # Check required columns
    required_cols = ["Phase_Greens", "Intersection_Delay", "Intersection_Queue"]
    if not all(col in df_candidates.columns for col in required_cols):
        st.error(f"Format data kandidat tidak lengkap. Diperlukan kolom: {required_cols}")
        return

    # Separate Pareto and Dominated points
    is_pareto = df_candidates.get("Is_Pareto_Optimal", False)
    if isinstance(is_pareto, pd.Series):
        df_pareto = df_candidates[df_candidates["Is_Pareto_Optimal"] == True].sort_values(by="Intersection_Delay")
        df_dominated = df_candidates[df_candidates["Is_Pareto_Optimal"] == False]
    else:
        df_pareto = df_candidates.head(5).sort_values(by="Intersection_Delay")
        df_dominated = df_candidates.iloc[5:]

    # Best weighted candidate
    if "Composite_Score" in df_candidates.columns:
        best_weighted = df_candidates.loc[df_candidates["Composite_Score"].idxmin()]
    else:
        best_weighted = df_candidates.iloc[0]

    # Baseline marker (assume 42.0s/42.0s or closest)
    baseline_match = df_candidates[df_candidates["Phase_Greens"].str.contains("42.0", na=False)]
    if not baseline_match.empty:
        baseline_cand = baseline_match.iloc[0]
    else:
        baseline_cand = df_candidates.iloc[len(df_candidates) // 2]

    # KPI summary bar
    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        render_kpi_card("Total Kandidat Teruji", f"{len(df_candidates)}", unit="rencana", subtitle="Grid search kombinasi", accent_color="#142D4E")
    with col_k2:
        render_kpi_card("Solusi Pareto Optimal", f"{len(df_pareto)}", unit="solusi", subtitle="Tak terdominasi", accent_color="#0F9D91")
    with col_k3:
        p_min_delay = df_pareto["Intersection_Delay"].min()
        p_max_delay = df_pareto["Intersection_Delay"].max()
        render_kpi_card("Rentang Tundaan Pareto", f"{p_min_delay:.1f} – {p_max_delay:.1f}", unit="s", subtitle="Minimasi vs Kompromi", accent_color="#2563EB")
    with col_k4:
        p_min_queue = df_pareto["Intersection_Queue"].min()
        p_max_queue = df_pareto["Intersection_Queue"].max()
        render_kpi_card("Rentang Antrean Pareto", f"{p_min_queue:.1f} – {p_max_queue:.1f}", unit="m", subtitle="Minimasi vs Kompromi", accent_color="#16A34A")

    # 1. Interactive Plotly Trade-off Chart
    st.markdown('<div class="traffic-section-header">1. Kurva Trade-off Pareto Frontier Interaktif</div>', unsafe_allow_html=True)

    fig = go.Figure()

    # Dominated Candidates
    fig.add_trace(
        go.Scatter(
            x=df_dominated["Intersection_Delay"],
            y=df_dominated["Intersection_Queue"],
            mode="markers",
            name="Kandidat Terdominasi",
            marker=dict(size=8, color="#CBD5E1", opacity=0.7),
            text=df_dominated["Phase_Greens"],
            hovertemplate="<b>Konfigurasi: %{text}</b><br>Delay: %{x:.2f} s<br>Queue: %{y:.2f} m<extra></extra>",
        )
    )

    # Pareto Non-dominated Frontier Curve
    fig.add_trace(
        go.Scatter(
            x=df_pareto["Intersection_Delay"],
            y=df_pareto["Intersection_Queue"],
            mode="lines+markers",
            name="True Pareto Frontier",
            line=dict(color=CHART_COLORS["pareto"], width=3, dash="solid"),
            marker=dict(size=11, color=CHART_COLORS["pareto"], symbol="diamond"),
            text=df_pareto["Phase_Greens"],
            hovertemplate="<b>⭐ PARETO OPTIMAL: %{text}</b><br>Delay: %{x:.2f} s<br>Queue: %{y:.2f} m<extra></extra>",
        )
    )

    # Baseline Timing Marker
    fig.add_trace(
        go.Scatter(
            x=[baseline_cand["Intersection_Delay"]],
            y=[baseline_cand["Intersection_Queue"]],
            mode="markers+text",
            name="Baseline Timing Plan",
            marker=dict(size=14, color=CHART_COLORS["danger"], symbol="x", line=dict(width=2, color="#991B1B")),
            text=["Baseline"],
            textposition="top right",
            hovertemplate=f"<b>Baseline Timing: {baseline_cand['Phase_Greens']}</b><br>Delay: %{{x:.2f}} s<br>Queue: %{{y:.2f}} m<extra></extra>",
        )
    )

    # Best Weighted Candidate Marker
    fig.add_trace(
        go.Scatter(
            x=[best_weighted["Intersection_Delay"]],
            y=[best_weighted["Intersection_Queue"]],
            mode="markers+text",
            name="Best Weighted Candidate",
            marker=dict(size=16, color=CHART_COLORS["success"], symbol="star", line=dict(width=2, color="#047857")),
            text=["Best Weighted"],
            textposition="bottom left",
            hovertemplate=f"<b>Best Weighted: {best_weighted['Phase_Greens']}</b><br>Delay: %{{x:.2f}} s<br>Queue: %{{y:.2f}} m<extra></extra>",
        )
    )

    apply_plotly_theme(
        fig,
        title="Frontier Solusi Tak Terdominasi: Traffic Delay vs Queue Length",
        xaxis_title="Intersection Traffic Delay (detik/smp) → Minimasi",
        yaxis_title="Aggregate Queue Length (meter) → Minimasi",
        height=500,
    )

    try:
        st.plotly_chart(fig, use_container_width=True, key="pareto_front_tradeoff_chart")
    except Exception as chart_err:
        st.warning(f"Gagal merender grafik trade-off Pareto: {chart_err}")

    # 2. Tabel Himpunan Solusi Pareto Optimal
    with st.expander(f"📋 Tabel Himpunan Solusi Pareto Optimal ({len(df_pareto)} solusi)", expanded=True):
        st.caption("Konfigurasi waktu hijau berikut tidak saling mendominasi pada kriteria Delay dan Queue Length.")
        cols_to_show = [c for c in ["Phase_Greens", "Intersection_Delay", "Intersection_Queue", "Composite_Score", "Any_Oversaturated", "Any_Extrapolated"] if c in df_pareto.columns]
        st.dataframe(df_pareto[cols_to_show], use_container_width=True, hide_index=True)

    # 3. Penjelasan Konsep Multi-Objektif (collapsed agar halaman bersih)
    with st.expander("📖 Penjelasan Konsep Pareto Front & Bobot Kompromi", expanded=False):
        st.markdown(
            "- **Pareto Front (Solusi Tak Terdominasi):** Himpunan rencana sinyal di mana Tundaan tidak dapat dikurangi lagi tanpa menambah Panjang Antrean. "
            "Memberikan spektrum opsi lengkap tanpa harus menentukan bobot di awal.\n"
            "- **Best Weighted Candidate:** Titik kompromi tunggal berdasarkan bobot pilihan pengguna dengan skor gabungan: "
            "`Score = w_delay · Delay_norm + w_queue · Queue_norm`."
        )
