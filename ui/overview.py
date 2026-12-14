"""Overview / Beranda View for Traffic ML Studio (Menu 1).

Designed for clarity and approachability:
- Clean plain-language welcome & 4 guided quick-start cards with 1-click navigation.
- Compact high-level summary metrics.
- Detailed technical tables, methodology flowchart, saved model inventory, and
  official evaluation artifacts neatly organized inside collapsible expanders
  so first-time visitors are never overwhelmed.
"""

import textwrap
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    BADGE_NAVY,
    BADGE_PRIMARY,
    COLOR_BLUE_PRIMARY,
    COLOR_BORDER,
    COLOR_NAVY,
    COLOR_TEAL,
    get_available_datasets_info,
    get_saved_models_summary,
    load_artifact_df,
    navigate_to_page,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


def render_methodology_flow():
    """Render an interactive graphical methodology flowchart using Plotly."""
    fig = go.Figure()

    stages = [
        {"x": 0.1, "y": 0.5, "title": "1. Unggah Data", "desc": "CSV / Excel<br>8 Fitur Fisik"},
        {"x": 0.3, "y": 0.5, "title": "2. Pembersihan", "desc": "Validasi Fisik<br>Tanpa Leakage"},
        {"x": 0.5, "y": 0.5, "title": "3. Pelatihan ML", "desc": "Random Forest &<br>XGBoost"},
        {"x": 0.7, "y": 0.5, "title": "4. Evaluasi & Pohon", "desc": "Akurasi, Prediksi<br>& Pohon Keputusan"},
        {"x": 0.9, "y": 0.5, "title": "5. Laporan & Sinyal", "desc": "Ekspor & Optimasi<br>Lampu Hijau"},
    ]

    for i in range(len(stages) - 1):
        fig.add_annotation(
            x=stages[i + 1]["x"],
            y=0.5,
            ax=stages[i]["x"],
            ay=0.5,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.2,
            arrowwidth=2.2,
            arrowcolor=COLOR_BLUE_PRIMARY,
        )

    for stage in stages:
        fig.add_trace(
            go.Scatter(
                x=[stage["x"]],
                y=[stage["y"]],
                mode="markers+text",
                marker=dict(size=40, color=COLOR_NAVY, line=dict(color=COLOR_BLUE_PRIMARY, width=2.5)),
                text=[f"<b>{stage['title']}</b><br><span style='font-size:10px; color:#475569;'>{stage['desc']}</span>"],
                textposition="bottom center",
                hoverinfo="text",
                hovertext=f"{stage['title']}: {stage['desc'].replace('<br>', ' ')}",
            )
        )

    fig.update_layout(
        showlegend=False,
        height=180,
        margin=dict(l=20, r=20, t=10, b=60),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0.0, 1.0]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0.2, 0.7]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    try:
        st.plotly_chart(fig, use_container_width=True, key="overview_pipeline_flowchart")
    except Exception as chart_err:
        st.warning(f"Gagal merender diagram metodologi: {chart_err}")


def render_overview_page():
    """Render a clean, calm, and guided landing page for Traffic ML Studio."""
    render_page_header(
        category="BERANDA",
        menu_number=1,
        title="Gambaran Umum",
        description="Analisis tundaan (Delay) dan panjang antrean (Queue Length) simpang bersinyal perkotaan dengan Random Forest & XGBoost secara sederhana dan terstruktur.",
        badges=[
            ("Random Forest & XGBoost", BADGE_PRIMARY),
            ("Kota Kupang", BADGE_NAVY),
        ],
    )

    render_disclaimer_banner()

    # =========================================================================
    # 1. MULAI CEPAT — 4 LANGKAH SEDERHANA (1-KLIK LANGSUNG PINDAH MENU)
    # =========================================================================
    st.markdown('<div class="traffic-section-header">Mulai Cepat dalam 4 Langkah</div>', unsafe_allow_html=True)
    st.caption("Baru pertama kali membuka sistem ini? Ikuti urutan langkah berikut untuk menganalisis data simpang lalu lintas Anda.")

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)

    with col_s1:
        st.markdown(
            textwrap.dedent("""
                <div class="traffic-step-card">
                    <div class="traffic-step-num">Langkah 1</div>
                    <div class="traffic-step-title">📂 Unggah Data</div>
                    <div class="traffic-step-desc">Unggah berkas Excel (.xlsx) atau CSV Anda sekali saja, lalu periksa kualitas dan kecocokan kolom.</div>
                </div>
            """).strip(),
            unsafe_allow_html=True,
        )
        if st.button("Buka Unggah Data", key="home_cta_menu2", type="primary", use_container_width=True):
            navigate_to_page("2. Penjelajah Kumpulan Data")
            st.rerun()

    with col_s2:
        st.markdown(
            textwrap.dedent("""
                <div class="traffic-step-card">
                    <div class="traffic-step-num">Langkah 2</div>
                    <div class="traffic-step-title">⚡ Latih & Prediksi</div>
                    <div class="traffic-step-desc">Latih model Random Forest & XGBoost dari data Anda atau jalankan prediksi massal berdampingan.</div>
                </div>
            """).strip(),
            unsafe_allow_html=True,
        )
        if st.button("Buka Latih & Prediksi", key="home_cta_menu9", use_container_width=True):
            navigate_to_page("9. Prediksi Batch & Riwayat")
            st.rerun()

    with col_s3:
        st.markdown(
            textwrap.dedent("""
                <div class="traffic-step-card">
                    <div class="traffic-step-num">Langkah 3</div>
                    <div class="traffic-step-title">🌳 Pohon Keputusan</div>
                    <div class="traffic-step-desc">Lihat seluruh diagram pohon keputusan beserta penjelasan otomatis yang menyesuaikan data unggahan Anda.</div>
                </div>
            """).strip(),
            unsafe_allow_html=True,
        )
        if st.button("Lihat Pohon Keputusan", key="home_cta_menu12", use_container_width=True):
            navigate_to_page("12. Diagram Pohon Keputusan")
            st.rerun()

    with col_s4:
        st.markdown(
            textwrap.dedent("""
                <div class="traffic-step-card">
                    <div class="traffic-step-num">Coba Cepat</div>
                    <div class="traffic-step-title">🔮 Simulasi 1 Simpang</div>
                    <div class="traffic-step-desc">Belum punya file? Coba langsung prediksi tundaan & antrean dengan mengatur volume dan lampu hijau.</div>
                </div>
            """).strip(),
            unsafe_allow_html=True,
        )
        if st.button("Coba Prediksi Cepat", key="home_cta_menu3", use_container_width=True):
            navigate_to_page("3. Prediksi Lalu Lintas")
            st.rerun()

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # 2. RINGKASAN SINGKAT KAPABILITAS SISTEM
    # =========================================================================
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        render_kpi_card(
            label="Variabel Input",
            value="8",
            unit="Fitur",
            caption="Volume, kapasitas, siklus & lajur",
            border_accent=COLOR_NAVY,
        )
    with col_kpi2:
        render_kpi_card(
            label="Target Prediksi",
            value="2",
            unit="Output",
            caption="Tundaan (detik/smp) & Antrean (m)",
            border_accent=COLOR_TEAL,
        )
    with col_kpi3:
        render_kpi_card(
            label="Algoritma ML",
            value="RF & XGB",
            unit="",
            caption="Random Forest & XGBoost Regressor",
            border_accent=COLOR_BLUE_PRIMARY,
        )
    with col_kpi4:
        render_kpi_card(
            label="Data Referensi",
            value="1.500",
            unit="baris",
            caption="80% latih (1.200) • 20% uji (300)",
            border_accent=COLOR_BLUE_PRIMARY,
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # =========================================================================
    # 3. INFORMASI TEKNIS & RISET (TERTUTUP RAPI AGAR TAMPILAN TETAP TENANG)
    # =========================================================================
    st.markdown('<div class="traffic-section-header">Informasi Teknis & Dokumentasi Penelitian</div>', unsafe_allow_html=True)
    st.caption("Klik bagian di bawah ini apabila Anda ingin meninjau rincian variabel, alur metodologi, katalog model, atau hasil evaluasi penelitian.")

    with st.expander("📐 1. Rincian 8 Variabel Input & 2 Target Prediksi", expanded=False):
        col_in, col_out = st.columns([3, 2])
        with col_in:
            features_data = [
                ("Traffic_Volume", "Q", "smp/jam", "Arus lalu lintas kendaraan pada pendekat"),
                ("Capacity", "c", "smp/jam", "Kapasitas eksisting pendekat simpang"),
                ("Degree_of_Saturation", "DS", "rasio (Q/c)", "Tingkat kejenuhan lalu lintas"),
                ("Cycle_Time", "C", "detik", "Waktu siklus total lampu lalu lintas"),
                ("Effective_Green_Time", "g", "detik", "Durasi lampu hijau efektif"),
                ("Red_Time", "r", "detik", "Durasi lampu merah"),
                ("Green_Ratio", "λ = g/C", "rasio", "Proporsi waktu hijau terhadap siklus"),
                ("Approach_Lanes", "N", "lajur", "Jumlah lajur fisik pada pendekat"),
            ]
            df_feat = pd.DataFrame(features_data, columns=["Nama Fitur", "Simbol", "Satuan", "Deskripsi"])
            st.dataframe(df_feat, use_container_width=True, hide_index=True)

        with col_out:
            st.markdown(
                f"""
                <div style="background:#FFFFFF; border:1px solid {COLOR_BORDER}; border-radius:8px; padding:14px 16px; margin-bottom:10px;">
                    <div style="font-weight:700; color:{COLOR_NAVY}; font-size:0.94rem;">1. Delay (Tundaan)</div>
                    <div style="font-size:0.83rem; color:#475569; margin-top:4px; line-height:1.45;">
                        Satuan: <b>detik/smp</b> — rata-rata tambahan waktu tempuh kendaraan akibat antrean dan fase lampu merah.
                    </div>
                </div>
                <div style="background:#FFFFFF; border:1px solid {COLOR_BORDER}; border-radius:8px; padding:14px 16px;">
                    <div style="font-weight:700; color:{COLOR_NAVY}; font-size:0.94rem;">2. Queue_Length (Panjang Antrean)</div>
                    <div style="font-size:0.83rem; color:#475569; margin-top:4px; line-height:1.45;">
                        Satuan: <b>meter</b> — panjang deretan kendaraan yang berhenti mengantre di belakang garis henti simpang.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("🔄 2. Latar Belakang, Alur Kerja & Algoritma (RF vs XGBoost)", expanded=False):
        col_bg1, col_bg2 = st.columns([3, 2])
        with col_bg1:
            st.markdown(
                """
                **Tujuan Utama Platform:**
                1. Membandingkan akurasi prediksi **Random Forest** dan **XGBoost** untuk *Traffic Delay* dan *Queue Length*.
                2. Menyediakan visualisasi **Diagram Pohon Keputusan** yang otomatis berubah mengikuti data unggahan pengguna.
                3. Mendukung optimasi alokasi waktu lampu hijau (*Pareto Front*) serta simulasi mikrosimulasi 3D/2D simpang bersinyal (konteks studi: **Kota Kupang, NTT**).
                """
            )
        with col_bg2:
            st.markdown(
                f"""
                <div style="background:#FFFFFF; padding:14px 16px; border-radius:8px; border:1px solid {COLOR_BORDER}; font-size:0.85rem; color:#334155; line-height:1.5;">
                    <b style="color:{COLOR_BLUE_PRIMARY};">● Random Forest</b>: Rata-rata banyak pohon keputusan acak (stabil dan tahan overfitting).<br><br>
                    <b style="color:{COLOR_TEAL};">● XGBoost</b>: Pohon keputusan bertahap (*gradient boosting*) yang mengoreksi galat secara berurutan dengan presisi tinggi.
                </div>
                """,
                unsafe_allow_html=True,
            )
        render_methodology_flow()

    with st.expander("🗄️ 3. Inventaris Dataset, Model Tersimpan & Hasil Evaluasi Resmi (Sintetis)", expanded=False):
        col_dset, col_mod = st.columns(2)
        with col_dset:
            st.markdown("**Dataset Bawaan Proyek:**")
            datasets_info = get_available_datasets_info()
            if datasets_info:
                df_dsets = pd.DataFrame(datasets_info)[["Filename", "Rows", "Columns", "Source_Type"]]
                st.dataframe(df_dsets, use_container_width=True, hide_index=True)
            else:
                st.warning("Tidak ditemukan file dataset di folder `dataset/`.")

        with col_mod:
            st.markdown("**Model Bawaan (`saved_models/`):**")
            models_summary = get_saved_models_summary()
            if models_summary:
                df_models = pd.DataFrame(models_summary)
                cols_disp = [
                    c for c in ["Joblib_File", "Algorithm", "Target", "Variant", "Test_RMSE", "Test_R2"]
                    if c in df_models.columns
                ]
                st.dataframe(df_models[cols_disp], use_container_width=True, hide_index=True)
            else:
                st.warning("Belum ada file model tersimpan di folder `saved_models/`.")

        tab_base, tab_tuned = st.tabs(["Evaluasi Baseline (Sintetis)", "Evaluasi Tuning (Sintetis)"])
        with tab_base:
            df_base = load_artifact_df("results/metrics/model_comparison.csv")
            if df_base is not None:
                st.dataframe(df_base, use_container_width=True, hide_index=True)
            else:
                st.info("Artefak `results/metrics/model_comparison.csv` belum ditemukan.")

        with tab_tuned:
            df_tuned = load_artifact_df("results/optimization/hyperparameter/evaluation_comparison.csv")
            if df_tuned is not None:
                desired_cols = [
                    "Model", "Target", "Baseline_RMSE", "Optimized_RMSE",
                    "Baseline_R2", "Optimized_R2", "RMSE_Improvement_Pct", "Verdict",
                ]
                cols_show = [c for c in desired_cols if c in df_tuned.columns]
                st.dataframe(df_tuned[cols_show], use_container_width=True, hide_index=True)
            else:
                st.info("Artefak `results/optimization/hyperparameter/evaluation_comparison.csv` belum ditemukan.")
