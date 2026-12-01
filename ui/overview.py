"""Overview View for Traffic ML Studio (Menu 1)."""

import textwrap
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_TEAL,
    COLOR_BORDER,
    get_available_datasets_info,
    get_saved_models_summary,
    load_artifact_df,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


def render_methodology_flow():
    """Render an interactive graphical methodology flowchart using Plotly."""
    fig = go.Figure()

    stages = [
        {"x": 0.1, "y": 0.5, "title": "1. Ingest Data", "desc": "CSV / Excel<br>8 Fitur Fisik"},
        {"x": 0.3, "y": 0.5, "title": "2. Preprocessing", "desc": "Validasi Fisik<br>No Leakage (80:20)"},
        {"x": 0.5, "y": 0.5, "title": "3. Pelatihan ML", "desc": "Random Forest &<br>XGBoost (5-Fold CV)"},
        {"x": 0.7, "y": 0.5, "title": "4. Tuning & Engine", "desc": "Hyperparameter Tuning<br>& Prediction Engine"},
        {"x": 0.9, "y": 0.5, "title": "5. Optimasi Sinyal", "desc": "Alokasi Waktu Hijau<br>& Pareto Front"},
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
            arrowwidth=2.5,
            arrowcolor=COLOR_BLUE_PRIMARY,
        )

    for stage in stages:
        fig.add_trace(
            go.Scatter(
                x=[stage["x"]],
                y=[stage["y"]],
                mode="markers+text",
                marker=dict(size=44, color=COLOR_NAVY, line=dict(color=COLOR_BLUE_PRIMARY, width=3)),
                text=[f"<b>{stage['title']}</b><br><span style='font-size:10px; color:#475569;'>{stage['desc']}</span>"],
                textposition="bottom center",
                hoverinfo="text",
                hovertext=f"{stage['title']}: {stage['desc'].replace('<br>', ' ')}",
            )
        )

    fig.update_layout(
        showlegend=False,
        height=190,
        margin=dict(l=20, r=20, t=15, b=65),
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
    """Render the full research Overview page."""
    render_page_header(
        category="DASHBOARD",
        menu_number=1,
        title="Gambaran Umum (Overview Penelitian & Sistem)",
        description="Platform analitik komparatif Machine Learning untuk estimasi kinerja simpang bersinyal perkotaan dan optimasi alokasi waktu hijau.",
        badges=[
            ("Penelitian Komparatif", BADGE_PRIMARY),
            ("Simpang Bersinyal", BADGE_NAVY),
            ("Kota Kupang", BADGE_INFO),
        ],
    )

    render_disclaimer_banner()

    # Top KPI Metrics Row
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        render_kpi_card(
            label="Total Data Latih",
            value="1.500",
            unit="smp",
            caption="1.200 Latih (80%) • 300 Uji (20%)",
            border_accent=COLOR_BLUE_PRIMARY,
        )
    with col_kpi2:
        render_kpi_card(
            label="Variabel Fisik",
            value="8",
            unit="Fitur",
            caption="Geometri, Arus & Sinyal Fisik",
            border_accent=COLOR_NAVY,
        )
    with col_kpi3:
        render_kpi_card(
            label="Target Prediksi",
            value="2",
            unit="Metrik",
            caption="Delay (detik/smp) & Queue (m)",
            border_accent=COLOR_TEAL,
        )
    with col_kpi4:
        render_kpi_card(
            label="Model Komparatif",
            value="RF & XGB",
            unit="Ensemble",
            caption="Baseline v1.1.0 & Tuned v1.4.0",
            border_accent=COLOR_BLUE_PRIMARY,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Section 1: Latar Belakang & Tujuan
    st.markdown("### 🎯 1. Latar Belakang dan Tujuan Penelitian")
    col_bg1, col_bg2 = st.columns([3, 2])
    with col_bg1:
        st.markdown(
            r"""
            Kinerja simpang bersinyal di wilayah perkotaan (dengan konteks rencana penerapan di **Kota Kupang, Nusa Tenggara Timur**)
            sangat rentan terhadap fluktuasi volume lalu lintas, proporsi kendaraan heterogen, dan alokasi waktu lampu hijau yang kaku.

            **Tujuan Utama Proyek**:
            1. **Pemodelan Prediktif Komparatif**: Membandingkan akurasi estimasi antara algoritma **Random Forest Regression** dan **XGBoost Regression** untuk dua indikator utama kinerja simpang bersinyal:
               - **Traffic Delay** (Tundaan Lalu Lintas, detik/smp).
               - **Queue Length** (Panjang Antrean Kendaraan, meter).
            2. **Traffic Signal Timing Optimization**: Mengevaluasi alternatif alokasi waktu hijau ($g_i$) antar-fase berbasis model terlatih untuk meminimalkan tundaan dan antrean dengan tetap mematuhi batasan fisik konservasi waktu siklus ($\sum g_i + L_{\text{tot}} = C$).
            3. **Multi-Objective Trade-off**: Mengidentifikasi himpunan konfigurasi waktu hijau yang optimal secara Pareto (*non-dominated solutions*).
            """
        )
    with col_bg2:
        card_algo = textwrap.dedent(f"""
            <div style="background-color: #FFFFFF; padding: 18px 20px; border-radius: 10px; border: 1px solid {COLOR_BORDER}; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
                <div style="font-weight:700; color:{COLOR_NAVY}; margin-bottom: 8px; font-size: 1rem;">🔬 Karakteristik Algoritma</div>
                <div style="font-size: 0.88rem; color: #334155; line-height: 1.5; margin-bottom: 10px;">
                    <b style="color:{COLOR_BLUE_PRIMARY};">● Random Forest</b>: Ensemble bagging pohon keputusan acak. Sangat kuat dalam mencegah overfitting dan stabil pada variansi data.
                </div>
                <div style="font-size: 0.88rem; color: #334155; line-height: 1.5;">
                    <b style="color:{COLOR_TEAL};">● XGBoost</b>: Gradient boosting berbasis regularisasi L1/L2. Menghasilkan konvergensi presisi tinggi dengan bobot residu bertahap.
                </div>
            </div>
        """).strip()
        st.markdown(card_algo, unsafe_allow_html=True)

    st.markdown("---")

    # Section 2: Diagram Metodologi
    st.markdown("### 🔄 2. Diagram Alur Metodologi Sistem")
    render_methodology_flow()

    st.markdown("---")

    # Section 3: Variabel Input dan Target
    st.markdown("### 📐 3. Variabel Input (8 Fitur Fisik) dan Target Prediksi")
    col_in, col_out = st.columns([3, 2])

    with col_in:
        st.markdown("**8 Variabel Input Rekayasa Lalu Lintas:**")
        features_data = [
            ("Traffic_Volume", "Q", "smp/jam", "Arus lalu lintas kendaraan yang tiba di pendekat"),
            ("Capacity", "c", "smp/jam", "Kapasitas eksisting pendekat simpang"),
            ("Degree_of_Saturation", "DS", "rasio (Q/c)", "Tingkat kejenuhan pendekat simpang"),
            ("Cycle_Time", "C", "detik", "Waktu siklus total sinyal lampu lalu lintas"),
            ("Effective_Green_Time", "g", "detik", "Durasi waktu hijau efektif pada pendekat"),
            ("Red_Time", "r", "detik", "Durasi waktu merah pada pendekat"),
            ("Green_Ratio", "λ = g/C", "rasio", "Rasio waktu hijau terhadap waktu siklus"),
            ("Approach_Lanes", "N", "lajur", "Jumlah lajur fisik efektif pada pendekat simpang"),
        ]
        df_feat = pd.DataFrame(features_data, columns=["Nama Fitur", "Simbol", "Satuan", "Deskripsi Fisik"])
        st.dataframe(df_feat, use_container_width=True, hide_index=True)

    with col_out:
        st.markdown("**2 Target Prediksi (Output):**")
        target_cards = textwrap.dedent(f"""
            <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                <div style="font-weight: 700; color: {COLOR_NAVY}; font-size: 0.98rem;">1. Traffic Delay</div>
                <div style="font-size: 0.85rem; color: #475569; margin-top: 4px; line-height: 1.4;">
                    Satuan: <b>detik/smp</b> (detik per satuan mobil penumpang)<br>
                    Rata-rata waktu tambahan yang dialami kendaraan saat melewati simpang akibat antrean dan fase merah.
                </div>
            </div>
            <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                <div style="font-weight: 700; color: {COLOR_NAVY}; font-size: 0.98rem;">2. Queue Length</div>
                <div style="font-size: 0.85rem; color: #475569; margin-top: 4px; line-height: 1.4;">
                    Satuan: <b>meter</b> (panjang antrean fisik di pendekat)<br>
                    Akumulasi fisik deretan kendaraan yang berhenti mengantre di garis henti pendekat simpang.
                </div>
            </div>
        """).strip()
        st.markdown(target_cards, unsafe_allow_html=True)

    st.markdown("---")

    # Section 4: Inventaris Dataset & Model Tersimpan Aktual
    st.markdown("### 🗄️ 4. Inventaris Dataset & Model Tersimpan di Sistem")
    col_dset, col_mod = st.columns(2)

    with col_dset:
        st.markdown("**Dataset yang Tersedia di Disk:**")
        datasets_info = get_available_datasets_info()
        if datasets_info:
            df_dsets = pd.DataFrame(datasets_info)[["Filename", "Rows", "Columns", "Source_Type"]]
            st.dataframe(df_dsets, use_container_width=True, hide_index=True)
        else:
            st.warning("Tidak ditemukan file dataset di folder `dataset/`.")

    with col_mod:
        st.markdown("**Model Tersimpan Aktual (`saved_models/`):**")
        models_summary = get_saved_models_summary()
        if models_summary:
            df_models = pd.DataFrame(models_summary)
            cols_disp = [
                c for c in [
                    "Joblib_File",
                    "Algorithm",
                    "Target",
                    "Variant",
                    "Source",
                    "Test_RMSE",
                    "Test_R2",
                    "Metadata_Status",
                ] if c in df_models.columns
            ]
            st.dataframe(df_models[cols_disp], use_container_width=True, hide_index=True)
        else:
            st.warning("Belum ada file model tersimpan di folder `saved_models/`.")

    st.markdown("---")

    # Section 5: Hasil Evaluasi Resmi dari Artefak
    st.markdown("### 📊 5. Hasil Evaluasi Resmi dari Artefak Eksperimen")
    tab_base, tab_tuned = st.tabs(["A. Baseline Model Comparison (v1.1.0)", "B. Hyperparameter Tuning Comparison (v1.4.0)"])

    with tab_base:
        st.markdown("*Dibaca langsung dari artefak: `results/metrics/model_comparison.csv`*")
        df_base = load_artifact_df("results/metrics/model_comparison.csv")
        if df_base is not None:
            st.dataframe(df_base, use_container_width=True, hide_index=True)
            st.markdown(
                """
                **Ringkasan Evaluasi Baseline:**
                - **Target Delay**: **Random Forest** mengungguli XGBoost (Test RMSE: **4.2773** vs 5.4226, Test $R^2$: **0.9932** vs 0.9891).
                - **Target Queue Length**: **XGBoost** mengungguli Random Forest (Test RMSE: **27.7782** vs 28.7191, Test $R^2$: **0.9834** vs 0.9822).
                """
            )
        else:
            st.info("Artefak `results/metrics/model_comparison.csv` belum ditemukan.")

    with tab_tuned:
        st.markdown("*Dibaca langsung dari artefak: `results/optimization/hyperparameter/evaluation_comparison.csv`*")
        df_tuned = load_artifact_df("results/optimization/hyperparameter/evaluation_comparison.csv")
        if df_tuned is not None:
            desired_cols = [
                "Model",
                "Target",
                "Baseline_RMSE",
                "Optimized_RMSE",
                "Baseline_R2",
                "Optimized_R2",
                "RMSE_Improvement_Pct",
                "Verdict",
            ]
            cols_show = [c for c in desired_cols if c in df_tuned.columns]
            st.dataframe(df_tuned[cols_show], use_container_width=True, hide_index=True)
            st.markdown(
                """
                **Catatan Transparansi Tuning:**
                - **RF Delay**: Membaik (+2.04% reduksi RMSE).
                - **RF Queue Length**: Mengalami regresi minor pada held-out test set (-4.14%) meskipun membaik pada training cross-validation fold. **Model baseline tetap dipertahankan sebagai default sistem.**
                - **XGB Delay**: Membaik (+5.81% reduksi RMSE).
                - **XGB Queue Length**: Membaik signifikan (+15.62% reduksi RMSE).
                """
            )
        else:
            st.info("Artefak `results/optimization/hyperparameter/evaluation_comparison.csv` belum ditemukan.")

