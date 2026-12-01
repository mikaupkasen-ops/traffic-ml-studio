"""Traffic Prediction View for Traffic ML Studio (Menu 3)."""

from pathlib import Path
import streamlit as st

from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import (
    BADGE_INFO,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_TEAL,
    COLOR_BORDER,
    compute_derived_signal_features,
    get_shared_prediction_engine,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_prediction_engine() -> TrafficPredictionEngine:
    """Return shared cached TrafficPredictionEngine instance."""
    return get_shared_prediction_engine()


def render_traffic_prediction_page():
    """Render the full interactive single-intersection prediction page."""
    render_page_header(
        category="PREDIKSI & EVALUASI",
        menu_number=3,
        title="Prediksi Lalu Lintas (Traffic Prediction)",
        description="Simulasi inferensi komputasi untuk estimasi Traffic Delay dan Queue Length berbasis parameter operasional, geometrik dan alokasi sinyal.",
        badges=[
            ("Inferensi Tunggal", BADGE_PRIMARY),
            ("Konservasi Siklus", BADGE_SUCCESS),
            ("Multi-Target", BADGE_INFO),
        ],
    )

    render_disclaimer_banner()

    engine = get_prediction_engine()

    # 1. Pilihan Model dan Varian
    st.markdown("### ⚙️ 1. Pemilihan Algoritma Model")
    col_alg, col_var = st.columns(2)

    with col_alg:
        model_choice = st.selectbox(
            "Algoritma Model Evaluator:",
            ["Random Forest Regressor", "XGBoost Regressor"],
            help="Pilih algoritma pemodelan yang akan mengeksekusi inferensi.",
        )
    with col_var:
        variant_choice = st.selectbox(
            "Varian Model:",
            ["Baseline Model", "Optimized (Tuned) Model"],
            help="Baseline: model default hasil pelatihan awal. Optimized: model hasil penyetelan hiperparameter v1.4.0.",
        )

    # Map model key for PredictionEngine
    is_tuned = "Optimized" in variant_choice
    if "Random Forest" in model_choice:
        model_key = "random_forest_optimized" if is_tuned else "random_forest"
    else:
        model_key = "xgboost_optimized" if is_tuned else "xgboost"

    st.markdown("---")

    # 2. Form Input 8 Variabel Fisik
    st.markdown("### 🎛️ 2. Parameter Operasional dan Geometrik Simpang (8 Variabel)")
    st.caption("Rentang input didesain mengikuti domain pelatihan fisik proyek. Anda dapat mengetikkan nilai angka langsung atau menggeser slider.")

    # Preset selector for fast demonstration
    preset = st.radio(
        "Pilih Preset Kondisi Simpang:",
        ["Kondisi Sedang (Near Capacity, DS ~ 0.85)", "Kondisi Lancar (Undersaturated, DS ~ 0.50)", "Kondisi Padat (Oversaturated, DS ~ 1.15)", "Kustom Manual"],
        horizontal=True,
    )

    # Default values based on preset
    if preset == "Kondisi Sedang (Near Capacity, DS ~ 0.85)":
        d_vol, d_cap, d_cycle, d_green, d_lanes = 850.0, 1000.0, 90.0, 40.0, 2
    elif preset == "Kondisi Lancar (Undersaturated, DS ~ 0.50)":
        d_vol, d_cap, d_cycle, d_green, d_lanes = 500.0, 1000.0, 80.0, 35.0, 2
    elif preset == "Kondisi Padat (Oversaturated, DS ~ 1.15)":
        d_vol, d_cap, d_cycle, d_green, d_lanes = 1150.0, 1000.0, 100.0, 38.0, 2
    else:
        d_vol, d_cap, d_cycle, d_green, d_lanes = 750.0, 950.0, 90.0, 40.0, 2

    col_inp1, col_inp2 = st.columns(2)

    with col_inp1:
        st.markdown(
            f"""
            <div style="font-size:0.88rem; font-weight:700; color:{COLOR_NAVY}; margin-bottom:6px;">
                🏢 Arus Lalu Lintas & Geometri Pendekat
            </div>
            """,
            unsafe_allow_html=True,
        )
        volume = st.number_input(
            "Volume Lalu Lintas (Traffic_Volume) [smp/jam]:",
            min_value=50.0,
            max_value=3500.0,
            value=float(d_vol),
            step=25.0,
            help="Arus kendaraan yang tiba di pendekat simpang dalam satuan mobil penumpang per jam.",
        )
        capacity = st.number_input(
            "Kapasitas Pendekat (Capacity) [smp/jam]:",
            min_value=100.0,
            max_value=4000.0,
            value=float(d_cap),
            step=25.0,
            help="Kapasitas maksimum pendekat simpang dalam meloloskan arus kendaraan.",
        )
        lanes = st.slider(
            "Jumlah Lajur Efektif (Approach_Lanes) [lajur]:",
            min_value=1,
            max_value=5,
            value=int(d_lanes),
            step=1,
            help="Jumlah lajur fisik kendaraan pada garis henti pendekat simpang.",
        )

    with col_inp2:
        st.markdown(
            f"""
            <div style="font-size:0.88rem; font-weight:700; color:{COLOR_NAVY}; margin-bottom:6px;">
                ⏱️ Waktu Sinyal & Keseimbangan Siklus
            </div>
            """,
            unsafe_allow_html=True,
        )
        cycle_time = st.number_input(
            "Waktu Siklus (Cycle_Time, C) [detik]:",
            min_value=40.0,
            max_value=180.0,
            value=float(d_cycle),
            step=5.0,
            help="Durasi total satu siklus sinyal lampu lalu lintas.",
        )
        green_time = st.number_input(
            "Waktu Hijau Efektif (Effective_Green_Time, g) [detik]:",
            min_value=10.0,
            max_value=float(cycle_time - 15.0),
            value=min(float(d_green), float(cycle_time - 15.0)),
            step=2.0,
            help="Durasi waktu hijau efektif pada pendekat simpang.",
        )
        lost_time = st.number_input(
            "Waktu Hilang Siklus (Lost_Time, L) [detik]:",
            min_value=2.0,
            max_value=10.0,
            value=4.5,
            step=0.5,
            help="Total waktu hilang per siklus (kuning + all-red). Berdasarkan generator dataset: L uniform [3.0, 6.0]s, median 4.5s.",
        )

        # Dynamic computation of physically coupled features (C = g + r + L)
        red_time_calc, green_ratio_calc, timing_valid, timing_err = compute_derived_signal_features(
            cycle_time=cycle_time,
            effective_green=green_time,
            lost_time=lost_time,
        )

        if timing_valid:
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; padding: 10px 14px; border-radius: 8px; font-size: 0.82rem; color: #334155; margin-top: 8px;">
                    <b style="color:{COLOR_NAVY};">Turunan Fisik Konsisten (C = g + r + L):</b><br>
                    - Waktu Merah (Red_Time = C - g - L): <b>{red_time_calc:.1f} detik</b><br>
                    - Rasio Hijau (Green_Ratio = g/C): <b>{green_ratio_calc:.3f}</b><br>
                    - Waktu Hilang (Lost_Time): <b>{lost_time:.1f} detik</b>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.error(f"⚠️ {timing_err}")

    # Derived Degree of Saturation
    ds_calc = round(volume / capacity, 3) if capacity > 0 else 0.0

    st.markdown("---")

    # 3. Status Domain & Peringatan Fisik
    st.markdown("### ⚠️ 3. Status Derajat Kejenuhan (DS) & Domain Data Latih")
    col_ds1, col_ds2 = st.columns([1, 2])

    with col_ds1:
        st.metric("Derajat Kejenuhan (DS)", f"{ds_calc:.3f}")

    with col_ds2:
        if ds_calc < 0.250:
            st.warning(f"ℹ️ **Underflow Domain:** Nilai DS ({ds_calc:.3f}) berada di bawah rentang data latih (min 0.250). Arus sangat sepi.", icon="ℹ️")
        elif ds_calc <= 0.85:
            st.success(f"✅ **Stabil / Undersaturated:** Kondisi arus stabil (DS = {ds_calc:.3f} ≤ 0.85). Antrean terurai dalam satu fase hijau.", icon="✅")
        elif ds_calc <= 1.0:
            st.info(f"⚡ **Mendekati Jenuh (Near Capacity):** Kondisi arus padat (0.85 < DS = {ds_calc:.3f} ≤ 1.0). Tundaan mulai meningkat tajam.", icon="⚡")
        elif ds_calc <= 1.42:
            st.warning(f"⚠️ **Lewat Jenuh (Oversaturated):** Arus melebihi kapasitas (1.0 < DS = {ds_calc:.3f} ≤ 1.42). Antrean bertumpuk antar-siklus.", icon="⚠️")
        else:
            st.error(
                f"🚨 **Peringatan Ekstrapolasi Univariat:** Nilai DS ({ds_calc:.3f} > 1.42) berada di luar domain data latih sintetis (max 1.419). "
                "Pohon keputusan (RF & XGBoost) dapat memprediksi nilai konstan/plateau di zona ini.",
                icon="🚨",
            )

    st.markdown("---")

    # 4. Eksekusi Prediksi
    st.markdown("### 🚀 4. Eksekusi Prediksi Kinerja Simpang")

    sample_dict = {
        "Traffic_Volume": float(volume),
        "Capacity": float(capacity),
        "Degree_of_Saturation": float(ds_calc),
        "Cycle_Time": float(cycle_time),
        "Effective_Green_Time": float(green_time),
        "Red_Time": float(red_time_calc),
        "Green_Ratio": float(green_ratio_calc),
        "Approach_Lanes": int(lanes),
    }

    if st.button("Jalankan Prediksi Inferensi", type="primary", use_container_width=True):
        if not timing_valid:
            st.error(f"Gagal mengeksekusi inferensi: {timing_err} Harap sesuaikan waktu hijau atau waktu siklus.")
            return

        try:
            with st.spinner("Mengeksekusi inferensi model..."):
                pred_results = engine.predict_single(
                    input_data=sample_dict,
                    model_name=model_key,
                    targets=["Delay", "Queue_Length"],
                )

            delay_pred = pred_results["predictions"]["Delay"]["value"]
            queue_pred = pred_results["predictions"]["Queue_Length"]["value"]

            st.success(f"Prediksi berhasil dieksekusi menggunakan model **{model_choice} ({variant_choice})**!")

            col_res1, col_res2 = st.columns(2)
            with col_res1:
                render_kpi_card(
                    label="Estimasi Traffic Delay",
                    value=f"{delay_pred:.2f}",
                    unit="detik/smp",
                    caption=f"Tundaan rata-rata kendaraan ({model_choice.split(' ')[0]})",
                    border_accent=COLOR_BLUE_PRIMARY,
                )
            with col_res2:
                render_kpi_card(
                    label="Estimasi Queue Length",
                    value=f"{queue_pred:.2f}",
                    unit="meter",
                    caption=f"Panjang antrean fisik di pendekat ({model_choice.split(' ')[0]})",
                    border_accent=COLOR_TEAL,
                )

            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            with st.expander("🔍 Lihat Rekap Parameter Input yang Digunakan"):
                st.json(sample_dict)

        except Exception as e:
            st.error(f"Gagal melakukan inferensi: {e}")

