"""Model Comparison View for Traffic ML Studio (Menu 4)."""

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_TEAL,
    COLOR_BORDER,
    apply_plotly_theme,
    compute_derived_signal_features,
    get_shared_prediction_engine,
    render_disclaimer_banner,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_prediction_engine() -> TrafficPredictionEngine:
    """Return shared cached TrafficPredictionEngine instance."""
    return get_shared_prediction_engine()


def render_model_comparison_page():
    """Render the interactive model comparison view (RF vs XGBoost side-by-side)."""
    render_page_header(
        category="PREDIKSI & EVALUASI",
        menu_number=4,
        title="Perbandingan Model (Model Comparison: RF vs XGBoost)",
        description="Bandingkan estimasi serentak antara Random Forest Regressor dan XGBoost Regressor pada kondisi geometrik dan arus simpang yang identik.",
        badges=[
            ("Random Forest", BADGE_PRIMARY),
            ("XGBoost", BADGE_INFO),
            ("Analisis Deviasi", BADGE_NAVY),
        ],
    )

    render_disclaimer_banner()

    engine = get_prediction_engine()

    # Model Variant Selector
    st.markdown("### ⚙️ 1. Pilihan Varian Model")
    variant = st.radio(
        "Varian yang Dibandingkan:",
        ["Baseline Models (v1.1.0)", "Optimized Models (v1.4.0 Tuned)"],
        horizontal=True,
    )
    is_tuned = "Optimized" in variant

    rf_key = "random_forest_optimized" if is_tuned else "random_forest"
    xgb_key = "xgboost_optimized" if is_tuned else "xgboost"

    st.markdown("---")

    # Input Parameters Form
    st.markdown("### 🎛️ 2. Parameter Input Simpang Bersama")
    st.caption("Parameter ini akan diumpankan secara serentak ke kedua algoritma model.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        volume = st.number_input("Volume (Q) [smp/jam]:", min_value=100.0, max_value=3000.0, value=850.0, step=25.0)
        capacity = st.number_input("Kapasitas (c) [smp/jam]:", min_value=200.0, max_value=3500.0, value=1000.0, step=25.0)
    with col2:
        cycle_time = st.number_input("Waktu Siklus (C) [detik]:", min_value=40.0, max_value=180.0, value=90.0, step=5.0)
        green_time = st.number_input("Waktu Hijau (g) [detik]:", min_value=10.0, max_value=float(cycle_time - 15.0), value=40.0, step=2.0)
    with col3:
        lost_time = st.number_input(
            "Waktu Hilang (L) [detik]:",
            min_value=2.0,
            max_value=10.0,
            value=4.5,
            step=0.5,
            help="Total waktu hilang per siklus (rentang data latih: 3.0 s.d. 6.0s, median 4.5s).",
        )
        lanes = st.slider("Jumlah Lajur (N):", min_value=1, max_value=4, value=2, step=1)
    with col4:
        # Dynamic computation using shared physical derivation: C = g + r + L
        red_time, green_ratio, timing_valid, timing_err = compute_derived_signal_features(
            cycle_time=cycle_time,
            effective_green=green_time,
            lost_time=lost_time,
        )
        ds_val = round(volume / capacity, 3) if capacity > 0 else 0.0
        st.metric("Derajat Kejenuhan (DS)", f"{ds_val:.3f}")
        if timing_valid:
            st.metric("Waktu Merah (Red_Time)", f"{red_time:.1f} s")
            st.metric("Rasio Hijau (λ)", f"{green_ratio:.3f}")
        else:
            st.error(timing_err)

    sample_dict = {
        "Traffic_Volume": float(volume),
        "Capacity": float(capacity),
        "Degree_of_Saturation": float(ds_val),
        "Cycle_Time": float(cycle_time),
        "Effective_Green_Time": float(green_time),
        "Red_Time": float(red_time),
        "Green_Ratio": float(green_ratio),
        "Approach_Lanes": int(lanes),
    }

    st.markdown("---")

    # Execution & Side-by-Side Comparison
    st.markdown("### 📊 3. Hasil Perbandingan Prediksi Simultan")

    if st.button("Bandingkan Prediksi Random Forest & XGBoost", type="primary", use_container_width=True):
        if not timing_valid:
            st.error(f"Gagal membandingkan model: {timing_err} Harap sesuaikan parameter waktu siklus atau hijau.")
        else:
            try:
                with st.spinner("Mengeksekusi inferensi pada kedua model..."):
                    res_rf = engine.predict_single(input_data=sample_dict, model_name=rf_key, targets=["Delay", "Queue_Length"])
                    res_xgb = engine.predict_single(input_data=sample_dict, model_name=xgb_key, targets=["Delay", "Queue_Length"])

                st.session_state["last_model_comparison"] = {
                    "res_rf": res_rf,
                    "res_xgb": res_xgb,
                    "is_tuned": is_tuned,
                }
            except Exception as e:
                st.error(f"Gagal membandingkan model: {e}")

    # Render results from session state for DOM lifecycle stability
    comp_state = st.session_state.get("last_model_comparison")
    if comp_state is not None:
        res_rf = comp_state["res_rf"]
        res_xgb = comp_state["res_xgb"]
        card_is_tuned = comp_state.get("is_tuned", is_tuned)

        rf_delay = res_rf["predictions"]["Delay"]["value"]
        rf_queue = res_rf["predictions"]["Queue_Length"]["value"]
        xgb_delay = res_xgb["predictions"]["Delay"]["value"]
        xgb_queue = res_xgb["predictions"]["Queue_Length"]["value"]

        # Calculate differences
        diff_delay = xgb_delay - rf_delay
        diff_delay_pct = (diff_delay / rf_delay) * 100 if rf_delay > 0 else 0.0

        diff_queue = xgb_queue - rf_queue
        diff_queue_pct = (diff_queue / rf_queue) * 100 if rf_queue > 0 else 0.0

        # Side-by-side cards with clean Modern Traffic Analytics styling
        col_rf, col_diff, col_xgb = st.columns([5, 3, 5])

        with col_rf:
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-top: 4px solid {COLOR_BLUE_PRIMARY}; border-radius: 10px; padding: 18px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
                    <div style="font-size: 0.95rem; font-weight: 700; color: {COLOR_NAVY};">🌲 Random Forest ({'Tuned' if card_is_tuned else 'Baseline'})</div>
                    <div style="border-top: 1px solid {COLOR_BORDER}; margin: 12px 0;"></div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B;">Prediksi Delay</div>
                    <div style="font-size: 1.85rem; font-weight: 700; color: {COLOR_BLUE_PRIMARY};">{rf_delay:.2f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">s</span></div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B; margin-top: 10px;">Prediksi Queue Length</div>
                    <div style="font-size: 1.85rem; font-weight: 700; color: {COLOR_BLUE_PRIMARY};">{rf_queue:.2f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">m</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_diff:
            diff_delay_color = COLOR_TEAL if diff_delay <= 0 else COLOR_BLUE_PRIMARY
            diff_queue_color = COLOR_TEAL if diff_queue <= 0 else COLOR_BLUE_PRIMARY
            st.markdown(
                f"""
                <div style="background-color: #F8FAFC; border: 1px solid {COLOR_BORDER}; border-radius: 10px; padding: 18px; text-align: center; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                    <div style="font-size: 0.95rem; font-weight: 700; color: #475569;">↔️ Deviasi (XGB − RF)</div>
                    <div style="border-top: 1px solid {COLOR_BORDER}; margin: 12px 0;"></div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B;">Selisih Delay</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: {diff_delay_color};">
                        {diff_delay:+.2f} s ({diff_delay_pct:+.1f}%)
                    </div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B; margin-top: 18px;">Selisih Queue</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: {diff_queue_color};">
                        {diff_queue:+.2f} m ({diff_queue_pct:+.1f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_xgb:
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-top: 4px solid {COLOR_TEAL}; border-radius: 10px; padding: 18px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
                    <div style="font-size: 0.95rem; font-weight: 700; color: {COLOR_NAVY};">⚡ XGBoost ({'Tuned' if card_is_tuned else 'Baseline'})</div>
                    <div style="border-top: 1px solid {COLOR_BORDER}; margin: 12px 0;"></div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B;">Prediksi Delay</div>
                    <div style="font-size: 1.85rem; font-weight: 700; color: {COLOR_TEAL};">{xgb_delay:.2f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">s</span></div>
                    <div style="font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: #64748B; margin-top: 10px;">Prediksi Queue Length</div>
                    <div style="font-size: 1.85rem; font-weight: 700; color: {COLOR_TEAL};">{xgb_queue:.2f} <span style="font-size: 0.9rem; font-weight: 500; color: #64748B;">m</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Visual Comparison Bar Charts inside stable container
        st.markdown("### 📈 4. Visualisasi Grafik Perbandingan Model")
        with st.container():
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                fig_delay = go.Figure(
                    data=[
                        go.Bar(name="Random Forest", x=["Traffic Delay"], y=[rf_delay], marker_color=COLOR_BLUE_PRIMARY, text=[f"{rf_delay:.2f} s"], textposition="auto"),
                        go.Bar(name="XGBoost", x=["Traffic Delay"], y=[xgb_delay], marker_color=COLOR_TEAL, text=[f"{xgb_delay:.2f} s"], textposition="auto"),
                    ]
                )
                fig_delay = apply_plotly_theme(
                    fig_delay,
                    title="Perbandingan Traffic Delay (detik/smp)",
                    yaxis_title="Delay (detik/smp)",
                    height=320,
                    barmode="group",
                )
                try:
                    st.plotly_chart(fig_delay, use_container_width=True, key="model_comp_delay_chart")
                except Exception as chart_err:
                    st.warning(f"Gagal merender grafik delay: {chart_err}")

            with col_chart2:
                fig_queue = go.Figure(
                    data=[
                        go.Bar(name="Random Forest", x=["Queue Length"], y=[rf_queue], marker_color=COLOR_BLUE_PRIMARY, text=[f"{rf_queue:.2f} m"], textposition="auto"),
                        go.Bar(name="XGBoost", x=["Queue Length"], y=[xgb_queue], marker_color=COLOR_TEAL, text=[f"{xgb_queue:.2f} m"], textposition="auto"),
                    ]
                )
                fig_queue = apply_plotly_theme(
                    fig_queue,
                    title="Perbandingan Queue Length (meter)",
                    yaxis_title="Queue Length (meter)",
                    height=320,
                    barmode="group",
                )
                try:
                    st.plotly_chart(fig_queue, use_container_width=True, key="model_comp_queue_chart")
                except Exception as chart_err:
                    st.warning(f"Gagal merender grafik antrean: {chart_err}")

        st.markdown("---")

        # Academic Best Model Recommendation
        st.markdown("### 🏆 5. Rekomendasi Model Terbaik Berdasarkan Metrik Uji Resmi")
        st.markdown(
            f"""
            <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-radius: 10px; padding: 18px 20px; font-size: 0.88rem; line-height: 1.55; color: #334155;">
                Berdasarkan evaluasi independen pada data uji (<i>test set</i> 300 sampel independen) yang tercatat di repositori resmi:
                <ul style="margin: 8px 0 12px 18px;">
                    <li><b>Target Traffic Delay</b>: <b style="color:{COLOR_BLUE_PRIMARY};">Random Forest Regression</b> adalah model terbaik (Test RMSE: <b>4.2773</b>, R²: <b>0.9932</b> pada baseline; dan <b>4.1900</b> pada tuned model).</li>
                    <li><b>Target Queue Length</b>: <b style="color:{COLOR_TEAL};">XGBoost Regression</b> adalah model terbaik (Test RMSE: <b>27.7782</b>, R²: <b>0.9834</b> pada baseline; dan <b>25.2645</b> pada tuned model).</li>
                </ul>
                <div class="traffic-callout-info" style="margin-bottom:0;">
                    <b>Prinsip Metodologis:</b> Sistem secara objektif <b>tidak memaksakan satu algoritma sebagai pemenang tunggal untuk kedua target</b>.
                    Random Forest unggul dalam ketahanan variansi tundaan, sementara XGBoost lebih presisi dalam memodelkan pertumbuhan panjang antrean.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
