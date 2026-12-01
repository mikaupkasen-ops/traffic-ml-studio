"""Model Evaluation View for Traffic ML Studio (Menu 5)."""

from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
import plotly.express as px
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
    COLOR_DANGER,
    COLOR_BASELINE,
    apply_plotly_theme,
    load_artifact_df,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def compute_model_residuals(
    df_predictions: pd.DataFrame,
    target: str = "Delay",
) -> Dict[str, Any]:
    """Compute regression residuals strictly following standard mathematical definition: e_i = y_i - y_hat_i.

    Parameters
    ----------
    df_predictions : pd.DataFrame
        DataFrame containing test set predictions.
    target : str
        'Delay' or 'Queue_Length'.

    Returns
    -------
    dict with actual, rf_residuals, xgb_residuals, stats, and plot DataFrame.
    """
    is_delay = "delay" in target.lower()
    if is_delay:
        col_actual = "Actual_Delay"
        col_rf = "Predicted_Delay_RF"
        col_xgb = "Predicted_Delay_XGB"
        unit_str = "detik/smp"
        target_name = "Traffic Delay"
    else:
        col_actual = "Actual_Queue_Length"
        col_rf = "Predicted_Queue_RF"
        col_xgb = "Predicted_Queue_XGB"
        unit_str = "meter"
        target_name = "Queue Length"

    # Strictly: Residual = Actual - Predicted (e_i = y_i - y_hat_i)
    # Positive residual: Actual > Predicted (Underestimation)
    # Negative residual: Actual < Predicted (Overestimation)
    rf_residuals = df_predictions[col_actual] - df_predictions[col_rf]
    xgb_residuals = df_predictions[col_actual] - df_predictions[col_xgb]

    df_res_plot = pd.DataFrame({
        "Actual": np.tile(df_predictions[col_actual].values, 2),
        "Residual": np.concatenate([rf_residuals.values, xgb_residuals.values]),
        "Model": ["Random Forest"] * len(df_predictions) + ["XGBoost"] * len(df_predictions),
    })

    return {
        "target_name": target_name,
        "unit": unit_str,
        "col_actual": col_actual,
        "col_rf": col_rf,
        "col_xgb": col_xgb,
        "rf_residuals": rf_residuals,
        "xgb_residuals": xgb_residuals,
        "df_res_plot": df_res_plot,
        "rf_stats": {
            "mean": float(rf_residuals.mean()),
            "std": float(rf_residuals.std()),
            "min": float(rf_residuals.min()),
            "max": float(rf_residuals.max()),
        },
        "xgb_stats": {
            "mean": float(xgb_residuals.mean()),
            "std": float(xgb_residuals.std()),
            "min": float(xgb_residuals.min()),
            "max": float(xgb_residuals.max()),
        },
    }


def render_model_evaluation_page():
    """Render the comprehensive Model Evaluation page using official artifacts."""
    render_page_header(
        category="PREDIKSI & EVALUASI",
        menu_number=5,
        title="Evaluasi Model (Model Evaluation & Metrics)",
        description="Analisis metrik evaluasi model Machine Learning pada data uji independen (300 sampel) dan lipatan validasi silang (5-Fold CV).",
        badges=[
            ("300 Sampel Uji", BADGE_NAVY),
            ("5-Fold CV", BADGE_INFO),
            ("Residual e = y - ŷ", BADGE_PRIMARY),
        ],
    )

    render_disclaimer_banner()

    # Load artifacts
    df_test_metrics = load_artifact_df("results/metrics/test_metrics.csv")
    df_cv_metrics = load_artifact_df("results/metrics/cv_metrics.csv")
    df_predictions = load_artifact_df("results/predictions/test_set_predictions.csv")

    # 1. Tabel Metrik Evaluasi Test Set
    st.markdown("### 📋 1. Metrik Akurasi pada Test Set (300 Sampel Independen)")
    st.caption("Sumber artefak: `results/metrics/test_metrics.csv`")

    if df_test_metrics is not None:
        st.dataframe(df_test_metrics, use_container_width=True, hide_index=True)
    else:
        st.warning("Artefak `results/metrics/test_metrics.csv` tidak ditemukan.")

    # 2. Tabel 5-Fold Cross Validation
    st.markdown("### 🔄 2. Stabilitas Model pada 5-Fold Cross Validation (1.200 Sampel Data Latih)")
    st.caption("Sumber artefak: `results/metrics/cv_metrics.csv`")

    if df_cv_metrics is not None:
        st.dataframe(df_cv_metrics, use_container_width=True, hide_index=True)
    else:
        st.warning("Artefak `results/metrics/cv_metrics.csv` tidak ditemukan.")

    st.markdown("---")

    # Target Selector for Interactive Visualizations
    st.markdown("### 🎯 3. Visualisasi Evaluasi Model Interaktif")
    selected_target = st.radio(
        "Pilih Target untuk Dianalisis Secara Grafis:",
        ["Traffic Delay (detik/smp)", "Queue Length (meter)"],
        horizontal=True,
    )
    is_delay = "Delay" in selected_target

    if df_predictions is None or df_predictions.empty:
        st.warning(
            "Artefak `results/predictions/test_set_predictions.csv` tidak ditemukan. "
            "Visualisasi interaktif scatter plot dan residual tidak dapat ditampilkan.",
            icon="⚠️",
        )
        return

    # Compute residuals cleanly using standard mathematical definition
    res_data = compute_model_residuals(df_predictions, target="Delay" if is_delay else "Queue_Length")

    col_actual = res_data["col_actual"]
    col_rf = res_data["col_rf"]
    col_xgb = res_data["col_xgb"]
    unit_str = res_data["unit"]
    target_name = res_data["target_name"]
    rf_residuals = res_data["rf_residuals"]
    xgb_residuals = res_data["xgb_residuals"]
    df_res_plot = res_data["df_res_plot"]

    # Target Summary KPI Cards
    if df_test_metrics is not None and not df_test_metrics.empty:
        tgt_filter = "Delay" if is_delay else "Queue_Length"
        rows_tgt = df_test_metrics[df_test_metrics["Target"] == tgt_filter]

        if len(rows_tgt) >= 2:
            row_rf = rows_tgt[rows_tgt["Model"] == "Random Forest"].iloc[0] if "Random Forest" in rows_tgt["Model"].values else None
            row_xgb = rows_tgt[rows_tgt["Model"] == "XGBoost"].iloc[0] if "XGBoost" in rows_tgt["Model"].values else None

            if row_rf is not None and row_xgb is not None:
                col_k1, col_k2, col_k3, col_k4 = st.columns(4)
                with col_k1:
                    render_kpi_card(
                        label=f"RF RMSE ({target_name})",
                        value=f"{float(row_rf['RMSE']):.4f}",
                        unit=unit_str,
                        caption=f"R² Score: {float(row_rf['R2']):.4f}",
                        border_accent=COLOR_BLUE_PRIMARY,
                    )
                with col_k2:
                    render_kpi_card(
                        label=f"XGB RMSE ({target_name})",
                        value=f"{float(row_xgb['RMSE']):.4f}",
                        unit=unit_str,
                        caption=f"R² Score: {float(row_xgb['R2']):.4f}",
                        border_accent=COLOR_TEAL,
                    )
                with col_k3:
                    render_kpi_card(
                        label=f"RF MAE ({target_name})",
                        value=f"{float(row_rf['MAE']):.4f}",
                        unit=unit_str,
                        caption="Rata-rata galat absolut",
                        border_accent=COLOR_BLUE_PRIMARY,
                    )
                with col_k4:
                    render_kpi_card(
                        label=f"XGB MAE ({target_name})",
                        value=f"{float(row_xgb['MAE']):.4f}",
                        unit=unit_str,
                        caption="Rata-rata galat absolut",
                        border_accent=COLOR_TEAL,
                    )
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    tab_scatter, tab_residual = st.tabs(["A. Scatter Plot (Actual vs Predicted)", "B. Residual Error Plot"])

    # Tab A: Actual vs Predicted Scatter Plot
    with tab_scatter:
        st.markdown(f"#### Scatter Plot Nilai Aktual vs Prediksi: {target_name}")
        st.caption("Garis putus-putus abu-abu melambangkan prediksi ideal sempurna (y = x).")

        fig_scatter = go.Figure()

        # Ideal 1:1 reference line
        min_val = min(df_predictions[col_actual].min(), df_predictions[col_rf].min(), df_predictions[col_xgb].min())
        max_val = max(df_predictions[col_actual].max(), df_predictions[col_rf].max(), df_predictions[col_xgb].max())
        padding = (max_val - min_val) * 0.05
        line_min = max(0, min_val - padding)
        line_max = max_val + padding

        fig_scatter.add_trace(
            go.Scatter(
                x=[line_min, line_max],
                y=[line_min, line_max],
                mode="lines",
                name="Ideal (y = x)",
                line=dict(color=COLOR_BASELINE, dash="dash", width=2),
                hoverinfo="skip",
            )
        )

        # Random Forest Points
        fig_scatter.add_trace(
            go.Scatter(
                x=df_predictions[col_actual],
                y=df_predictions[col_rf],
                mode="markers",
                name="Random Forest",
                marker=dict(color=COLOR_BLUE_PRIMARY, size=6, opacity=0.7),
                hovertemplate="Aktual: %{x:.2f}<br>Prediksi RF: %{y:.2f}<extra></extra>",
            )
        )

        # XGBoost Points
        fig_scatter.add_trace(
            go.Scatter(
                x=df_predictions[col_actual],
                y=df_predictions[col_xgb],
                mode="markers",
                name="XGBoost",
                marker=dict(color=COLOR_TEAL, size=6, opacity=0.7),
                hovertemplate="Aktual: %{x:.2f}<br>Prediksi XGB: %{y:.2f}<extra></extra>",
            )
        )

        fig_scatter = apply_plotly_theme(
            fig_scatter,
            title=f"Actual vs Predicted: {target_name}",
            xaxis_title=f"Nilai Aktual ({unit_str})",
            yaxis_title=f"Nilai Prediksi ({unit_str})",
            height=460,
        )
        try:
            st.plotly_chart(fig_scatter, use_container_width=True, key=f"eval_scatter_{target_name}")
        except Exception as chart_err:
            st.warning(f"Gagal merender scatter plot evaluasi: {chart_err}")

    # Tab B: Residual Error Plot
    with tab_residual:
        st.markdown(f"#### Analisis Galat Residual: {target_name}")
        st.caption("Penyelarasan standar statistik regresi: **Residual = Aktual − Prediksi** ($e_i = y_i - \\hat{y}_i$).")

        # Academic interpretation banner
        st.markdown(
            f"""
            <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 0.85rem; color: #334155; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                <b style="color:{COLOR_NAVY};">Kaidah Standar Interpretasi Residual (e = y − ŷ):</b><br>
                - <b>Residual Positif (e > 0)</b>: Nilai aktual lebih tinggi daripada prediksi (<i>Model Underestimation</i>).<br>
                - <b>Residual Negatif (e < 0)</b>: Nilai aktual lebih rendah daripada prediksi (<i>Model Overestimation</i>).<br>
                - <b>Residual Nol (e = 0)</b>: Estimasi model tepat sempurna dengan nilai aktual lapangan (<i>Perfect Prediction</i>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_res = px.scatter(
            df_res_plot,
            x="Actual",
            y="Residual",
            color="Model",
            color_discrete_map={"Random Forest": COLOR_BLUE_PRIMARY, "XGBoost": COLOR_TEAL},
            opacity=0.7,
            title=f"Sebaran Galat Residual terhadap Nilai Aktual ({target_name})",
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color=COLOR_DANGER, annotation_text="Zero Residual Line (e = 0)")
        fig_res = apply_plotly_theme(
            fig_res,
            title=f"Sebaran Galat Residual: {target_name}",
            xaxis_title=f"Nilai Aktual ({unit_str})",
            yaxis_title=f"Galat Residual: Aktual − Prediksi ({unit_str})",
            height=440,
        )
        try:
            st.plotly_chart(fig_res, use_container_width=True, key=f"eval_residual_{target_name}")
        except Exception as chart_err:
            st.warning(f"Gagal merender scatter plot residual: {chart_err}")

        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-top: 3px solid {COLOR_BLUE_PRIMARY}; padding: 14px 16px; border-radius: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                    <div style="font-size:0.88rem; font-weight:700; color:{COLOR_NAVY}; margin-bottom:6px;">🌲 Statistik Residual Random Forest ({target_name})</div>
                    <div style="font-size:0.82rem; color:#475569; line-height:1.5;">
                        - Rata-rata Galat (Bias): <b>{rf_residuals.mean():+.3f} {unit_str}</b><br>
                        - Standar Deviasi Galat: <b>{rf_residuals.std():.3f} {unit_str}</b><br>
                        - Galat Minimum: <b>{rf_residuals.min():+.3f} {unit_str}</b><br>
                        - Galat Maksimum: <b>{rf_residuals.max():+.3f} {unit_str}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_stat2:
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-top: 3px solid {COLOR_TEAL}; padding: 14px 16px; border-radius: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                    <div style="font-size:0.88rem; font-weight:700; color:{COLOR_NAVY}; margin-bottom:6px;">⚡ Statistik Residual XGBoost ({target_name})</div>
                    <div style="font-size:0.82rem; color:#475569; line-height:1.5;">
                        - Rata-rata Galat (Bias): <b>{xgb_residuals.mean():+.3f} {unit_str}</b><br>
                        - Standar Deviasi Galat: <b>{xgb_residuals.std():.3f} {unit_str}</b><br>
                        - Galat Minimum: <b>{xgb_residuals.min():+.3f} {unit_str}</b><br>
                        - Galat Maksimum: <b>{xgb_residuals.max():+.3f} {unit_str}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
