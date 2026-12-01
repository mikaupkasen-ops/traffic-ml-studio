"""Model Evaluation View for Traffic ML Studio (Menu 5).

Strictly separates:
1. Built-in Synthetic Model Evaluation (300-sample independent test set & 5-Fold CV from official artifacts)
2. Active User Session Dataset Evaluation (Scenario A training results from UserSessionWorkspace)
"""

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
    COLOR_BASELINE,
    COLOR_BLUE_PRIMARY,
    COLOR_BORDER,
    COLOR_DANGER,
    COLOR_NAVY,
    COLOR_SUCCESS,
    COLOR_TEAL,
    apply_plotly_theme,
    get_user_session_workspace,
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


def _render_synthetic_evaluation_tab():
    """Render built-in synthetic model evaluation strictly from official research artifacts."""
    st.info(
        "🔬 **Sumber Evaluasi: Model Bawaan Sintetis (`dataset/dummy_traffic.csv`)** — "
        "300 sampel uji independen (split 80:20) dan 5-Fold Cross Validation (1.200 sampel latih). "
        "Terpisah sepenuhnya dari hasil evaluasi dataset pengguna."
    )

    df_test_metrics = load_artifact_df("results/metrics/test_metrics.csv")
    df_cv_metrics = load_artifact_df("results/metrics/cv_metrics.csv")
    df_predictions = load_artifact_df("results/predictions/test_set_predictions.csv")

    # 1. Tabel Metrik Evaluasi Test Set
    st.markdown("### 📋 1. Metrik Akurasi pada Test Set Sintetis (300 Sampel Independen)")
    st.caption("Sumber artefak: `results/metrics/test_metrics.csv`")

    if df_test_metrics is not None:
        st.dataframe(df_test_metrics, use_container_width=True, hide_index=True)
    else:
        st.warning("Artefak `results/metrics/test_metrics.csv` tidak ditemukan.")

    # 2. Tabel 5-Fold Cross Validation
    st.markdown("### 🔄 2. Stabilitas Model pada 5-Fold Cross Validation (1.200 Sampel Data Latih Sintetis)")
    st.caption("Sumber artefak: `results/metrics/cv_metrics.csv`")

    if df_cv_metrics is not None:
        st.dataframe(df_cv_metrics, use_container_width=True, hide_index=True)
    else:
        st.warning("Artefak `results/metrics/cv_metrics.csv` tidak ditemukan.")

    st.markdown("---")

    # Target Selector for Interactive Visualizations
    st.markdown("### 🎯 3. Visualisasi Evaluasi Model Bawaan Interaktif")
    selected_target = st.radio(
        "Pilih Target untuk Dianalisis Secara Grafis:",
        ["Traffic Delay (detik/smp)", "Queue Length (meter)"],
        horizontal=True,
        key="eval_synth_target_radio",
    )
    is_delay = "Delay" in selected_target

    if df_predictions is None or df_predictions.empty:
        st.warning(
            "Artefak `results/predictions/test_set_predictions.csv` tidak ditemukan. "
            "Visualisasi interaktif scatter plot dan residual tidak dapat ditampilkan.",
            icon="⚠️",
        )
        return

    res_data = compute_model_residuals(df_predictions, target="Delay" if is_delay else "Queue_Length")

    col_actual = res_data["col_actual"]
    col_rf = res_data["col_rf"]
    col_xgb = res_data["col_xgb"]
    unit_str = res_data["unit"]
    target_name = res_data["target_name"]
    rf_residuals = res_data["rf_residuals"]
    xgb_residuals = res_data["xgb_residuals"]
    df_res_plot = res_data["df_res_plot"]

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

    with tab_scatter:
        st.markdown(f"#### Scatter Plot Nilai Aktual vs Prediksi: {target_name}")
        st.caption("Garis putus-putus abu-abu melambangkan prediksi ideal sempurna (y = x).")

        fig_scatter = go.Figure()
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
            title=f"Actual vs Predicted (Sintetis): {target_name}",
            xaxis_title=f"Nilai Aktual ({unit_str})",
            yaxis_title=f"Nilai Prediksi ({unit_str})",
            height=460,
        )
        try:
            st.plotly_chart(fig_scatter, use_container_width=True, key=f"eval_scatter_{target_name}")
        except Exception as chart_err:
            st.warning(f"Gagal merender scatter plot evaluasi: {chart_err}")

    with tab_residual:
        st.markdown(f"#### Analisis Galat Residual: {target_name}")
        st.caption("Penyelarasan standar statistik regresi: **Residual = Aktual − Prediksi** ($e_i = y_i - \\hat{y}_i$).")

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
            title=f"Sebaran Galat Residual (Sintetis): {target_name}",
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


def _render_user_session_evaluation_tab():
    """Render isolated User Dataset Scenario A evaluation strictly from UserSessionWorkspace."""
    workspace = get_user_session_workspace()

    if workspace.training_result is None:
        if workspace.active_analysis is not None and workspace.active_analysis.scenario == "B_INFERENCE_ONLY":
            st.info(
                f"ℹ️ **Evaluasi Akurasi Tidak Tersedia untuk `{workspace.active_dataset_name}` (Skenario B — Tanpa Target Aktual).**\n\n"
                "Dataset aktif pada sesi Anda tidak memiliki kolom target aktual (`Delay` atau `Queue_Length`), "
                "sehingga metrik evaluasi (MAE, MSE, RMSE, R²) tidak dapat dihitung. "
                "Sistem tidak menampilkan skor sintetis atau angka palsu untuk dataset tanpa label."
            )
        else:
            st.info(
                "📂 **Belum Ada Hasil Training Dataset Pengguna pada Sesi Aktif Ini.**\n\n"
                "Untuk melihat evaluasi Random Forest vs XGBoost pada dataset Anda sendiri:\n"
                "1. Unggah dataset berlabel (memiliki `Delay` dan/atau `Queue_Length`) melalui **Menu 2 (Penjelajah Kumpulan Data)**.\n"
                "2. Buka **Menu 9 (Prediksi Batch & Riwayat)** lalu klik **Latih & Evaluasi Random Forest vs XGBoost (Sesi Ini)**.\n"
                "3. Kembali ke tab ini untuk meninjau tabel evaluasi per target, ringkasan perbandingan, dan grafik Actual vs Predicted."
            )
        return

    tr = workspace.training_result
    st.success(
        f"📂 **Sumber Evaluasi: Dataset Pengguna Sesi Aktif (`{workspace.session_id}`)** — "
        f"File: **`{tr.dataset_name}`** • Dilatih pada: `{tr.trained_at}` • "
        "Terpisah sepenuhnya dari hasil evaluasi Model Bawaan Sintetis."
    )

    for w in tr.warnings:
        st.warning(w)

    # Ringkasan Metadata Training Pengguna
    col_u1, col_u2, col_u3, col_u4 = st.columns(4)
    with col_u1:
        render_kpi_card(
            label="Dataset Pengguna",
            value=f"{tr.n_train + tr.n_test:,}",
            unit="baris",
            caption=f"{tr.dataset_name}",
            border_accent=COLOR_NAVY,
        )
    with col_u2:
        render_kpi_card(
            label="Train / Test Split",
            value=f"{tr.n_train} / {tr.n_test}",
            unit="sampel",
            caption=f"Mode: {tr.split_mode} ({int(round(tr.test_size * 100))}% test)",
            border_accent=COLOR_BLUE_PRIMARY,
        )
    with col_u3:
        render_kpi_card(
            label="Target Dievaluasi",
            value=f"{len(tr.target_names)}",
            unit="target",
            caption=", ".join(tr.target_names),
            border_accent=COLOR_TEAL,
        )
    with col_u4:
        render_kpi_card(
            label="Status Evaluasi",
            value="Valid",
            unit="",
            caption=f"Terlatih: {tr.trained_at}",
            border_accent=COLOR_SUCCESS,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Tabel Metrik Evaluasi Per Target (RF & XGB pada Test Set Sama)
    st.markdown("### 📋 1. Tabel Evaluasi Random Forest vs XGBoost (Dataset Pengguna)")
    st.caption(
        "Kedua algoritma dilatih pada data latih yang sama dan dievaluasi pada data uji identik menggunakan split anti-leakage. "
        "Nilai `R²` ditampilkan sebagai `Tidak tersedia` jika varians target pada test set sama dengan nol atau jumlah sampel uji terlalu kecil."
    )

    eval_display = tr.evaluation_df.copy()
    for num_col in ("MAE", "MSE", "RMSE"):
        if num_col in eval_display.columns:
            eval_display[num_col] = eval_display[num_col].apply(lambda v: f"{float(v):.4f}" if pd.notna(v) else "-")
    eval_display["R2"] = eval_display["R2"].apply(lambda v: f"{float(v):.4f}" if pd.notna(v) else "Tidak tersedia")
    eval_display["CV_RMSE_Mean"] = eval_display["CV_RMSE_Mean"].apply(lambda v: f"{float(v):.4f}" if pd.notna(v) else "-")
    eval_display["CV_RMSE_Std"] = eval_display["CV_RMSE_Std"].apply(lambda v: f"{float(v):.4f}" if pd.notna(v) else "-")
    st.dataframe(eval_display, use_container_width=True, hide_index=True)

    # Ringkasan Perbandingan Per Target (Jujur & Tidak Menggeneralisasi Pemenang Tunggal)
    st.markdown("### ⚖️ 2. Ringkasan Perbandingan Per Target")
    for tgt, summ in tr.target_summaries.items():
        st.info(f"**Target `{tgt}`:** {summ['explanation']}")

    st.markdown("---")

    # Visualisasi Actual vs Predicted & Residual untuk Dataset Pengguna
    st.markdown("### 🎯 3. Visualisasi Actual vs Predicted & Residual (Test Set Pengguna)")
    selected_user_target = st.radio(
        "Pilih Target Dataset Pengguna:",
        tr.target_names,
        horizontal=True,
        key="eval_user_target_radio",
    )

    df_pred = tr.test_predictions_df
    col_actual = f"Actual_{selected_user_target}"
    col_rf = f"Predicted_{selected_user_target}_RF"
    col_xgb = f"Predicted_{selected_user_target}_XGB"
    unit_str = "detik/smp" if "delay" in selected_user_target.lower() else "meter"

    if all(c in df_pred.columns for c in (col_actual, col_rf, col_xgb)):
        tab_u_scatter, tab_u_res = st.tabs(["A. Actual vs Predicted (Pengguna)", "B. Residual Error (Pengguna)"])

        with tab_u_scatter:
            fig_u_scatter = go.Figure()
            min_v = float(min(df_pred[col_actual].min(), df_pred[col_rf].min(), df_pred[col_xgb].min()))
            max_v = float(max(df_pred[col_actual].max(), df_pred[col_rf].max(), df_pred[col_xgb].max()))
            pad = max((max_v - min_v) * 0.05, 1.0)
            fig_u_scatter.add_trace(
                go.Scatter(
                    x=[max(0.0, min_v - pad), max_v + pad],
                    y=[max(0.0, min_v - pad), max_v + pad],
                    mode="lines",
                    name="Ideal (y = x)",
                    line=dict(color=COLOR_BASELINE, dash="dash", width=2),
                    hoverinfo="skip",
                )
            )
            fig_u_scatter.add_trace(
                go.Scatter(
                    x=df_pred[col_actual],
                    y=df_pred[col_rf],
                    mode="markers",
                    name="Random Forest (Sesi)",
                    marker=dict(color=COLOR_BLUE_PRIMARY, size=7, opacity=0.8),
                    hovertemplate="Aktual: %{x:.2f}<br>Prediksi RF: %{y:.2f}<extra></extra>",
                )
            )
            fig_u_scatter.add_trace(
                go.Scatter(
                    x=df_pred[col_actual],
                    y=df_pred[col_xgb],
                    mode="markers",
                    name="XGBoost (Sesi)",
                    marker=dict(color=COLOR_TEAL, size=7, opacity=0.8),
                    hovertemplate="Aktual: %{x:.2f}<br>Prediksi XGB: %{y:.2f}<extra></extra>",
                )
            )
            fig_u_scatter = apply_plotly_theme(
                fig_u_scatter,
                title=f"Actual vs Predicted ({tr.dataset_name}): {selected_user_target}",
                xaxis_title=f"Nilai Aktual ({unit_str})",
                yaxis_title=f"Nilai Prediksi ({unit_str})",
                height=440,
            )
            st.plotly_chart(fig_u_scatter, use_container_width=True, key=f"eval_user_scatter_{selected_user_target}")

        with tab_u_res:
            rf_res = df_pred[col_actual] - df_pred[col_rf]
            xgb_res = df_pred[col_actual] - df_pred[col_xgb]
            df_u_res = pd.DataFrame({
                "Actual": np.tile(df_pred[col_actual].values, 2),
                "Residual": np.concatenate([rf_res.values, xgb_res.values]),
                "Model": ["Random Forest"] * len(df_pred) + ["XGBoost"] * len(df_pred),
            })
            fig_u_res = px.scatter(
                df_u_res,
                x="Actual",
                y="Residual",
                color="Model",
                color_discrete_map={"Random Forest": COLOR_BLUE_PRIMARY, "XGBoost": COLOR_TEAL},
                opacity=0.8,
            )
            fig_u_res.add_hline(y=0, line_dash="dash", line_color=COLOR_DANGER, annotation_text="e = 0")
            fig_u_res = apply_plotly_theme(
                fig_u_res,
                title=f"Galat Residual e = y − ŷ ({tr.dataset_name}): {selected_user_target}",
                xaxis_title=f"Nilai Aktual ({unit_str})",
                yaxis_title=f"Residual ({unit_str})",
                height=420,
            )
            st.plotly_chart(fig_u_res, use_container_width=True, key=f"eval_user_residual_{selected_user_target}")
    else:
        st.info("Kolom prediksi test set tidak lengkap untuk divisualisasikan.")


def render_model_evaluation_page():
    """Render the comprehensive Model Evaluation page with strict Synthetic vs User Session separation."""
    render_page_header(
        category="PREDIKSI & EVALUASI",
        menu_number=5,
        title="Evaluasi Model (Model Evaluation & Metrics)",
        description="Analisis metrik evaluasi secara terpisah antara Model Bawaan Sintetis (300 sampel uji & 5-Fold CV) dan Model Terlatih Dataset Pengguna pada sesi aktif.",
        badges=[
            ("Sintetis vs Pengguna Terpisah", BADGE_NAVY),
            ("5-Fold CV", BADGE_INFO),
            ("Residual e = y - ŷ", BADGE_PRIMARY),
        ],
    )

    render_disclaimer_banner()

    workspace = get_user_session_workspace()
    user_tab_label = (
        f"📂 Evaluasi Dataset Pengguna ({workspace.training_result.dataset_name})"
        if workspace.training_result is not None
        else "📂 Evaluasi Dataset Pengguna (Sesi Aktif)"
    )

    tab_synth, tab_user = st.tabs([
        "🔬 Evaluasi Model Bawaan (Data Sintetis)",
        user_tab_label,
    ])

    with tab_synth:
        _render_synthetic_evaluation_tab()

    with tab_user:
        _render_user_session_evaluation_tab()
