"""Hyperparameter Optimization Explorer View for Traffic ML Studio (Menu 6)."""

import ast
import textwrap
from pathlib import Path
import json
from typing import Any, Dict
import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import (
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_TEAL,
    COLOR_BORDER,
    COLOR_DANGER,
    COLOR_SUCCESS,
    apply_plotly_theme,
    load_artifact_df,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def prepare_delta_plot_data(df_hp: pd.DataFrame) -> pd.DataFrame:
    """Prepare DataFrame for the RMSE delta improvement bar chart with safe column fallbacks."""
    plot_items = []
    for _, row in df_hp.iterrows():
        # Fallback between 'Model' (standard in CSV) and 'Algorithm' (legacy)
        model_name = row.get("Model", row.get("Algorithm", "-"))
        target_name = row.get("Target", "-")
        label = f"{model_name} — {target_name}"

        # Fallback between 'RMSE_Improvement_Pct' (standard in CSV) and 'RMSE_Delta_Pct' (legacy)
        delta_raw = row.get("RMSE_Improvement_Pct", row.get("RMSE_Delta_Pct", 0.0))
        if isinstance(delta_raw, str):
            clean_str = delta_raw.replace("%", "").replace("+", "").strip()
            try:
                delta_val = float(clean_str)
                if "-" in delta_raw and delta_val > 0:
                    delta_val = -delta_val
            except ValueError:
                delta_val = 0.0
        else:
            try:
                delta_val = float(delta_raw)
            except (ValueError, TypeError):
                delta_val = 0.0

        plot_items.append({
            "Kombinasi": label,
            "RMSE Delta (%)": delta_val,
            "Status": "Improved (+)" if delta_val >= 0 else "Regressed (-)",
            "Color": "#10b981" if delta_val >= 0 else "#ef4444",
        })

    return pd.DataFrame(plot_items)


def get_hyperparameter_combos(df_hp: pd.DataFrame) -> pd.Series:
    """Return series of combination labels (Model — Target) from evaluation comparison DataFrame."""
    return df_hp.apply(
        lambda r: f"{r.get('Model', r.get('Algorithm', '-'))} — {r.get('Target', '-')}",
        axis=1,
    )


def extract_best_parameters_dict(best_params_raw: Any) -> Dict[str, Any]:
    """Safely extract best parameters dictionary from string representation or dict object."""
    if isinstance(best_params_raw, dict):
        return best_params_raw
    if isinstance(best_params_raw, str):
        try:
            if best_params_raw.startswith("{"):
                try:
                    return json.loads(best_params_raw.replace("'", '"').replace("None", "null").replace("True", "true").replace("False", "false"))
                except Exception:
                    parsed = ast.literal_eval(best_params_raw)
                    return parsed if isinstance(parsed, dict) else {"Parameter": str(parsed)}
            return {"raw": best_params_raw}
        except Exception:
            return {"Parameter": str(best_params_raw)}
    return {"Parameter": str(best_params_raw)}


def render_hyperparameter_page():
    """Render the Hyperparameter Optimization exploration page."""
    render_page_header(
        category="OPTIMASI",
        menu_number=6,
        title="Penyetelan Hyperparameter",
        description="Hasil eksperimen penyetelan parameter (5-Fold CV) pada data latih 80% tanpa data leakage.",
        badges=[
            ("5-Fold CV Tuning", BADGE_PRIMARY),
            ("Baseline Protected", BADGE_SUCCESS),
            ("4 Skenario", BADGE_NAVY),
        ],
    )

    render_disclaimer_banner()

    df_hp = load_artifact_df("results/optimization/hyperparameter/evaluation_comparison.csv")

    if df_hp is None or df_hp.empty:
        st.warning("Artefak `results/optimization/hyperparameter/evaluation_comparison.csv` tidak ditemukan.")
        return

    tab_summary, tab_params = st.tabs(["📊 Ringkasan & Grafik", "⚙️ Inspeksi Parameter"])

    with tab_summary:
        st.caption("Membaca arsip resmi hasil penyetelan parameter tanpa menjalankan retraining ulang.")
        st.dataframe(df_hp, use_container_width=True, hide_index=True)

        df_plot_hp = prepare_delta_plot_data(df_hp)

        fig_delta = px.bar(
            df_plot_hp,
            x="Kombinasi",
            y="RMSE Delta (%)",
            color="Status",
            color_discrete_map={"Improved (+)": COLOR_BLUE_PRIMARY, "Regressed (-)": COLOR_DANGER},
            text="RMSE Delta (%)",
        )
        fig_delta.update_traces(texttemplate="%{text:+.2f}%", textposition="outside")
        fig_delta.add_hline(y=0, line_dash="solid", line_color=COLOR_BORDER)
        fig_delta = apply_plotly_theme(
            fig_delta,
            title="Perubahan RMSE Test Set (Baseline vs Tuned)",
            xaxis_title="Kombinasi Model — Target",
            yaxis_title="Delta Perbaikan RMSE (%)",
            height=360,
        )
        try:
            st.plotly_chart(fig_delta, use_container_width=True, key="hyperparameter_delta_barchart")
        except Exception as chart_err:
            st.warning(f"Gagal merender grafik perbaikan hyperparameter: {chart_err}")

        with st.expander("🔬 Penjelasan Kasus Regresi Random Forest — Queue Length", expanded=False):
            st.markdown(
                """
                Pada **Random Forest — Queue Length**, model hasil tuning mengalami sedikit peningkatan galat pada test set:
                - **Baseline Test RMSE**: `28.7191` meter (R² = `0.9822`)
                - **Optimized Test RMSE**: `29.9086` meter (R² = `0.9807`) → Regresi `-4.14%`

                **Penyebab Ilmiah & Kebijakan Sistem:**
                1. Penyetelan dilakukan murni pada 5-Fold CV data latih 80% tanpa mengintip data uji (bebas data leakage).
                2. Variasi sampling acak pada 300 data uji independen menyebabkan sedikit deviasi.
                3. Karena sistem tidak mengasumsikan model tuned selalu lebih baik, **model baseline tetap dipertahankan sebagai default** untuk Random Forest Queue Length.
                """
            )

    with tab_params:
        combo_series = get_hyperparameter_combos(df_hp)
        selected_combo = st.selectbox(
            "Pilih Kombinasi Model & Target:",
            combo_series,
        )

        matching_rows = df_hp[combo_series == selected_combo]
        if not matching_rows.empty:
            row_selected = matching_rows.iloc[0]
        else:
            row_selected = df_hp.iloc[0]

        best_params_raw = row_selected.get("Best_Parameters", "{}")
        best_params_dict = extract_best_parameters_dict(best_params_raw)

        base_rmse = row_selected.get("Baseline_RMSE", "-")
        opt_rmse = row_selected.get("Optimized_RMSE", "-")
        delta_pct = row_selected.get("RMSE_Improvement_Pct", row_selected.get("RMSE_Delta_Pct", "-"))
        delta_clean = f"{str(delta_pct).rstrip('%')}%"
        verdict = row_selected.get("Verdict", "-")

        col_k1, col_k2, col_k3 = st.columns(3)
        with col_k1:
            render_kpi_card(
                label="Baseline Test RMSE",
                value=f"{base_rmse}",
                caption="Sebelum penyetelan parameter",
                border_accent=COLOR_NAVY,
            )
        with col_k2:
            render_kpi_card(
                label="Optimized Test RMSE",
                value=f"{opt_rmse}",
                caption="Setelah penyetelan parameter",
                delta=delta_clean,
                delta_type="success" if "+" in str(delta_pct) else "danger",
                border_accent=COLOR_BLUE_PRIMARY,
            )
        with col_k3:
            render_kpi_card(
                label="Status Verifikasi",
                value=f"{verdict}",
                caption="Kebijakan model terpilih",
                border_accent=COLOR_SUCCESS if "DEPLOY" in str(verdict).upper() else COLOR_TEAL,
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        with st.expander("🔍 Lihat Konfigurasi Parameter Optimal (JSON)", expanded=True):
            st.json(best_params_dict)
