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
        title="Penyetelan Hyperparameter (Hyperparameter Tuning)",
        description="Hasil eksperimen penyetelan hiperparameter sistematis (v1.4.0) via 5-Fold Cross Validation yang dieksekusi strictly pada data latih 80% (tanpa data leakage).",
        badges=[
            ("5-Fold CV Tuning", BADGE_PRIMARY),
            ("Baseline Protected", BADGE_SUCCESS),
            ("4 Skenario", BADGE_NAVY),
        ],
    )

    render_disclaimer_banner()

    callout_html = textwrap.dedent("""
        <div class="traffic-callout-info">
            <b>Prinsip Bebas Retraining:</b> Halaman ini menyajikan pembacaan artefak resmi yang dihasilkan dari eksperimen tuning v1.4.0.
            Sistem tidak melakukan komputasi atau retraining otomatis saat dashboard dibuka.
        </div>
    """).strip()
    st.markdown(callout_html, unsafe_allow_html=True)

    df_hp = load_artifact_df("results/optimization/hyperparameter/evaluation_comparison.csv")

    if df_hp is None or df_hp.empty:
        st.warning("Artefak `results/optimization/hyperparameter/evaluation_comparison.csv` tidak ditemukan.")
        return

    # 1. Tabel Komparasi Lengkap 4 Kombinasi
    st.markdown("### 📋 1. Tabel Komparasi Empiris 4 Kombinasi Model-Target")
    st.caption("Sumber artefak: `results/optimization/hyperparameter/evaluation_comparison.csv`")
    st.dataframe(df_hp, use_container_width=True, hide_index=True)

    st.markdown("---")

    # 2. Visualisasi Delta Perbaikan RMSE
    st.markdown("### 📊 2. Visualisasi Persentase Perubahan RMSE (% Delta Improvement)")
    st.caption("Nilai positif melambangkan perbaikan (penurunan galat RMSE pada test set), nilai negatif melambangkan regresi.")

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
        title="Persentase Perubahan RMSE pada Held-Out Test Set (Baseline vs Tuned)",
        xaxis_title="Kombinasi Model — Target",
        yaxis_title="Delta Perbaikan RMSE (%)",
        height=380,
    )
    try:
        st.plotly_chart(fig_delta, use_container_width=True, key="hyperparameter_delta_barchart")
    except Exception as chart_err:
        st.warning(f"Gagal merender grafik perbaikan hyperparameter: {chart_err}")

    st.markdown("---")

    # 3. Analisis Ilmiah Kasus Regresi Random Forest Queue Length
    st.markdown("### 🔬 3. Transparansi Kasus Regresi Random Forest Queue Length")
    col_reg1, col_reg2 = st.columns([3, 2])

    with col_reg1:
        st.markdown(
            """
            Pada kombinasi **Random Forest — Queue Length**, model hasil optimasi mengalami peningkatan galat pada test set:
            - **Baseline Test RMSE**: `28.7191` meter ($R^2 = 0.9822$).
            - **Optimized Test RMSE**: `29.9086` meter ($R^2 = 0.9807$) $\to$ **Regresi -4.14%**.

            **Mengapa Hal Ini Terjadi Secara Ilmiah?**
            1. **Pencegahan Data Leakage Mutlak**: Penyetelan parameter dilakukan murni berdasarkan rata-rata validasi silang pada data latih 80% (1.200 sampel).
            2. **Performa Training Folds**: Pada lipatan validasi silang latih, model optimized menghasilkan rata-rata CV RMSE yang lebih baik (`37.5806` vs `37.8143`).
            3. **Sampling Variance**: Karena 300 data uji independen sama sekali tidak dilihat oleh algoritma pemilihan parameter, variasi sampling acak minor pada held-out test set dapat menghasilkan deviasi kecil.
            """
        )
    with col_reg2:
        st.markdown(
            f"""
            <div style="background-color: #FFFFFF; border: 1px solid {COLOR_BORDER}; border-top: 3px solid {COLOR_DANGER}; border-radius: 8px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
                <div style="font-size:0.95rem; font-weight:700; color:{COLOR_NAVY}; margin-bottom:8px;">🛡️ Kebijakan Sistem Proyek</div>
                <div style="font-size:0.85rem; color:#475569; line-height:1.5;">
                    Sistem <b>tidak mengasumsikan model optimized selalu lebih baik</b>.<br><br>
                    Untuk Random Forest Queue Length, sistem secara otomatis <b>mempertahankan model baseline sebagai default inference</b>, sementara model optimized tetap disimpan sebagai artefak riset terpisah.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 4. Inspeksi Hyperparameter Terbaik Terpilih
    st.markdown("### ⚙️ 4. Inspeksi Konfigurasi Hyperparameter Terbaik Terpilih")
    combo_series = get_hyperparameter_combos(df_hp)
    selected_combo = st.selectbox(
        "Pilih Kombinasi Model & Target untuk Melihat Rincian Hyperparameter:",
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
            delta=f"{delta_pct}%",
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

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.expander("🔍 Lihat Struktur Kamus Hyperparameter Optimal (JSON)"):
        st.json(best_params_dict)
