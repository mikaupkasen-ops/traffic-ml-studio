"""Dataset Explorer View for Traffic ML Studio (Menu 2)."""

import textwrap
from pathlib import Path
import io
import pandas as pd
import plotly.express as px
import streamlit as st

from dataset.schema_mapper import generate_compatibility_report
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_SLATE,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_TEAL,
    COLOR_SUCCESS,
    MAX_UPLOAD_SIZE_MB,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
    validate_and_load_uploaded_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render_dataset_explorer_page():
    """Render the full Dataset Explorer view."""
    render_page_header(
        category="DASHBOARD",
        menu_number=2,
        title="Penjelajah Kumpulan Data (Dataset Explorer)",
        description="Eksplorasi struktur data, audit kualitas integritas, sebaran statistik fitur secara interaktif, dan validasi skema 8 fitur fisik.",
        badges=[
            ("8 Fitur Fisik", BADGE_NAVY),
            ("Audit Kualitas", BADGE_INFO),
            ("Sintetis Webster", BADGE_SLATE),
        ],
    )

    callout_html = textwrap.dedent("""
        <div class="traffic-callout-info">
            <b>Jaminan Keamanan Eksekusi:</b> Membuka atau mengunggah dataset pada modul ini murni untuk inspeksi dan eksplorasi analitis.
            Sistem tidak melakukan retraining model atau modifikasi artefak tersimpan di disk.
        </div>
    """).strip()
    st.markdown(callout_html, unsafe_allow_html=True)

    # 1. Pilihan Sumber Data
    st.markdown("### 📂 1. Pilih Sumber Data")
    source_mode = st.radio(
        "Sumber Data:",
        ["Dataset Bawaan Proyek", "Unggah Dataset Eksternal (CSV / Excel)"],
        horizontal=True,
    )

    df_current = None
    data_source_label = "unknown"
    dataset_name = ""

    if source_mode == "Dataset Bawaan Proyek":
        builtin_options = {
            "dataset/dummy_traffic.csv (Dataset Sintetis Utama • 1.500 Baris)": "dataset/dummy_traffic.csv",
            "dataset/sample_intersection.csv (Konfigurasi Simpang Uji • 4 Pendekat)": "dataset/sample_intersection.csv",
        }
        selected_key = st.selectbox("Pilih File Dataset Bawaan:", list(builtin_options.keys()))
        rel_path = builtin_options[selected_key]
        full_path = PROJECT_ROOT / rel_path

        if full_path.exists():
            df_current = pd.read_csv(full_path)
            dataset_name = full_path.name
            data_source_label = "Sintetis (Simulasi Webster & Akcelik)" if "dummy" in dataset_name else "Konfigurasi Simpang (Sintetis)"
        else:
            st.error(f"Berkas `{rel_path}` tidak ditemukan pada direktori proyek.")

    else:
        uploaded_file = st.file_uploader(
            f"Unggah Berkas Dataset (.csv, .xlsx, .xls • Maks. {MAX_UPLOAD_SIZE_MB} MB):",
            type=["csv", "xlsx", "xls"],
            help="Mendukung CSV multi-encoding serta berkas Excel XLSX. Data diproses khusus dalam memori sesi Anda tanpa disimpan permanen di server.",
        )

        if uploaded_file is not None:
            dataset_name = uploaded_file.name
            df_loaded, load_err = validate_and_load_uploaded_dataframe(
                uploaded_file,
                allowed_extensions=(".csv", ".xlsx", ".xls"),
            )
            if load_err:
                st.error(load_err)
                return

            df_current = df_loaded
            data_source_label = "Eksternal (Unggahan Pengguna)"
            st.success(f"Berkas `{dataset_name}` berhasil dimuat! Dimensi: {len(df_current):,} baris × {len(df_current.columns)} kolom.")
        else:
            st.info("Silakan pilih berkas CSV atau Excel untuk memulai inspeksi.")
            return

    if df_current is None or df_current.empty:
        st.warning("Dataset kosong atau belum dipilih.")
        return

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 2. Ringkasan Dimensi & Sumber Data via KPI Cards
    st.markdown("### 📊 2. Ringkasan Dimensi & Profil Kualitas")
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

    with col_kpi1:
        render_kpi_card(
            label="Total Baris Data",
            value=f"{len(df_current):,}",
            unit="Sampel",
            caption=f"File: {dataset_name}",
            border_accent=COLOR_BLUE_PRIMARY,
        )
    with col_kpi2:
        render_kpi_card(
            label="Total Kolom",
            value=f"{len(df_current.columns)}",
            unit="Fitur",
            caption="Variabel input & target",
            border_accent=COLOR_NAVY,
        )
    with col_kpi3:
        nan_count = int(df_current.isna().sum().sum())
        render_kpi_card(
            label="Nilai Hilang (NaN)",
            value=f"{nan_count}",
            unit="Sel",
            caption="Integritas nilai kosong",
            delta="Bersih 100%" if nan_count == 0 else f"{nan_count} Missing",
            delta_type="success" if nan_count == 0 else "danger",
            border_accent=COLOR_SUCCESS if nan_count == 0 else COLOR_NAVY,
        )
    with col_kpi4:
        render_kpi_card(
            label="Kategori Sumber",
            value=data_source_label.split(" ")[0],
            unit="",
            caption=data_source_label,
            border_accent=COLOR_TEAL,
        )

    st.markdown("---")

    # 3. Pratinjau Data
    st.markdown("### 👁️ 3. Pratinjau Tabel Data (Data Preview)")
    num_rows_display = st.slider("Jumlah Baris Ditampilkan:", min_value=5, max_value=min(100, len(df_current)), value=min(10, len(df_current)), step=5)
    st.dataframe(df_current.head(num_rows_display), use_container_width=True)

    st.markdown("---")

    # 4. Profil Integritas & Nilai Hilang
    st.markdown("### 🩺 4. Profil Kualitas & Integritas Data")
    tab_missing, tab_stats = st.tabs(["A. Missing Values & Tipe Data", "B. Statistik Deskriptif"])

    with tab_missing:
        missing_counts = df_current.isna().sum()
        missing_pct = (missing_counts / len(df_current)) * 100
        dtypes = df_current.dtypes

        df_quality = pd.DataFrame({
            "Kolom": df_current.columns,
            "Tipe Data": [str(t) for t in dtypes],
            "Jumlah Missing (NaN)": missing_counts.values,
            "Persentase Missing (%)": [round(p, 2) for p in missing_pct.values],
            "Jumlah Unik": [df_current[c].nunique() for c in df_current.columns],
        })
        st.dataframe(df_quality, use_container_width=True, hide_index=True)

        dup_rows = df_current.duplicated().sum()
        if dup_rows > 0:
            st.warning(f"Terdeteksi **{dup_rows} baris duplikat** di dalam dataset.")
        else:
            st.success("Tidak terdeteksi baris duplikat (Data unik 100%).")

    with tab_stats:
        numeric_df = df_current.select_dtypes(include=["number"])
        if not numeric_df.empty:
            st.dataframe(numeric_df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]], use_container_width=True)
        else:
            st.info("Tidak ditemukan kolom bertipe numerik untuk statistik deskriptif.")

    st.markdown("---")

    # 5. Visualisasi Distribusi Fitur Interaktif
    st.markdown("### 📈 5. Sebaran Distribusi Fitur (Visualisasi Interaktif Plotly)")
    numeric_cols = list(df_current.select_dtypes(include=["number"]).columns)

    if numeric_cols:
        col_sel_feat, col_bins = st.columns([2, 1])
        with col_sel_feat:
            selected_feature = st.selectbox("Pilih Fitur Numerik untuk Dianalisis:", numeric_cols)
        with col_bins:
            num_bins = st.slider("Jumlah Bins Histogram:", min_value=10, max_value=60, value=25, step=5)

        fig_dist = px.histogram(
            df_current,
            x=selected_feature,
            marginal="box",
            nbins=num_bins,
            color_discrete_sequence=[COLOR_BLUE_PRIMARY],
            opacity=0.85,
        )
        fig_dist = apply_plotly_theme(
            fig_dist,
            title=f"Distribusi Fitur: {selected_feature} ({dataset_name})",
            xaxis_title=selected_feature,
            yaxis_title="Frekuensi",
            height=380,
            show_legend=False,
        )
        fig_dist.update_layout(bargap=0.04)

        try:
            st.plotly_chart(fig_dist, use_container_width=True, key=f"dataset_dist_chart_{selected_feature}")
        except Exception as chart_err:
            st.warning(f"Gagal merender grafik distribusi: {chart_err}")
    else:
        st.info("Tidak ada fitur numerik yang dapat divisualisasikan.")

    st.markdown("---")

    # 6. Audit Kompatibilitas Skema terhadap Standar Sistem
    st.markdown("### 📋 6. Pemeriksaan Kompatibilitas Skema Fitur")
    st.markdown(
        "Sistem Traffic ML membutuhkan **8 variabel input fisik** dan **2 variabel target prediksi**. "
        "Di bawah ini adalah hasil audit otomatis dari modul `schema_mapper.py`:"
    )

    compat_report = generate_compatibility_report(df_current, dataset_name=dataset_name)
    mapping_dict = compat_report.get("mapping", {})

    status_str = compat_report.get("status", "UNKNOWN")
    available_features = compat_report.get("available_features", [])
    missing_features = compat_report.get("missing_features", [])
    available_targets = compat_report.get("available_targets", [])
    missing_targets = compat_report.get("missing_targets", [])

    if status_str == "FULLY COMPATIBLE":
        st.success(f"**STATUS: {status_str}** — Dataset memenuhi seluruh 8 fitur input standar dan 2 target prediksi.")
    elif status_str == "PARTIALLY COMPATIBLE":
        st.warning(f"**STATUS: {status_str}** — Dataset dapat digunakan untuk inferensi parsial atau membutuhkan pemetaan manual.")
    else:
        st.error(f"**STATUS: {status_str}** — Kolom wajib tidak lengkap untuk standar pemodelan.")

    col_map1, col_map2 = st.columns(2)
    with col_map1:
        st.markdown("**Status Fitur Input (Wajib 8):**")
        st.markdown(f"- ✅ **Cocok ({len(available_features)}/8)**: `{', '.join(available_features) if available_features else 'Tidak ada'}`")
        if missing_features:
            st.markdown(f"- ❌ **Belum Ditemukan ({len(missing_features)})**: `{', '.join(missing_features)}`")

    with col_map2:
        st.markdown("**Status Target Prediksi (Wajib 2):**")
        st.markdown(f"- ✅ **Cocok ({len(available_targets)}/2)**: `{', '.join(available_targets) if available_targets else 'Tidak ada'}`")
        if missing_targets:
            st.markdown(f"- ❌ **Belum Ditemukan ({len(missing_targets)})**: `{', '.join(missing_targets)}`")

    with st.expander("🔍 Lihat Rincian Pemetaan Kolom Sumber ke Standar"):
        mapping_table = []
        for std_col, raw_col in mapping_dict.items():
            mapping_table.append({
                "Nama Standar Sistem": std_col,
                "Kolom Terdeteksi di File": raw_col if raw_col else "(Belum Terpetakan)",
                "Status": "✅ Cocok" if raw_col else "❌ Hilang",
            })
        st.dataframe(pd.DataFrame(mapping_table), use_container_width=True, hide_index=True)

