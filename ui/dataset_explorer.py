"""Dataset Explorer & Session Workspace Ingestion View for Traffic ML Studio (Menu 2)."""

from pathlib import Path
import textwrap
from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import streamlit as st

from dataset.schema_mapper import (
    STANDARD_FEATURE_COLUMNS,
    STANDARD_TARGET_COLUMNS,
)
from dataset.user_dataset_pipeline import UserDatasetPipeline
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SLATE,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_SUCCESS,
    COLOR_TEAL,
    MAX_UPLOAD_SIZE_MB,
    apply_plotly_theme,
    get_shared_prediction_engine,
    get_user_session_workspace,
    inspect_excel_sheets,
    render_kpi_card,
    render_page_header,
    reset_user_session_workspace,
    validate_and_load_uploaded_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNMAPPED_OPTION = "(Tidak dipetakan)"


def _format_scenario_badge(scenario: str) -> str:
    """Return human-readable label for Scenario A/B/C status."""
    return {
        "A_TRAINING_AND_EVALUATION": "SKENARIO A — Siap Training & Evaluasi (RF vs XGBoost)",
        "B_INFERENCE_ONLY": "SKENARIO B — Siap Dual Inference (Tanpa Target)",
        "C_INCOMPATIBLE_SCHEMA": "SKENARIO C — Skema Belum Kompatibel / Perlu Pemetaan",
    }.get(scenario, scenario)


def render_dataset_explorer_page():
    """Render Dataset Explorer, Interactive Column Mapping, Cleaning Preview, and Session Workspace Binding."""
    render_page_header(
        category="DASHBOARD",
        menu_number=2,
        title="Penjelajah Kumpulan Data (Dataset Explorer)",
        description="Unggah dataset sekali di sini untuk inspeksi kualitas, pemetaan kolom manual, audit pembersihan, dan pemakaian langsung lintas Menu 9, Menu 5, serta Menu 10.",
        badges=[
            ("8 Fitur Fisik", BADGE_NAVY),
            ("Pemetaan Manual", BADGE_PRIMARY),
            ("Workspace Sesi", BADGE_INFO),
            ("Audit Kualitas", BADGE_SLATE),
        ],
    )

    workspace = get_user_session_workspace()
    pipeline = UserDatasetPipeline(pretrained_engine=get_shared_prediction_engine())

    callout_html = textwrap.dedent("""
        <div class="traffic-callout-info">
            <b>Alur Unggah Satu Kali (Single-Upload Cross-Menu) & Isolasi Sesi:</b>
            Dataset yang Anda unggah dan petakan di Menu 2 disimpan secara aman hanya di memori sesi browser Anda
            (<code>UserSessionWorkspace</code>). Data mentah tetap utuh, model bawaan server tidak pernah ditimpa,
            dan dataset yang sama langsung tersedia di <b>Menu 9 (Prediksi Batch)</b>, <b>Menu 5 (Evaluasi Model)</b>,
            serta <b>Menu 10 (Laporan Ekspor)</b> tanpa perlu mengunggah ulang.
        </div>
    """).strip()
    st.markdown(callout_html, unsafe_allow_html=True)

    # Placeholder banner di bagian atas — diisi SETELAH Section 1 memuat unggahan baru
    # agar nama dataset aktif selalu akurat pada render pass yang sama.
    workspace_banner_slot = st.empty()

    # 1. Pilihan Sumber Data
    st.markdown("### 📂 1. Pilih atau Unggah Sumber Data")
    has_external_workspace = (
        workspace.active_raw_df is not None
        and "eksternal" in str(workspace.active_source_label).lower()
    )
    default_mode_idx = 1 if has_external_workspace else 0
    source_mode = st.radio(
        "Sumber Data:",
        ["Dataset Bawaan Proyek", "Unggah Dataset Eksternal (CSV / Excel)"],
        index=default_mode_idx,
        horizontal=True,
        key="menu2_source_mode",
    )

    df_current: Optional[pd.DataFrame] = None
    data_source_label = "unknown"
    dataset_name = ""
    is_workspace_synced = False

    if source_mode == "Dataset Bawaan Proyek":
        builtin_options = {
            "dataset/dummy_traffic.csv (Dataset Sintetis Utama • 1.500 Baris)": "dataset/dummy_traffic.csv",
            "dataset/sample_intersection.csv (Konfigurasi Simpang Uji • 4 Pendekat)": "dataset/sample_intersection.csv",
        }
        selected_key = st.selectbox("Pilih File Dataset Bawaan:", list(builtin_options.keys()), key="menu2_builtin_select")
        rel_path = builtin_options[selected_key]
        full_path = PROJECT_ROOT / rel_path

        if full_path.exists():
            df_current = pd.read_csv(full_path)
            dataset_name = full_path.name
            data_source_label = (
                "Sintetis (Simulasi Webster & Akcelik)"
                if "dummy" in dataset_name
                else "Konfigurasi Simpang (Sintetis)"
            )
            # Jika workspace masih kosong atau sudah memuat file bawaan ini, sinkronkan otomatis;
            # jika workspace berisi unggahan eksternal pengguna, sediakan tombol eksplisit agar tidak tertimpa tidak sengaja.
            if workspace.active_raw_df is None or workspace.active_dataset_name == dataset_name:
                pipeline.load_into_workspace(
                    workspace,
                    df_current,
                    dataset_name=dataset_name,
                    manual_mapping=workspace.manual_mapping if workspace.active_dataset_name == dataset_name else None,
                    source_label=data_source_label,
                )
                is_workspace_synced = True
            else:
                if st.button(
                    f"📥 Gunakan `{dataset_name}` sebagai Dataset Aktif Workspace Sesi",
                    key="menu2_bind_builtin",
                ):
                    pipeline.load_into_workspace(
                        workspace,
                        df_current,
                        dataset_name=dataset_name,
                        manual_mapping=None,
                        source_label=data_source_label,
                    )
                    st.rerun()
        else:
            st.error(f"Berkas `{rel_path}` tidak ditemukan pada direktori proyek.")
            return

    else:
        uploaded_file = st.file_uploader(
            f"Unggah Berkas Dataset (.csv, .xlsx, .xls • Maks. {MAX_UPLOAD_SIZE_MB} MB):",
            type=["csv", "xlsx", "xls"],
            help="Mendukung CSV pemisah koma/titik koma (Excel Indonesia) & XLSX. Data diproses khusus dalam memori sesi Anda tanpa disimpan permanen di server.",
            key="menu2_file_uploader",
        )

        if uploaded_file is not None:
            selected_sheet = 0
            ext_uploaded = Path(uploaded_file.name).suffix.lower()
            dataset_name = uploaded_file.name

            if ext_uploaded in (".xlsx", ".xls"):
                sheets, sheet_err = inspect_excel_sheets(uploaded_file)
                if sheet_err:
                    st.error(sheet_err)
                    return
                if len(sheets) > 1:
                    selected_sheet = st.selectbox(
                        f"📑 Berkas Excel `{uploaded_file.name}` memiliki {len(sheets)} sheet — pilih sheet yang akan dimuat:",
                        options=sheets,
                        key="menu2_excel_sheet",
                    )
                    dataset_name = f"{uploaded_file.name} [{selected_sheet}]"
                elif len(sheets) == 1:
                    selected_sheet = sheets[0]

            df_loaded, load_err = validate_and_load_uploaded_dataframe(
                uploaded_file,
                allowed_extensions=(".csv", ".xlsx", ".xls"),
                sheet_name=selected_sheet,
            )
            if load_err:
                st.error(load_err)
                return

            df_current = df_loaded
            data_source_label = "Eksternal (Unggahan Pengguna)"

            # Pertahankan pemetaan manual bila berkas & dimensi sama dengan workspace aktif
            preserved_manual = (
                dict(workspace.manual_mapping)
                if (
                    workspace.active_dataset_name == dataset_name
                    and workspace.active_raw_df is not None
                    and workspace.active_raw_df.shape == df_current.shape
                    and list(workspace.active_raw_df.columns) == list(df_current.columns)
                )
                else None
            )
            pipeline.load_into_workspace(
                workspace,
                df_current,
                dataset_name=dataset_name,
                manual_mapping=preserved_manual,
                source_label=data_source_label,
            )
            is_workspace_synced = True
            st.success(
                f"Berkas `{dataset_name}` berhasil dimuat ke Workspace Sesi (`{workspace.session_id}`)! "
                f"Dimensi: {len(df_current):,} baris × {len(df_current.columns)} kolom."
            )
        elif workspace.active_raw_df is not None:
            df_current = workspace.active_raw_df
            dataset_name = workspace.active_dataset_name or "workspace_dataset.csv"
            data_source_label = workspace.active_source_label
            is_workspace_synced = True
            st.info(
                f"Menampilkan dataset aktif yang sudah tersimpan di Workspace Sesi Anda: **`{dataset_name}`** "
                f"({len(df_current):,} baris × {len(df_current.columns)} kolom). "
                "Unggah berkas baru di atas jika ingin mengganti dataset."
            )
        else:
            st.info("Silakan unggah berkas CSV atau Excel untuk memulai inspeksi dan menyimpannya ke Workspace Sesi.")
            return

    if df_current is None or df_current.empty:
        st.warning("Dataset kosong atau belum dipilih.")
        return

    # Isi banner Workspace Sesi Aktif dengan state terkini setelah proses upload/load
    if workspace.active_raw_df is not None and workspace.active_analysis is not None:
        with workspace_banner_slot.container():
            col_ws1, col_ws2 = st.columns([4, 1])
            with col_ws1:
                st.success(
                    f"📌 **Workspace Sesi Aktif (`{workspace.session_id}`):** `{workspace.active_dataset_name}` "
                    f"({len(workspace.active_raw_df):,} baris × {len(workspace.active_raw_df.columns)} kolom • "
                    f"{_format_scenario_badge(workspace.active_analysis.scenario)}). "
                    "Dataset siap dipakai langsung di Menu 9, Menu 5, dan Menu 10."
                )
            with col_ws2:
                if st.button("🔄 Reset Workspace Sesi", use_container_width=True, key="menu2_reset_workspace"):
                    reset_user_session_workspace()
                    st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 2. Ringkasan Dimensi & Sumber Data via KPI Cards
    st.markdown("### 📊 2. Ringkasan Dimensi & Profil Kualitas (Data Mentah Utuh)")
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
            unit="Kolom",
            caption="Fitur, target & metadata",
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

    # 3. Pratinjau Data Mentah
    st.markdown("### 👁️ 3. Pratinjau Tabel Data Mentah (Raw Data Preview)")
    max_preview = min(100, len(df_current))
    if max_preview > 5:
        num_rows_display = st.slider(
            "Jumlah Baris Ditampilkan:",
            min_value=5,
            max_value=max_preview,
            value=min(10, max_preview),
            step=5,
        )
    else:
        num_rows_display = len(df_current)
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

        dup_rows = int(df_current.duplicated().sum())
        if dup_rows > 0:
            st.warning(f"Terdeteksi **{dup_rows} baris duplikat** di dalam dataset mentah.")
        else:
            st.success("Tidak terdeteksi baris duplikat (Data unik 100%).")

    with tab_stats:
        numeric_df = df_current.select_dtypes(include=["number"])
        if not numeric_df.empty:
            st.dataframe(
                numeric_df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]],
                use_container_width=True,
            )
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

    # 6. Audit Kompatibilitas Skema & Pemetaan Kolom Manual Interaktif
    st.markdown("### 🧩 6. Pemetaan Kolom & Konfirmasi Ambiguitas Skema")
    st.markdown(
        "Sistem membutuhkan hingga **8 fitur input fisik** dan opsional **2 target prediksi** (`Delay`, `Queue_Length`). "
        "Anda dapat meninjau hasil deteksi otomatis dan melakukan **pemetaan kolom manual** jika nama kolom berbeda atau terdeteksi ambigu."
    )

    active_manual_map: Dict[str, str] = (
        dict(workspace.manual_mapping)
        if (is_workspace_synced and workspace.active_dataset_name == dataset_name)
        else {}
    )
    analysis = (
        workspace.active_analysis
        if (is_workspace_synced and workspace.active_analysis is not None)
        else pipeline.inspect_dataset(df_current, dataset_name=dataset_name, manual_mapping=active_manual_map or None)
    )
    compat_report = analysis.compatibility_report
    mapping_dict = analysis.mapping

    # Status Skenario A / B / C
    if analysis.scenario == "A_TRAINING_AND_EVALUATION":
        st.success(
            f"✅ **{_format_scenario_badge(analysis.scenario)}** — "
            f"Fitur terpetakan: **{len(analysis.available_features)}/8**, "
            f"Target tersedia: **{', '.join(analysis.available_targets)}**."
        )
    elif analysis.scenario == "B_INFERENCE_ONLY":
        st.info(
            f"ℹ️ **{_format_scenario_badge(analysis.scenario)}** — "
            f"Seluruh **{len(analysis.available_features)}/8** fitur fisik terpetakan tanpa target aktual."
        )
    else:
        st.error(
            f"❌ **{_format_scenario_badge(analysis.scenario)}** — "
            "Lengkapi pemetaan kolom di bawah ini atau perbaiki kolom yang hilang sebelum menjalankan Menu 9."
        )

    # Peringatan Eksplisit Bila Ada Kolom Ambigu (Tidak Auto-Map Diam-Diam)
    if analysis.ambiguous_columns:
        ambig_desc = "; ".join(
            f"**`{std_k}`** ← kandidat `{cands}`" for std_k, cands in analysis.ambiguous_columns.items()
        )
        st.warning(
            f"⚠️ **Kolom Ambigu Terdeteksi:** {ambig_desc}. "
            "Demi integritas data, sistem **tidak memilih kolom ambigu secara diam-diam**. "
            "Silakan pilih kolom yang benar pada formulir pemetaan manual di bawah lalu klik **Terapkan Pemetaan**."
        )

    col_map1, col_map2 = st.columns(2)
    with col_map1:
        st.markdown("**Status Fitur Input (Standar 8 Fitur Fisik):**")
        st.markdown(
            f"- ✅ **Terpetakan ({len(analysis.available_features)}/8)**: "
            f"`{', '.join(analysis.available_features) if analysis.available_features else 'Tidak ada'}`"
        )
        if analysis.missing_features:
            st.markdown(
                f"- ❌ **Belum Terpetakan ({len(analysis.missing_features)})**: "
                f"`{', '.join(analysis.missing_features)}`"
            )

    with col_map2:
        st.markdown("**Status Target Prediksi (Opsional 2 Target):**")
        st.markdown(
            f"- ✅ **Terpetakan ({len(analysis.available_targets)}/2)**: "
            f"`{', '.join(analysis.available_targets) if analysis.available_targets else 'Tidak ada (Mode Inferensi)'}`"
        )
        if analysis.missing_targets:
            st.markdown(
                f"- ℹ️ **Tidak Tersedia ({len(analysis.missing_targets)})**: "
                f"`{', '.join(analysis.missing_targets)}`"
            )

    if analysis.fix_recommendations:
        with st.expander("🛠️ Rekomendasi Perbaikan Skema", expanded=(analysis.scenario == "C_INCOMPATIBLE_SCHEMA")):
            for rec in analysis.fix_recommendations:
                st.markdown(f"- {rec}")

    # Formulir Pemetaan Kolom Manual (Menyimpan langsung ke UserSessionWorkspace)
    raw_columns = list(df_current.columns)
    dropdown_options = [UNMAPPED_OPTION] + raw_columns
    with st.expander(
        "🔧 Pemetaan Kolom Manual & Konfirmasi Ambiguitas (Sinkron ke Workspace Sesi)",
        expanded=bool(analysis.ambiguous_columns or analysis.scenario == "C_INCOMPATIBLE_SCHEMA"),
    ):
        st.caption(
            "Pilih kolom dari berkas Anda untuk setiap variabel standar sistem. "
            "Kolom yang tidak dipilih akan tetap disimpan di data mentah atau dipisahkan sebagai metadata non-prediktor."
        )
        proposed_mapping: Dict[str, str] = {}

        st.markdown("**Variabel Fitur Input (8 Fitur):**")
        f_col1, f_col2 = st.columns(2)
        for idx, std_feat in enumerate(STANDARD_FEATURE_COLUMNS):
            current_val = active_manual_map.get(std_feat) or mapping_dict.get(std_feat)
            default_idx = dropdown_options.index(current_val) if current_val in dropdown_options else 0
            ambig_hint = (
                f" ⚠️ (Ambigu: {', '.join(analysis.ambiguous_columns[std_feat])})"
                if std_feat in analysis.ambiguous_columns
                else ""
            )
            target_col = f_col1 if idx % 2 == 0 else f_col2
            with target_col:
                chosen = st.selectbox(
                    f"`{std_feat}`{ambig_hint}",
                    options=dropdown_options,
                    index=default_idx,
                    key=f"map_feat_{dataset_name}_{std_feat}",
                )
                if chosen != UNMAPPED_OPTION:
                    proposed_mapping[std_feat] = chosen

        st.markdown("**Variabel Target Aktual (Opsional untuk Skenario A):**")
        t_col1, t_col2 = st.columns(2)
        for idx, std_tgt in enumerate(STANDARD_TARGET_COLUMNS):
            current_val = active_manual_map.get(std_tgt) or mapping_dict.get(std_tgt)
            default_idx = dropdown_options.index(current_val) if current_val in dropdown_options else 0
            ambig_hint = (
                f" ⚠️ (Ambigu: {', '.join(analysis.ambiguous_columns[std_tgt])})"
                if std_tgt in analysis.ambiguous_columns
                else ""
            )
            target_col = t_col1 if idx == 0 else t_col2
            with target_col:
                chosen = st.selectbox(
                    f"`{std_tgt}`{ambig_hint}",
                    options=dropdown_options,
                    index=default_idx,
                    key=f"map_tgt_{dataset_name}_{std_tgt}",
                )
                if chosen != UNMAPPED_OPTION:
                    proposed_mapping[std_tgt] = chosen

        # Deteksi pemetaan ganda ke kolom mentah yang sama
        used_raws: List[str] = list(proposed_mapping.values())
        duplicate_raws = sorted({r for r in used_raws if used_raws.count(r) > 1})
        if duplicate_raws:
            st.error(
                f"Kolom mentah `{', '.join(duplicate_raws)}` dipilih lebih dari satu kali. "
                "Setiap variabel standar harus menunjuk ke kolom sumber yang unik."
            )

        col_btn_apply, col_btn_clear_map = st.columns([3, 1])
        with col_btn_apply:
            apply_clicked = st.button(
                "✅ Terapkan Pemetaan & Simpan ke Workspace Sesi",
                type="primary",
                disabled=bool(duplicate_raws),
                use_container_width=True,
                key="menu2_apply_mapping_btn",
            )
        with col_btn_clear_map:
            clear_map_clicked = st.button(
                "Reset Pemetaan",
                use_container_width=True,
                key="menu2_clear_mapping_btn",
            )

        if apply_clicked and not duplicate_raws:
            pipeline.load_into_workspace(
                workspace,
                df_current,
                dataset_name=dataset_name,
                manual_mapping=proposed_mapping,
                source_label=data_source_label,
            )
            st.success(
                f"Pemetaan kolom disimpan ke Workspace Sesi (`{workspace.session_id}`). "
                "Dataset terpetakan langsung siap digunakan di Menu 9, Menu 5, dan Menu 10."
            )
            st.rerun()

        if clear_map_clicked:
            pipeline.load_into_workspace(
                workspace,
                df_current,
                dataset_name=dataset_name,
                manual_mapping={},
                source_label=data_source_label,
            )
            st.rerun()

    # Ringkasan Pemetaan Aktif
    with st.expander("🔍 Lihat Rincian Pemetaan Kolom Sumber ke Standar"):
        mapping_table = []
        for std_col in STANDARD_FEATURE_COLUMNS + STANDARD_TARGET_COLUMNS:
            raw_col = mapping_dict.get(std_col)
            if std_col in analysis.ambiguous_columns:
                status_text = "⚠️ Ambigu (Perlu Konfirmasi)"
            elif raw_col:
                status_text = "✅ Cocok"
            else:
                status_text = "❌ Belum Terpetakan"
            mapping_table.append({
                "Nama Standar Sistem": std_col,
                "Peran": "Target" if std_col in STANDARD_TARGET_COLUMNS else "Fitur Input",
                "Kolom Terdeteksi / Dipetakan": raw_col if raw_col else "(Belum Terpetakan)",
                "Status": status_text,
            })
        st.dataframe(pd.DataFrame(mapping_table), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 7. Pratinjau Laporan Pembersihan Dataset (Transparan & Non-Destruktif)
    st.markdown("### 🧹 7. Ringkasan Pembersihan Dataset (Cleaning Preview Report)")
    clean_preview = workspace.cleaning_preview_report if is_workspace_synced else None
    if clean_preview is not None:
        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            render_kpi_card(
                label="Baris Awal",
                value=f"{clean_preview.initial_rows:,}",
                unit="baris",
                caption=f"Duplikat: {clean_preview.duplicate_rows_removed}",
                border_accent=COLOR_NAVY,
            )
        with col_c2:
            render_kpi_card(
                label="Baris Valid Akhir",
                value=f"{clean_preview.final_rows:,}",
                unit="baris",
                caption=f"Dibuang missing: {clean_preview.rows_dropped_missing}",
                border_accent=COLOR_SUCCESS,
            )
        with col_c3:
            render_kpi_card(
                label="Karantina Anomali",
                value=f"{clean_preview.invalid_rows_quarantined}",
                unit="baris",
                caption=f"Sel dinormalisasi: {clean_preview.coerced_numeric_cells}",
                border_accent=COLOR_BLUE_PRIMARY,
            )
        with col_c4:
            render_kpi_card(
                label="Metadata Dipisahkan",
                value=f"{len(clean_preview.metadata_columns_excluded)}",
                unit="kolom",
                caption="Tidak masuk fitur X",
                border_accent=COLOR_TEAL,
            )

        if clean_preview.metadata_columns_excluded:
            st.caption(
                f"Kolom non-prediktor/metadata yang dipisahkan secara otomatis dari matriks fitur: "
                f"`{', '.join(clean_preview.metadata_columns_excluded)}`"
            )
        if clean_preview.warnings:
            for warn_msg in clean_preview.warnings:
                st.warning(warn_msg)
    else:
        st.info(
            "Klik **Gunakan Dataset Ini sebagai Dataset Aktif Workspace Sesi** di atas untuk membuat laporan pembersihan "
            "dan menghubungkannya ke Menu 9, Menu 5, serta Menu 10."
        )
