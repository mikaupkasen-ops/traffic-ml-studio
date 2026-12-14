"""Batch Prediction, User Dataset Training (Scenario A), Dual Inference (Scenario B), and History View (Menu 9)."""

from datetime import datetime
from pathlib import Path
import io
from typing import List, Optional, Tuple
import pandas as pd
import streamlit as st

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    MAX_UPLOAD_SIZE_MB,
    get_shared_prediction_engine,
    get_user_session_workspace,
    inspect_excel_sheets,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
    reset_user_session_workspace,
    validate_and_load_uploaded_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_prediction_engine() -> TrafficPredictionEngine:
    """Return shared cached read-only TrafficPredictionEngine instance."""
    return get_shared_prediction_engine()


def _get_user_workspace() -> UserSessionWorkspace:
    """Return strictly per-session isolated UserSessionWorkspace shared across Menus 2, 5, 9, and 10."""
    return get_user_session_workspace()


def check_session_model_compatibility(workspace: UserSessionWorkspace) -> Tuple[bool, str]:
    """Check whether session-trained models are compatible with the currently active dataset schema."""
    tr = workspace.training_result
    analysis = workspace.active_analysis
    if tr is None or not tr.models:
        return False, ""
    if analysis is None:
        return False, "Belum ada dataset aktif untuk memvalidasi kompatibilitas model sesi."

    required_feats = set(tr.feature_names)
    available_feats = set(analysis.available_features)
    missing_for_session = sorted(required_feats - available_feats)
    if missing_for_session:
        return False, (
            f"Model sesi sebelumnya (dilatih dari `{tr.dataset_name}`) tidak kompatibel dengan dataset aktif "
            f"`{workspace.active_dataset_name}` karena fitur wajib berikut tidak tersedia: "
            f"`{', '.join(missing_for_session)}`. Latih ulang Skenario A pada dataset baru atau gunakan model bawaan."
        )
    return True, ""


def resolve_dual_inference_model_selection(
    workspace: UserSessionWorkspace,
    current_selection: Optional[str],
    just_trained: bool = False,
) -> Tuple[List[str], str, Optional[str]]:
    """Deterministically resolve valid model choices and active selection for Dual Inference dropdown.

    Guarantees:
    1. After Scenario A training succeeds (`just_trained=True`), automatically selects
       `user_session_trained` so the dropdown never stays stuck on synthetic defaults.
    2. After session reset or incompatible dataset upload, safely falls back to a valid
       pretrained model and returns an explicit incompatibility warning when relevant.
    3. The selected value is always strictly within `source_choices`.
    """
    source_choices = ["pretrained_synthetic", "pretrained_synthetic_optimized"]
    incompat_warning: Optional[str] = None

    is_compat, reason = check_session_model_compatibility(workspace)
    if is_compat:
        source_choices.insert(0, "user_session_trained")
    elif reason:
        incompat_warning = reason

    if just_trained and "user_session_trained" in source_choices:
        selected = "user_session_trained"
    elif current_selection in source_choices:
        selected = str(current_selection)
    else:
        selected = source_choices[0]

    return source_choices, selected, incompat_warning


def render_batch_prediction_page():
    """Render Batch Prediction, Scenario A/B/C User Dataset Pipeline, and Session History."""
    render_page_header(
        category="HASIL & PELAPORAN",
        menu_number=9,
        title="Prediksi Batch & Riwayat",
        description="Latih model Random Forest vs XGBoost atau jalankan prediksi massal dari dataset aktif sesi Anda.",
        badges=[
            ("Skenario A / B / C", BADGE_PRIMARY),
            ("Dual RF vs XGBoost", BADGE_NAVY),
            ("Isolasi Sesi In-Memory", BADGE_INFO),
        ],
    )

    render_disclaimer_banner()

    engine = get_prediction_engine()
    pipeline = UserDatasetPipeline(pretrained_engine=engine)
    workspace = get_user_session_workspace()

    # Preserve legacy session state keys for backward compatibility
    if "batch_history" not in st.session_state:
        st.session_state["batch_history"] = []

    # Placeholder banner atas — diisi SETELAH uploader / tombol contoh memutakhirkan workspace
    workspace_banner_slot = st.empty()

    # Jika dataset dari Menu 2 sudah aktif, sembunyikan uploader ke expander agar tampilan tetap ringkas
    has_active_ds = workspace.active_raw_df is not None and workspace.active_analysis is not None
    upload_container = (
        st.expander("📂 Ganti Dataset atau Pilih Contoh Bawaan", expanded=False)
        if has_active_ds
        else st.container()
    )
    with upload_container:
        uploaded_file = st.file_uploader(
            f"Unggah Berkas CSV / Excel (Maks. {MAX_UPLOAD_SIZE_MB} MB):",
            type=["csv", "xlsx", "xls"],
            help="Jika Anda sudah mengunggah dataset di Menu 2, biarkan kosong. Mengunggah file baru di sini akan mengganti dataset aktif pada sesi Anda.",
            key="menu9_file_uploader",
        )

        col_smp1, col_smp2, col_smp3 = st.columns([2, 2, 1])
        with col_smp1:
            use_sample_unlabeled = st.button("Contoh Tanpa Target (sample_intersection)", use_container_width=True)
        with col_smp2:
            use_sample_labeled = st.button("Contoh Berlabel (dummy_traffic)", use_container_width=True)
        with col_smp3:
            if st.button("Reset Sesi", use_container_width=True, key="menu9_reset_session"):
                reset_user_session_workspace()
                st.rerun()

    # Muat sumber baru hanya bila pengguna secara eksplisit mengunggah file di Menu 9 atau menekan tombol contoh
    if uploaded_file is not None:
        selected_sheet = 0
        ext_uploaded = Path(uploaded_file.name).suffix.lower()
        uploaded_ds_name = uploaded_file.name

        if ext_uploaded in (".xlsx", ".xls"):
            sheets, sheet_err = inspect_excel_sheets(uploaded_file)
            if sheet_err:
                st.error(sheet_err)
                return
            if len(sheets) > 1:
                selected_sheet = st.selectbox(
                    f"📑 Berkas Excel `{uploaded_file.name}` memiliki {len(sheets)} sheet — pilih sheet:",
                    options=sheets,
                    key="menu9_excel_sheet",
                )
                uploaded_ds_name = f"{uploaded_file.name} [{selected_sheet}]"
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
        st.session_state["batch_sample_mode"] = None
        preserved_manual = (
            dict(workspace.manual_mapping)
            if (
                workspace.active_dataset_name == uploaded_ds_name
                and workspace.active_raw_df is not None
                and workspace.active_raw_df.shape == df_loaded.shape
                and list(workspace.active_raw_df.columns) == list(df_loaded.columns)
            )
            else None
        )
        pipeline.load_into_workspace(
            workspace,
            df_loaded,
            dataset_name=uploaded_ds_name,
            manual_mapping=preserved_manual,
            source_label="Eksternal (Unggahan Menu 9)",
        )
    elif use_sample_unlabeled:
        st.session_state["batch_sample_mode"] = "sample_intersection.csv"
        sample_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
        if sample_path.exists():
            pipeline.load_into_workspace(
                workspace,
                pd.read_csv(sample_path),
                dataset_name="sample_intersection.csv",
                manual_mapping=None,
                source_label="Konfigurasi Simpang (Sintetis)",
            )
        else:
            st.error("Berkas `sample_intersection.csv` tidak ditemukan.")
            return
    elif use_sample_labeled:
        st.session_state["batch_sample_mode"] = "dummy_traffic.csv"
        sample_path = PROJECT_ROOT / "dataset" / "dummy_traffic.csv"
        if sample_path.exists():
            pipeline.load_into_workspace(
                workspace,
                pd.read_csv(sample_path),
                dataset_name="dummy_traffic.csv",
                manual_mapping=None,
                source_label="Sintetis (Simulasi Webster & Akcelik)",
            )
        else:
            st.error("Berkas `dummy_traffic.csv` tidak ditemukan.")
            return

    if workspace.active_raw_df is None or workspace.active_analysis is None:
        st.info(
            "Belum ada dataset aktif di Workspace Sesi. Unggah dataset sekali di **Menu 2 (Penjelajah Kumpulan Data)**, "
            "unggah langsung di atas, atau klik salah satu tombol contoh bawaan."
        )
        return

    # Isi banner atas dengan dataset aktif terbaru pada render pass yang sama
    map_info = (
        f" • Pemetaan manual aktif ({len(workspace.manual_mapping)} kolom)"
        if workspace.manual_mapping
        else ""
    )
    workspace_banner_slot.info(
        f"📌 **Dataset Aktif di Workspace Sesi (`{workspace.session_id}`):** **`{workspace.active_dataset_name}`** "
        f"({workspace.active_source_label} • {len(workspace.active_raw_df):,} baris × {len(workspace.active_raw_df.columns)} kolom{map_info}). "
        "Dataset ini langsung siap diproses di bawah tanpa perlu mengunggah ulang."
    )

    df_input = workspace.active_raw_df
    input_source_name = workspace.active_dataset_name or "user_dataset.csv"
    analysis = workspace.active_analysis

    # 2. Pratinjau Data Input (collapsed agar langsung fokus ke aksi Training / Prediksi)
    with st.expander(
        f"👁️ Pratinjau Data Input (`{input_source_name}` • {analysis.row_count:,} Baris × {analysis.column_count} Kolom)",
        expanded=False,
    ):
        st.dataframe(df_input.head(10), use_container_width=True)

    # SKENARIO C: Incompatible Schema -> Stop safely with full actionable guidance
    if analysis.scenario == "C_INCOMPATIBLE_SCHEMA":
        st.error(
            "❌ **SKENARIO C — Dataset Tidak Kompatibel dengan Skema Model.** "
            "Sistem menghentikan proses untuk mencegah prediksi yang tidak valid (fitur hilang tidak diisi angka sembarang)."
        )
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown(f"**Kolom Ditemukan ({len(analysis.found_columns)}):** `{', '.join(analysis.found_columns)}`")
            st.markdown(f"**Fitur Wajib Standar ({len(analysis.required_features)}):** `{', '.join(analysis.required_features)}`")
        with col_c2:
            st.markdown(
                f"**Fitur Belum Tersedia ({len(analysis.missing_features)}):** "
                f"`{', '.join(analysis.missing_features) if analysis.missing_features else 'Tidak ada'}`"
            )
            if analysis.ambiguous_columns:
                st.markdown(f"**Kolom Ambigu:** `{analysis.ambiguous_columns}`")
        if analysis.fix_recommendations:
            st.markdown("**Langkah Perbaikan Dataset:**")
            for step in analysis.fix_recommendations:
                st.markdown(f"- {step}")
        st.info(
            "💡 Jika dataset Anda menggunakan nama kolom kustom atau memiliki kolom ambigu, "
            "buka **Menu 2 (Penjelajah Kumpulan Data)** untuk melakukan pemetaan kolom manual lalu kembali ke Menu 9."
        )
        return

    # Banner Skenario A vs B
    if analysis.scenario == "A_TRAINING_AND_EVALUATION":
        st.success(
            f"✅ **SKENARIO A TERDETEKSI (Dataset Berlabel)** — "
            f"Fitur terpetakan: **{len(analysis.available_features)}/8**, "
            f"Target tersedia: **{', '.join(analysis.available_targets)}**. "
            "Anda dapat melatih & mengevaluasi Random Forest vs XGBoost secara terisolasi di sesi Anda, atau menjalankan Dual Inference."
        )
    else:
        st.success(
            f"✅ **SKENARIO B TERDETEKSI (INFERENCE READY • Tanpa Target)** — "
            f"Seluruh **{len(analysis.available_features)}/8** fitur fisik terpetakan. "
            "Mode Dual Inference (Random Forest vs XGBoost) siap dijalankan."
        )

    just_trained_now = False

    # =====================================================================
    # SKENARIO A PANEL: Training & Evaluasi RF vs XGBoost (In-Memory Sesi)
    # =====================================================================
    if analysis.scenario == "A_TRAINING_AND_EVALUATION":
        st.markdown(
            '<div class="traffic-section-header">2A. Skenario A — Training & Evaluasi Random Forest vs XGBoost (Sesi Terisolasi)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Pelatihan dilakukan 100% di memori sesi Anda menggunakan split anti-leakage (imputasi hanya di-fit pada X_train) "
            "dan tidak pernah menimpa model bawaan di server."
        )

        col_ta1, col_ta2, col_ta3 = st.columns(3)
        with col_ta1:
            train_missing_strategy = st.selectbox(
                "Strategi Missing Values (Anti-Leakage):",
                ["drop", "median", "mean"],
                format_func=lambda x: {
                    "drop": "Buang baris kosong (drop)",
                    "median": "Imputasi Median (fit X_train saja)",
                    "mean": "Imputasi Mean (fit X_train saja)",
                }[x],
                key="siklus2_train_missing",
            )
        with col_ta2:
            split_options = ["random", "chronological"]
            default_split_idx = 1 if analysis.time_columns_detected else 0
            split_choice = st.selectbox(
                "Strategi Train/Test Split (80:20):",
                split_options,
                index=default_split_idx,
                format_func=lambda x: "Chronological Split (Urutan Waktu)" if x == "chronological" else "Random Split (seed=42)",
                key="siklus2_split_mode",
            )
        with col_ta3:
            time_col_selected = None
            if split_choice == "chronological" and analysis.time_columns_detected:
                time_col_selected = st.selectbox(
                    "Kolom Waktu:",
                    analysis.time_columns_detected,
                    key="siklus2_time_col",
                )
            else:
                st.caption(
                    f"Kolom waktu terdeteksi: `{', '.join(analysis.time_columns_detected) if analysis.time_columns_detected else 'Tidak ada'}`"
                )

        if st.button(
            "🚀 Latih & Evaluasi Random Forest vs XGBoost (Sesi Ini)",
            type="primary",
            use_container_width=True,
            key="menu9_train_scenario_a_btn",
        ):
            try:
                with st.status(
                    "Melatih Random Forest & XGBoost secara terisolasi pada sesi Anda...",
                    expanded=True,
                ) as train_status:
                    st.write("1. Memvalidasi & membersihkan dataset (split anti-leakage 80:20)...")
                    tr_res = pipeline.run_scenario_a_training(
                        workspace=workspace,
                        missing_strategy=train_missing_strategy,
                        test_size=0.20,
                        chronological=(split_choice == "chronological"),
                        time_column=time_col_selected,
                    )
                    st.write(
                        f"2. Training selesai untuk target `{', '.join(tr_res.target_names)}` "
                        f"(Train={tr_res.n_train}, Test={tr_res.n_test})."
                    )
                    train_status.update(
                        label="✅ Training RF & XGBoost selesai! Hasil evaluasi langsung ditampilkan di bawah.",
                        state="complete",
                        expanded=False,
                    )
                just_trained_now = True
                st.success(
                    f"Training selesai! Model RF & XGBoost untuk target {', '.join(tr_res.target_names)} "
                    f"tersimpan di memori sesi `{workspace.session_id}` (Train={tr_res.n_train}, Test={tr_res.n_test}). "
                    "Dropdown Dual Inference otomatis diarahkan ke **Model Terlatih Sesi Anda**."
                )
            except Exception as exc:
                st.error(f"Gagal menjalankan training Skenario A: {exc}")

    # Display Scenario A Evaluation Results if present in this session (renders immediately in same pass)
    if workspace.training_result is not None:
        tr = workspace.training_result
        cr = tr.cleaning_report
        st.markdown(
            '<div class="traffic-section-header">Hasil Evaluasi Skenario A (Random Forest vs XGBoost pada Test Set Sama)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Sumber dataset sesi: `{tr.dataset_name}` • Dilatih pada: `{tr.trained_at}` • "
            "Hasil evaluasi yang sama otomatis tersedia di **Menu 5 (Tab Evaluasi Dataset Pengguna)** dan **Menu 10 (Laporan Ekspor)**."
        )

        for w in tr.warnings:
            st.warning(w)

        col_cr1, col_cr2, col_cr3, col_cr4 = st.columns(4)
        with col_cr1:
            render_kpi_card("Baris Awal", f"{cr.initial_rows:,}", unit="baris", subtitle=f"Duplikat: {cr.duplicate_rows_removed}", accent_color="#142D4E")
        with col_cr2:
            render_kpi_card("Baris Valid Akhir", f"{cr.final_rows:,}", unit="baris", subtitle=f"Train {tr.n_train} • Test {tr.n_test}", accent_color="#16A34A")
        with col_cr3:
            render_kpi_card("Imputasi / Dibuang", f"{cr.values_imputed} / {cr.rows_dropped_missing}", unit="sel/baris", subtitle=f"Karantina anomali: {cr.invalid_rows_quarantined}", accent_color="#2563EB")
        with col_cr4:
            render_kpi_card("Metadata Dipisahkan", f"{len(cr.metadata_columns_excluded)}", unit="kolom", subtitle="Tidak masuk fitur X", accent_color="#0F9D91")

        eval_display = tr.evaluation_df.copy()
        eval_display["R2"] = eval_display["R2"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "Tidak tersedia")
        eval_display["CV_RMSE_Mean"] = eval_display["CV_RMSE_Mean"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "-")
        eval_display["CV_RMSE_Std"] = eval_display["CV_RMSE_Std"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "-")
        st.dataframe(eval_display, use_container_width=True, hide_index=True)

        for tgt, summ in tr.target_summaries.items():
            st.info(f"**Target `{tgt}`:** {summ['explanation']}")

    # =====================================================================
    # SKENARIO B PANEL: Dual Inference (RF vs XGBoost) & Single Batch Mode
    # =====================================================================
    st.markdown(
        '<div class="traffic-section-header">2B. Eksekusi Inferensi Batch (Dual RF vs XGBoost atau Model Tunggal)</div>',
        unsafe_allow_html=True,
    )

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        exec_mode = st.selectbox(
            "Mode Inferensi:",
            ["dual_rf_xgb", "single_model"],
            format_func=lambda x: "Dual Inference (RF vs XGBoost Berdampingan)" if x == "dual_rf_xgb" else "Model Tunggal (Baseline / Optimized)",
            key="siklus2_exec_mode",
        )

    incompat_session_warning: Optional[str] = None
    with col_m2:
        if exec_mode == "dual_rf_xgb":
            source_choices, resolved_source, incompat_session_warning = resolve_dual_inference_model_selection(
                workspace=workspace,
                current_selection=st.session_state.get("siklus2_dual_source"),
                just_trained=just_trained_now,
            )
            # Sinkronkan state widget SEBELUM selectbox dirender agar model terlatih sesi
            # langsung terpilih otomatis pada render pass yang sama setelah Skenario A selesai.
            st.session_state["siklus2_dual_source"] = resolved_source

            source_labels = {
                "user_session_trained": (
                    f"Model Terlatih Sesi Anda (dilatih dari: {workspace.training_result.dataset_name})"
                    if workspace.training_result
                    else "Model Terlatih Sesi Anda"
                ),
                "pretrained_synthetic": "Model Bawaan Sintetis (Baseline)",
                "pretrained_synthetic_optimized": "Model Bawaan Sintetis (Optimized)",
            }
            dual_source = st.selectbox(
                "Sumber Model Dual Inference:",
                source_choices,
                format_func=lambda x: source_labels[x],
                key="siklus2_dual_source",
            )
        else:
            model_name = st.selectbox(
                "Algoritma Model:",
                ["random_forest", "xgboost"],
                format_func=lambda x: "Random Forest Regressor" if x == "random_forest" else "XGBoost Regressor",
            )
    with col_m3:
        if exec_mode == "dual_rf_xgb":
            infer_missing_strategy = st.selectbox(
                "Penanganan Missing Values:",
                ["drop", "median", "mean"],
                format_func=lambda x: {"drop": "Karantina baris kosong (drop)", "median": "Imputasi Median", "mean": "Imputasi Mean"}[x],
                key="siklus2_infer_missing",
            )
        else:
            model_variant = st.selectbox(
                "Varian Model:",
                ["Baseline", "Optimized"],
                help="Baseline: model default. Optimized: model hasil hyperparameter tuning.",
            )

    if exec_mode == "dual_rf_xgb":
        if incompat_session_warning:
            st.warning(f"⚠️ **Validasi Kompatibilitas Model Sesi:** {incompat_session_warning}")
        st.caption(f"🎯 **Model aktif yang akan dijalankan:** `{source_labels[dual_source]}` (`{dual_source}`)")
        if st.button("Jalankan Dual Inference (RF vs XGBoost)", type="primary", use_container_width=True, key="menu9_run_dual_btn"):
            try:
                with st.status(
                    f"Mengeksekusi Dual Inference RF & XGBoost untuk {len(df_input):,} baris data...",
                    expanded=True,
                ) as infer_status:
                    dual_res = pipeline.run_scenario_b_dual_inference(
                        workspace=workspace,
                        model_source=dual_source,
                        missing_strategy=infer_missing_strategy,
                    )
                    st.session_state["last_batch_result"] = dual_res.results_df
                    st.session_state["batch_history"].append({
                        "Waktu": dual_res.executed_at,
                        "Sumber": input_source_name,
                        "Model": f"DUAL RF+XGB ({dual_source})",
                        "Jumlah Baris": len(dual_res.results_df),
                        "Rata-rata Delay (s)": dual_res.comparison_summary.get("Delay", {}).get("rf_mean", 0.0),
                        "Rata-rata Queue (m)": dual_res.comparison_summary.get("Queue_Length", {}).get("rf_mean", 0.0),
                    })
                    infer_status.update(
                        label=f"✅ Dual Inference selesai! {len(dual_res.results_df):,} baris valid diprediksi oleh RF dan XGBoost.",
                        state="complete",
                        expanded=False,
                    )
                st.success(f"Dual Inference selesai! {len(dual_res.results_df):,} baris valid berhasil diprediksi oleh RF dan XGBoost.")
            except Exception as exc:
                st.error(f"Gagal mengeksekusi Dual Inference: {exc}")
    else:
        model_key = f"{model_name}_optimized" if model_variant == "Optimized" else model_name
        if st.button("Jalankan Batch Prediction", type="primary", use_container_width=True, key="menu9_run_single_btn"):
            try:
                with st.status(
                    f"Mengeksekusi inferensi batch untuk {len(df_input):,} baris data...",
                    expanded=True,
                ) as single_status:
                    df_mapped = workspace.active_mapped_df if workspace.active_mapped_df is not None else df_input.copy()
                    df_result = engine.predict_batch(
                        input_data=df_mapped,
                        model_name=model_key,
                        targets=["Delay", "Queue_Length"],
                        export_csv=False,
                    )
                    st.session_state["last_batch_result"] = df_result
                    st.session_state["batch_history"].append({
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Sumber": input_source_name,
                        "Model": model_key.upper(),
                        "Jumlah Baris": len(df_result),
                        "Rata-rata Delay (s)": round(float(df_result["Predicted_Delay"].mean()), 2) if "Predicted_Delay" in df_result else 0.0,
                        "Rata-rata Queue (m)": round(float(df_result["Predicted_Queue_Length"].mean()), 2) if "Predicted_Queue_Length" in df_result else 0.0,
                    })
                    single_status.update(
                        label=f"✅ Inferensi batch selesai! {len(df_result):,} baris berhasil diprediksi.",
                        state="complete",
                        expanded=False,
                    )
                st.success(f"Inferensi batch selesai! {len(df_result):,} baris berhasil diprediksi.")
            except Exception as exc:
                st.error(f"Gagal mengeksekusi batch prediction: {exc}")

    # 3. Display Dual Inference Comparison Summary if present
    if workspace.inference_result is not None:
        ir = workspace.inference_result
        st.markdown('<div class="traffic-section-header">3. Ringkasan Komparasi Dual Inference (RF vs XGBoost)</div>', unsafe_allow_html=True)
        st.caption(f"Sumber model: `{ir.model_source}` • Waktu eksekusi: `{ir.executed_at}`")
        for w in ir.warnings:
            st.warning(w)

        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        d_sum = ir.comparison_summary.get("Delay", {})
        q_sum = ir.comparison_summary.get("Queue_Length", {})
        with col_d1:
            render_kpi_card("RF vs XGB Delay", f"{d_sum.get('rf_mean', 0.0):.2f} / {d_sum.get('xgb_mean', 0.0):.2f}", unit="s/smp", subtitle=f"Δ Rata-rata: {d_sum.get('mean_abs_diff', 0.0):.2f}s", accent_color="#2563EB")
        with col_d2:
            render_kpi_card("RF vs XGB Queue", f"{q_sum.get('rf_mean', 0.0):.2f} / {q_sum.get('xgb_mean', 0.0):.2f}", unit="m", subtitle=f"Δ Rata-rata: {q_sum.get('mean_abs_diff', 0.0):.2f}m", accent_color="#0F9D91")
        with col_d3:
            render_kpi_card("Out-of-Domain", f"{ir.out_of_domain_count}", unit="baris", subtitle=f"Dari {len(ir.results_df)} baris valid", accent_color="#D97706" if ir.out_of_domain_count > 0 else "#16A34A")
        with col_d4:
            render_kpi_card("Baris Dikarantina", f"{ir.cleaning_report.invalid_rows_quarantined + ir.cleaning_report.rows_dropped_missing}", unit="baris", subtitle=f"Awal: {ir.cleaning_report.initial_rows} baris", accent_color="#142D4E")

    # 4. Display Current Batch Results Table & Downloads
    df_batch_res = (
        st.session_state.get("last_batch_result")
        if st.session_state.get("last_batch_result") is not None
        else (workspace.inference_result.results_df if workspace.inference_result is not None else None)
    )
    if df_batch_res is not None:
        st.markdown('<div class="traffic-section-header">4. Tabel Hasil Prediksi Batch</div>', unsafe_allow_html=True)

        # Filter controls (defensively handle numeric coercion for comma/text inputs)
        if "Traffic_Volume" in df_batch_res.columns:
            vol_num = pd.to_numeric(df_batch_res["Traffic_Volume"], errors="coerce")
            valid_vols = vol_num.dropna()
            if not valid_vols.empty:
                min_v = float(valid_vols.min())
                max_v = float(valid_vols.max())
                if min_v < max_v:
                    vol_range = st.slider("Filter Berdasarkan Rentang Volume Lalu Lintas:", min_value=min_v, max_value=max_v, value=(min_v, max_v))
                    df_filtered = df_batch_res[(vol_num >= vol_range[0]) & (vol_num <= vol_range[1])]
                else:
                    df_filtered = df_batch_res
            else:
                df_filtered = df_batch_res
        else:
            df_filtered = df_batch_res

        st.dataframe(df_filtered, use_container_width=True)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_buffer = io.StringIO()
            df_filtered.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Unduh Hasil Prediksi Batch (.CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            md_report = pipeline.build_session_report_markdown(workspace)
            st.download_button(
                label="📄 Unduh Laporan Ringkasan Sesi (.MD)",
                data=md_report,
                file_name=f"session_report_{workspace.session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # 5. History Table (Isolated per User Session, collapsed agar bersih)
    if st.session_state["batch_history"] or workspace.history:
        with st.expander("🕒 Riwayat Eksekusi Sesi Ini", expanded=False):
            if workspace.history:
                st.dataframe(pd.DataFrame(workspace.history), use_container_width=True, hide_index=True)
            elif st.session_state["batch_history"]:
                st.dataframe(pd.DataFrame(st.session_state["batch_history"]), use_container_width=True, hide_index=True)
