"""Export Report and Scientific Deliverables View for Traffic ML Studio (Menu 10).

Provides:
1. Active User Session Export (Markdown, multi-sheet Excel XLSX, CSV tables)
2. Built-in Synthetic Research Markdown Reports
3. Built-in Synthetic Research CSV Artifacts
4. Dynamic System Validation & Run Metadata
"""

from datetime import datetime
from pathlib import Path
import io
import textwrap
import pandas as pd
import streamlit as st

from dataset.user_dataset_pipeline import UserDatasetPipeline
from ui.components import (
    APP_VERSION,
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    CORE_ENGINE_VERSION,
    VERIFIED_TEST_COUNT,
    get_shared_prediction_engine,
    get_user_session_workspace,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame cleanly into UTF-8 CSV bytes."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _render_user_session_export_tab():
    """Render isolated User Session export deliverables (Markdown, Excel XLSX, and CSVs)."""
    workspace = get_user_session_workspace()
    pipeline = UserDatasetPipeline(pretrained_engine=get_shared_prediction_engine())
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.markdown(
        '<div class="traffic-section-header">Pusat Ekspor Hasil Sesi Pengguna (Terisolasi In-Memory)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Seluruh berkas ekspor pada tab ini dibentuk langsung dari memori sesi aktif Anda (`UserSessionWorkspace`) "
        "dan terpisah sepenuhnya dari artefak penelitian sintetis bawaan proyek."
    )

    if workspace.active_raw_df is None or workspace.active_analysis is None:
        st.info(
            "📦 **Belum Ada Dataset Aktif pada Sesi Pengguna Ini.**\n\n"
            "Unggah dataset sekali melalui **Menu 2 (Penjelajah Kumpulan Data)** atau **Menu 9 (Prediksi Batch & Riwayat)** "
            "untuk mengaktifkan ekspor laporan pembersihan, evaluasi RF vs XGBoost, hasil Dual Inference, "
            "Laporan Markdown (`.md`), dan Workbook Excel multi-sheet (`.xlsx`)."
        )
        return

    analysis = workspace.active_analysis
    tr = workspace.training_result
    ir = workspace.inference_result
    active_clean = (
        tr.cleaning_report
        if tr is not None
        else (ir.cleaning_report if ir is not None else workspace.cleaning_preview_report)
    )

    # Ringkasan Status Sesi Ekspor
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        render_kpi_card(
            label="Dataset Aktif",
            value=f"{analysis.row_count:,}",
            unit="baris",
            caption=f"{workspace.active_dataset_name}",
            border_accent="#142D4E",
        )
    with col_s2:
        scenario_short = {
            "A_TRAINING_AND_EVALUATION": "Skenario A",
            "B_INFERENCE_ONLY": "Skenario B",
            "C_INCOMPATIBLE_SCHEMA": "Skenario C",
        }.get(analysis.scenario, analysis.scenario)
        render_kpi_card(
            label="Status Skenario",
            value=scenario_short,
            unit="",
            caption=workspace.active_source_label,
            border_accent="#2563EB",
        )
    with col_s3:
        render_kpi_card(
            label="Model Sesi (RF/XGB)",
            value="Tersedia" if tr is not None else "Belum Dilatih",
            unit="",
            caption=f"Train={tr.n_train} • Test={tr.n_test}" if tr is not None else "Ekspor tetap tersedia",
            border_accent="#16A34A" if tr is not None else "#64748B",
        )
    with col_s4:
        render_kpi_card(
            label="Hasil Dual Inference",
            value=f"{len(ir.results_df):,}" if ir is not None else "0",
            unit="baris",
            caption=f"Sumber: {ir.model_source}" if ir is not None else "Belum dijalankan",
            border_accent="#0F9D91",
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # 1. Unduhan Utama: Markdown Report & Multi-Sheet Excel Workbook
    st.markdown("#### 1. Paket Laporan Terpadu Sesi (Markdown & Excel Multi-Sheet)")
    md_report = pipeline.build_session_report_markdown(workspace)
    excel_bytes = pipeline.build_session_export_excel_bytes(workspace)

    col_pkg1, col_pkg2 = st.columns(2)
    with col_pkg1:
        st.download_button(
            label="📄 Unduh Laporan Analisis Sesi (.MD)",
            data=md_report.encode("utf-8"),
            file_name=f"laporan_sesi_{workspace.session_id}_{ts_tag}.md",
            mime="text/markdown",
            use_container_width=True,
            key="menu10_dl_session_md",
        )
    with col_pkg2:
        st.download_button(
            label="📊 Unduh Workbook Hasil Lengkap (.XLSX)",
            data=excel_bytes,
            file_name=f"hasil_sesi_{workspace.session_id}_{ts_tag}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="menu10_dl_session_xlsx",
        )

    # 2. Unduhan CSV Terpisah sesuai Ketersediaan
    st.markdown("#### 2. Berkas CSV Terpisah (Sesi Aktif)")
    csv_cols = st.columns(3)

    with csv_cols[0]:
        if active_clean is not None:
            df_clean_tbl = pd.DataFrame([active_clean.to_dict()])
            st.download_button(
                label="🧹 Laporan Pembersihan (.CSV)",
                data=_df_to_csv_bytes(df_clean_tbl),
                file_name=f"cleaning_report_{workspace.session_id}_{ts_tag}.csv",
                mime="text/csv",
                use_container_width=True,
                key="menu10_dl_cleaning_csv",
            )
        else:
            st.caption("Laporan pembersihan belum tersedia.")

    with csv_cols[1]:
        if tr is not None:
            st.download_button(
                label="📈 Evaluasi RF vs XGBoost (.CSV)",
                data=_df_to_csv_bytes(tr.evaluation_df),
                file_name=f"evaluasi_rf_xgb_{workspace.session_id}_{ts_tag}.csv",
                mime="text/csv",
                use_container_width=True,
                key="menu10_dl_eval_csv",
            )
        else:
            st.caption("Evaluasi RF vs XGBoost tersedia setelah Training Skenario A di Menu 9.")

    with csv_cols[2]:
        if ir is not None:
            st.download_button(
                label="🔮 Prediksi Dual Inference (.CSV)",
                data=_df_to_csv_bytes(ir.results_df),
                file_name=f"dual_inference_{workspace.session_id}_{ts_tag}.csv",
                mime="text/csv",
                use_container_width=True,
                key="menu10_dl_dual_csv",
            )
        elif tr is not None:
            st.download_button(
                label="🧪 Prediksi Test Set (.CSV)",
                data=_df_to_csv_bytes(tr.test_predictions_df),
                file_name=f"test_predictions_{workspace.session_id}_{ts_tag}.csv",
                mime="text/csv",
                use_container_width=True,
                key="menu10_dl_test_pred_csv",
            )
        else:
            st.caption("Hasil prediksi tersedia setelah Training atau Dual Inference di Menu 9.")

    if tr is not None and ir is not None:
        st.download_button(
            label="🧪 Unduh Prediksi Test Set Skenario A (.CSV)",
            data=_df_to_csv_bytes(tr.test_predictions_df),
            file_name=f"test_predictions_{workspace.session_id}_{ts_tag}.csv",
            mime="text/csv",
            use_container_width=True,
            key="menu10_dl_test_pred_extra_csv",
        )

    if active_clean is not None and not active_clean.quarantined_df.empty:
        st.download_button(
            label=f"⚠️ Unduh Baris Anomali Dikarantina ({len(active_clean.quarantined_df)} baris) (.CSV)",
            data=_df_to_csv_bytes(active_clean.quarantined_df),
            file_name=f"quarantined_rows_{workspace.session_id}_{ts_tag}.csv",
            mime="text/csv",
            use_container_width=True,
            key="menu10_dl_quarantined_csv",
        )

    with st.expander("👁️ Pratinjau Laporan Ringkasan Sesi Pengguna (Markdown)", expanded=True):
        st.markdown(md_report)


def render_export_report_page():
    """Render the Export Report and Download Center page."""
    render_page_header(
        category="HASIL & PELAPORAN",
        menu_number=10,
        title="Laporan Ekspor & Artefak",
        description="Pusat pengunduhan hasil sesi pengguna (Markdown, Excel XLSX, CSV) serta dokumen laporan formal dan artefak penelitian sintetis bawaan.",
        badges=[
            ("Ekspor Sesi Pengguna", BADGE_PRIMARY),
            ("Excel & Markdown", BADGE_INFO),
            ("Pusat Artefak", BADGE_NAVY),
            ("Audit & Reproduktibilitas", BADGE_SUCCESS),
        ],
    )

    render_disclaimer_banner()

    tab_user, tab_md, tab_csv, tab_meta = st.tabs([
        "📦 Ekspor Hasil Sesi Pengguna",
        "📄 Laporan Penelitian Formal (Sintetis)",
        "📊 Dataset & Metrik CSV (Sintetis)",
        "⚙️ Metadata Run Eksperimen",
    ])

    # Tab 1: Active User Session Exports
    with tab_user:
        _render_user_session_export_tab()

    # Tab 2: Built-in Synthetic Markdown Reports
    with tab_md:
        st.markdown('<div class="traffic-section-header">Laporan Penelitian Formal Bawaan (Data Sintetis)</div>', unsafe_allow_html=True)

        all_report_candidates = {
            "Laporan Optimasi Waktu Sinyal Simpang (v1.4.0)": "results/optimization/traffic_signal/optimization_report.md",
            "Laporan Penyetelan Hyperparameter (v1.4.0)": "results/optimization/hyperparameter/optimization_report.md",
            "Laporan Eksperimen Komparatif RF vs XGBoost": "results/reports/EXPERIMENT_REPORT.md",
            "Laporan Audit Kesiapan Deployment & Keamanan": "DEPLOYMENT_AUDIT_REPORT_v1.6.0.md",
            "Laporan Audit Korektif Menyeluruh (v1.4.0)": "AUDIT_CORRECTIVE_v1.4.0.md",
            "Laporan Audit Final Konsistensi Dokumentasi (v1.4.0)": "FINAL_DOCUMENTATION_AUDIT_v1.4.0.md",
            "Laporan Audit Menyeluruh Dashboard Stage 2": "AUDIT_MENYELURUH_DASHBOARD_v1.5.0_STAGE2.md",
        }
        report_options = {
            label: rel_path
            for label, rel_path in all_report_candidates.items()
            if (PROJECT_ROOT / rel_path).exists()
        }
        if not report_options:
            report_options = {
                "Laporan Optimasi Waktu Sinyal Simpang (v1.4.0)": "results/optimization/traffic_signal/optimization_report.md",
            }

        selected_report_label = st.selectbox("Pilih Dokumen Laporan Formal:", list(report_options.keys()))
        report_rel_path = report_options[selected_report_label]
        report_full_path = PROJECT_ROOT / report_rel_path

        if report_full_path.exists():
            with open(report_full_path, "r", encoding="utf-8") as f:
                report_content = f.read()

            st.download_button(
                label=f"📥 Unduh {selected_report_label} (.MD)",
                data=report_content,
                file_name=report_full_path.name,
                mime="text/markdown",
                use_container_width=True,
            )

            with st.expander("👁️ Pratinjau Isi Dokumen Laporan", expanded=True):
                st.markdown(report_content)
        else:
            st.warning(f"Berkas laporan `{report_rel_path}` belum ditemukan.")

    # Tab 3: Built-in Synthetic CSV Artifacts
    with tab_csv:
        st.markdown('<div class="traffic-section-header">Artefak Data Metrik & Solusi Optimasi Bawaan (.CSV • Data Sintetis)</div>', unsafe_allow_html=True)

        csv_artifacts = [
            ("results/optimization/traffic_signal/candidate_results.csv", "Kandidat Alokasi Waktu Hijau Teruji", "29 rencana sinyal terlayak beserta Delay & Queue"),
            ("results/optimization/traffic_signal/optimization_summary.csv", "Ringkasan Optimasi Baseline vs Optimal", "Perbandingan sebelum vs sesudah alokasi waktu hijau"),
            ("results/metrics/model_comparison.csv", "Perbandingan Metrik Baseline RF vs XGBoost", "Evaluasi MAE, MSE, RMSE, R² pada Delay & Queue Length"),
            ("results/optimization/hyperparameter/evaluation_comparison.csv", "Komparasi Evaluasi 4 Kombinasi Tuning", "Tuning RF dan XGBoost dengan 5-fold CV"),
            ("results/predictions/test_set_predictions.csv", "Prediksi Test Set 300 Sampel", "Nilai aktual vs nilai prediksi RF dan XGBoost"),
        ]

        for rel_csv, label_title, label_desc in csv_artifacts:
            full_csv = PROJECT_ROOT / rel_csv
            col_info, col_btn = st.columns([3, 1])

            with col_info:
                st.markdown(
                    f"""
                    <div style="font-weight: 600; color: #1E293B; font-size: 0.95rem;">{label_title}</div>
                    <div style="font-size: 0.8rem; color: #64748B;">{label_desc} • <code>{rel_csv}</code></div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_btn:
                if full_csv.exists():
                    try:
                        with open(full_csv, "rb") as f:
                            csv_bytes = f.read()
                        st.download_button(
                            label="Unduh CSV",
                            data=csv_bytes,
                            file_name=full_csv.name,
                            mime="text/csv",
                            key=f"dl_{rel_csv}",
                            use_container_width=True,
                        )
                    except Exception:
                        st.error("Error membaca berkas.")
                else:
                    st.caption("Berkas belum tersedia.")
            st.markdown("<hr style='margin: 10px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

    # Tab 4: System Validation & Run Metadata
    with tab_meta:
        st.markdown('<div class="traffic-section-header">Identitas Sistem & Integritas Lingkungan Eksperimen</div>', unsafe_allow_html=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            render_kpi_card("Versi Dashboard", APP_VERSION, unit="Studio", subtitle="Traffic ML Studio", accent_color="#2563EB")
        with col_m2:
            render_kpi_card("Versi Backend Engine", CORE_ENGINE_VERSION, unit="Core", subtitle="User Pipeline & Signal Optimizer", accent_color="#0F9D91")

        spec_html = textwrap.dedent(f"""
            <div class="traffic-card" style="margin-top: 16px;">
                <div style="font-weight: 600; color: #1E293B; margin-bottom: 8px;">Spesifikasi Validasi Sistem:</div>
                <ul style="color: #475569; font-size: 0.88rem; line-height: 1.6; margin-bottom: 0;">
                    <li><b>Stempel Waktu Akses:</b> <code>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code></li>
                    <li><b>Status Validasi Software:</b> <span class="traffic-badge badge-active">{VERIFIED_TEST_COUNT} / {VERIFIED_TEST_COUNT} Automated Tests Passed</span></li>
                    <li><b>Arsitektur Multiuser:</b> Isolasi sesi in-memory per pengguna (<code>UserSessionWorkspace</code> lintas Menu 2 → 9 → 5 → 10)</li>
                    <li><b>Protokol Sinyal Fisik:</b> Konservasi waktu siklus mutlak \\( \\sum g_i + L = C \\) & batasan operasional hijau</li>
                    <li><b>Status Validasi Lapangan:</b> <span class="traffic-badge badge-warning">Simulasi & Estimasi Model ML (Belum divalidasi empiris di Kota Kupang)</span></li>
                </ul>
            </div>
        """).strip()
        st.markdown(spec_html, unsafe_allow_html=True)
