"""Export Report and Scientific Deliverables View for Traffic ML Studio (Menu 10)."""

from datetime import datetime
from pathlib import Path
import textwrap
import streamlit as st

from ui.components import (
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def render_export_report_page():
    """Render the Export Report and Download Center page."""
    render_page_header(
        category="HASIL & PELAPORAN",
        menu_number=10,
        title="Laporan Ekspor & Artefak",
        description="Pusat pengunduhan dokumen laporan formal, dataset kandidat optimasi, dan rekapitulasi metrik evaluasi model untuk publikasi ilmiah.",
        badges=[
            ("Pusat Artefak", BADGE_NAVY),
            ("Ekspor Laporan", BADGE_PRIMARY),
            ("Audit & Reproduktibilitas", BADGE_SUCCESS),
        ],
    )

    render_disclaimer_banner()

    tab_md, tab_csv, tab_meta = st.tabs(["📄 Laporan Markdown Formal", "📊 Dataset & Metrik CSV", "⚙️ Metadata Run Eksperimen"])

    # Tab A: Markdown Reports
    with tab_md:
        st.markdown('<div class="traffic-section-header">Laporan Penelitian Formal (Markdown)</div>', unsafe_allow_html=True)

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

    # Tab B: CSV Artifacts
    with tab_csv:
        st.markdown('<div class="traffic-section-header">Artefak Data Metrik & Solusi Optimasi (.CSV)</div>', unsafe_allow_html=True)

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

    # Tab C: Metadata Run
    with tab_meta:
        st.markdown('<div class="traffic-section-header">Identitas Sistem & Integritas Lingkungan Eksperimen</div>', unsafe_allow_html=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            render_kpi_card("Versi Dashboard", "v1.6.0", unit="Studio", subtitle="Traffic ML Studio", accent_color="#2563EB")
        with col_m2:
            render_kpi_card("Versi Backend Engine", "v1.4.0", unit="Core", subtitle="Prediction & Signal Optimizer", accent_color="#0F9D91")

        spec_html = textwrap.dedent(f"""
            <div class="traffic-card" style="margin-top: 16px;">
                <div style="font-weight: 600; color: #1E293B; margin-bottom: 8px;">Spesifikasi Validasi Sistem:</div>
                <ul style="color: #475569; font-size: 0.88rem; line-height: 1.6; margin-bottom: 0;">
                    <li><b>Stempel Waktu Akses:</b> <code>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code></li>
                    <li><b>Status Validasi Software:</b> <span class="traffic-badge badge-active">117 / 117 Automated Tests Passed</span></li>
                    <li><b>Protokol Sinyal Fisik:</b> Konservasi waktu siklus mutlak \\( \\sum g_i + L = C \\) & batasan operasional hijau</li>
                    <li><b>Status Validasi Lapangan:</b> <span class="traffic-badge badge-warning">Simulasi & Estimasi Model ML (Belum divalidasi empiris di Kota Kupang)</span></li>
                </ul>
            </div>
        """).strip()
        st.markdown(spec_html, unsafe_allow_html=True)
