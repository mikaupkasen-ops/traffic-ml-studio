"""Batch Prediction and History View for Traffic ML Studio (Menu 9)."""

from datetime import datetime
from pathlib import Path
import io
import pandas as pd
import streamlit as st

from dataset.schema_mapper import apply_mapping, generate_compatibility_report
from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    MAX_UPLOAD_SIZE_MB,
    get_shared_prediction_engine,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
    validate_and_load_uploaded_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_prediction_engine() -> TrafficPredictionEngine:
    """Return shared cached TrafficPredictionEngine instance."""
    return get_shared_prediction_engine()


def render_batch_prediction_page():
    """Render the Batch Prediction and Inference History page."""
    render_page_header(
        category="HASIL & PELAPORAN",
        menu_number=9,
        title="Prediksi Batch & Riwayat",
        description="Inferensi massal multi-baris dari berkas CSV multi-persimpangan secara otomatis menggunakan TrafficPredictionEngine.",
        badges=[
            ("Inferensi Batch", BADGE_PRIMARY),
            ("Multi-Baris CSV", BADGE_NAVY),
            ("Riwayat Inferensi", BADGE_INFO),
        ],
    )

    render_disclaimer_banner()

    engine = get_prediction_engine()

    # Session state for tracking prediction history
    if "batch_history" not in st.session_state:
        st.session_state["batch_history"] = []

    # 1. Pilihan Model untuk Batch
    st.markdown('<div class="traffic-section-header">1. Pemilihan Algoritma Model Inferensi</div>', unsafe_allow_html=True)
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        model_name = st.selectbox(
            "Algoritma Model:",
            ["random_forest", "xgboost"],
            format_func=lambda x: "Random Forest Regressor" if x == "random_forest" else "XGBoost Regressor",
        )
    with col_m2:
        model_variant = st.selectbox(
            "Varian Model:",
            ["Baseline", "Optimized"],
            help="Baseline: model default. Optimized: model hasil hyperparameter tuning.",
        )

    model_key = f"{model_name}_optimized" if model_variant == "Optimized" else model_name

    # 2. Upload File CSV / Excel
    st.markdown('<div class="traffic-section-header">2. Unggah Berkas Dataset Input (CSV / Excel)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        f"Pilih Berkas CSV atau Excel untuk Batch Prediction (Maks. {MAX_UPLOAD_SIZE_MB} MB):",
        type=["csv", "xlsx", "xls"],
        help="Berkas diproses secara terisolasi di memori sesi Anda (tidak disimpan permanen di server) dan harus memuat 8 fitur input fisik atau nama kolom alias yang didukung.",
    )

    st.caption("Atau gunakan berkas konfigurasi sampel bawaan:")
    use_sample = st.button("Gunakan Contoh Bawaan: dataset/sample_intersection.csv")

    df_input = None
    input_source_name = ""

    if uploaded_file is not None:
        df_loaded, load_err = validate_and_load_uploaded_dataframe(
            uploaded_file,
            allowed_extensions=(".csv", ".xlsx", ".xls"),
        )
        if load_err:
            st.error(load_err)
            return
        df_input = df_loaded
        input_source_name = uploaded_file.name
        st.session_state["batch_use_sample"] = False
    elif use_sample:
        st.session_state["batch_use_sample"] = True

    if df_input is None and st.session_state.get("batch_use_sample"):
        sample_path = PROJECT_ROOT / "dataset" / "sample_intersection.csv"
        if sample_path.exists():
            df_input = pd.read_csv(sample_path)
            input_source_name = "sample_intersection.csv"
        else:
            st.error("Berkas `sample_intersection.csv` tidak ditemukan.")
            return

    if df_input is not None:
        st.markdown(f"**Pratinjau Data Input (`{input_source_name}` • {len(df_input):,} Baris):**")
        st.dataframe(df_input.head(10), use_container_width=True)

        # Check feature compatibility for batch inference (targets are optional for inference)
        compat = generate_compatibility_report(df_input, dataset_name=input_source_name)
        missing_features = compat.get("missing_features", [])
        ambiguous_cols = compat.get("ambiguous_columns", {})
        col_mapping = compat.get("mapping", {})

        if ambiguous_cols:
            st.error(
                f"⚠️ Ditemukan kolom ambigu pada dataset: {ambiguous_cols}. "
                "Harap perjelas nama kolom sebelum menjalankan inferensi.",
                icon="❌",
            )
            return
        if missing_features:
            st.error(
                f"⚠️ Dataset belum memiliki seluruh 8 fitur fisik wajib. "
                f"Fitur yang belum ditemukan: {missing_features}. "
                "Harap lengkapi kolom file sebelum melanjutkan.",
                icon="❌",
            )
            return

        status_label = compat.get("status", "INFERENCE READY")
        if status_label == "NOT COMPATIBLE":
            status_label = "INFERENCE READY (8/8 Fitur Fisik Lengkap)"
        st.success(f"✅ Skema data siap untuk inferensi batch ({status_label}). Seluruh 8 fitur fisik terpetakan.")

        # 3. Eksekusi Batch Prediction (strictly in-memory per user session; export_csv=False)
        st.markdown('<div class="traffic-section-header">3. Eksekusi Inferensi Batch</div>', unsafe_allow_html=True)
        if st.button("Jalankan Batch Prediction", type="primary", use_container_width=True):
            try:
                with st.spinner(f"Mengeksekusi inferensi batch untuk {len(df_input):,} baris data..."):
                    df_mapped = apply_mapping(df_input, col_mapping) if col_mapping else df_input.copy()
                    df_result = engine.predict_batch(
                        input_data=df_mapped,
                        model_name=model_key,
                        targets=["Delay", "Queue_Length"],
                        export_csv=False,
                    )

                st.session_state["last_batch_result"] = df_result

                # Record in history
                st.session_state["batch_history"].append({
                    "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Sumber": input_source_name,
                    "Model": model_key.upper(),
                    "Jumlah Baris": len(df_result),
                    "Rata-rata Delay (s)": round(float(df_result["Predicted_Delay"].mean()), 2) if "Predicted_Delay" in df_result else 0.0,
                    "Rata-rata Queue (m)": round(float(df_result["Predicted_Queue_Length"].mean()), 2) if "Predicted_Queue_Length" in df_result else 0.0,
                })

                st.success(f"Inferensi batch selesai! {len(df_result)} baris berhasil diprediksi.")

            except Exception as e:
                st.error(f"Gagal mengeksekusi batch prediction: {e}")

    # Display Current Batch Results
    df_batch_res = st.session_state.get("last_batch_result")
    if df_batch_res is not None:
        st.markdown('<div class="traffic-section-header">4. Hasil Prediksi Batch</div>', unsafe_allow_html=True)

        # Batch KPI summary
        col_b1, col_b2, col_b3, col_b4 = st.columns(4)
        with col_b1:
            render_kpi_card("Total Baris", f"{len(df_batch_res)}", unit="baris", subtitle="Data terprediksi", accent_color="#142D4E")
        with col_b2:
            m_delay = df_batch_res["Predicted_Delay"].mean() if "Predicted_Delay" in df_batch_res else 0.0
            render_kpi_card("Rata-rata Delay", f"{m_delay:.2f}", unit="s/smp", subtitle="Mean Delay", accent_color="#2563EB")
        with col_b3:
            m_queue = df_batch_res["Predicted_Queue_Length"].mean() if "Predicted_Queue_Length" in df_batch_res else 0.0
            render_kpi_card("Rata-rata Queue", f"{m_queue:.2f}", unit="m", subtitle="Mean Queue", accent_color="#0F9D91")
        with col_b4:
            render_kpi_card("Model Inferensi", model_key.upper(), unit="", subtitle="Engine active", accent_color="#16A34A")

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

        # Download button for batch result
        csv_buffer = io.StringIO()
        df_filtered.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Unduh Hasil Prediksi Batch (.CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 5. History Table
    if st.session_state["batch_history"]:
        st.markdown('<div class="traffic-section-header">5. Riwayat Eksekusi Inferensi Batch (Sesi Aktif)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state["batch_history"]), use_container_width=True, hide_index=True)
