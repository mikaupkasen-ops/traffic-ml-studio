"""Cross-Menu Integration Tests for Traffic ML Studio v1.6.4 (Siklus 3).

Covers all 18 mandatory verification scenarios for the single-upload workflow:
Menu 2 (Dataset Explorer & Manual Mapping) -> Menu 9 (Scenario A/B/C & Dual Inference)
-> Menu 5 (Isolated User Evaluation) -> Menu 10 (Session Export MD/CSV/XLSX).
"""

from pathlib import Path
import hashlib
import io
from types import SimpleNamespace
import numpy as np
import openpyxl
import pandas as pd
import pytest

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from prediction.prediction_engine import TrafficPredictionEngine
from ui.components import (
    APP_VERSION,
    CORE_ENGINE_VERSION,
    VERIFIED_TEST_COUNT,
    validate_and_load_uploaded_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakeUpload:
    """In-memory mock mimicking Streamlit UploadedFile."""

    def __init__(self, name: str, payload: bytes):
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


def _make_labeled_df(n: int = 80, seed: int = 42, custom_cols: bool = False) -> pd.DataFrame:
    """Build a deterministic physically valid labeled traffic dataset."""
    rng = np.random.default_rng(seed)
    cycle = rng.choice([80.0, 90.0, 100.0, 120.0], size=n)
    green = np.round(cycle * rng.uniform(0.30, 0.55, size=n), 1)
    lost = 8.0
    red = np.round(cycle - green - lost, 1)
    green_ratio = np.round(green / cycle, 4)
    lanes = rng.choice([2, 3], size=n)
    capacity = np.round(lanes * 1650.0 * green_ratio, 1)
    ds = np.round(rng.uniform(0.35, 1.10, size=n), 3)
    volume = np.round(capacity * ds, 1)

    delay = np.round(12.0 + 38.0 * (ds ** 2) + 0.15 * red + rng.normal(0, 1.5, size=n), 2)
    delay = np.clip(delay, 2.0, None)
    queue = np.round(8.0 + 95.0 * (ds ** 2) + 0.02 * volume + rng.normal(0, 3.0, size=n), 2)
    queue = np.clip(queue, 1.0, None)

    if custom_cols:
        return pd.DataFrame({
            "ID_Simpang": [f"KPG-{i:03d}" for i in range(n)],
            "Arus_Q": volume,
            "Kap_Pendekat": capacity,
            "Rasio_VC": ds,
            "Siklus_Total": cycle,
            "Hijau_Aktif": green,
            "Merah_Aktif": red,
            "Lamda_G_C": green_ratio,
            "Lajur_N": lanes,
            "Tunda_Detik": delay,
            "Antre_Meter": queue,
        })

    return pd.DataFrame({
        "Nama_Simpang": [f"Simpang_{i % 4}" for i in range(n)],
        "Traffic_Volume": volume,
        "Capacity": capacity,
        "Degree_of_Saturation": ds,
        "Cycle_Time": cycle,
        "Effective_Green_Time": green,
        "Red_Time": red,
        "Green_Ratio": green_ratio,
        "Approach_Lanes": lanes,
        "Delay": delay,
        "Queue_Length": queue,
    })


def _make_unlabeled_df(n: int = 12, seed: int = 7) -> pd.DataFrame:
    df = _make_labeled_df(n=n, seed=seed)
    return df.drop(columns=["Delay", "Queue_Length"])


def _snapshot_saved_models() -> dict:
    models_dir = PROJECT_ROOT / "saved_models"
    snap = {}
    for p in sorted(models_dir.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[str(p.relative_to(models_dir))] = (p.stat().st_size, h)
    return snap


@pytest.fixture(scope="module")
def shared_engine() -> TrafficPredictionEngine:
    return TrafficPredictionEngine(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "predictions_output",
    )


@pytest.fixture(scope="module")
def pipeline(shared_engine: TrafficPredictionEngine) -> UserDatasetPipeline:
    return UserDatasetPipeline(pretrained_engine=shared_engine, n_estimators=30, random_state=42)


# 1. Upload dataset di Menu 2 (CSV regional ID & Excel XLSX)
def test_01_menu2_upload_csv_and_xlsx_via_shared_validator():
    df_src = _make_labeled_df(n=20, seed=11)

    # Semicolon + comma decimal CSV (Indonesian Excel format)
    csv_id = df_src.to_csv(index=False, sep=";", decimal=",").encode("utf-8")
    df_csv, err_csv = validate_and_load_uploaded_dataframe(_FakeUpload("menu2_id.csv", csv_id))
    assert err_csv is None
    assert df_csv is not None
    assert len(df_csv) == 20
    assert pd.api.types.is_numeric_dtype(df_csv["Degree_of_Saturation"])
    assert pd.api.types.is_numeric_dtype(df_csv["Delay"])

    # Excel XLSX
    xlsx_buf = io.BytesIO()
    df_src.to_excel(xlsx_buf, index=False, engine="openpyxl")
    df_xlsx, err_xlsx = validate_and_load_uploaded_dataframe(_FakeUpload("menu2_data.xlsx", xlsx_buf.getvalue()))
    assert err_xlsx is None
    assert df_xlsx is not None
    assert df_xlsx.shape == df_src.shape


# 2. Pemetaan kolom manual & penyelesaian ambiguitas
def test_02_manual_column_mapping_and_ambiguity_confirmation(pipeline: UserDatasetPipeline):
    df_ambig = _make_labeled_df(n=45, seed=21)
    # Introduce second competing alias for Traffic_Volume -> triggers ambiguity
    df_ambig["volume"] = df_ambig["Traffic_Volume"] * 0.95
    ws = UserSessionWorkspace()

    # Without manual mapping, ambiguous column MUST NOT be silently auto-mapped
    analysis_before = pipeline.load_into_workspace(ws, df_ambig, dataset_name="ambig.csv")
    assert "Traffic_Volume" in analysis_before.ambiguous_columns
    assert analysis_before.scenario == "C_INCOMPATIBLE_SCHEMA"

    # With explicit manual mapping confirmation from Menu 2
    manual_map = {"Traffic_Volume": "Traffic_Volume"}
    analysis_after = pipeline.load_into_workspace(
        ws, df_ambig, dataset_name="ambig.csv", manual_mapping=manual_map
    )
    assert not analysis_after.ambiguous_columns
    assert analysis_after.scenario == "A_TRAINING_AND_EVALUATION"
    assert ws.manual_mapping == manual_map


# 3. Penyimpanan ke UserSessionWorkspace menjaga data mentah tetap utuh
def test_03_workspace_stores_raw_mapped_and_cleaning_preview(pipeline: UserDatasetPipeline):
    df_custom = _make_labeled_df(n=50, seed=31, custom_cols=True)
    raw_cols_before = list(df_custom.columns)
    manual_map = {
        "Traffic_Volume": "Arus_Q",
        "Capacity": "Kap_Pendekat",
        "Degree_of_Saturation": "Rasio_VC",
        "Cycle_Time": "Siklus_Total",
        "Effective_Green_Time": "Hijau_Aktif",
        "Red_Time": "Merah_Aktif",
        "Green_Ratio": "Lamda_G_C",
        "Approach_Lanes": "Lajur_N",
        "Delay": "Tunda_Detik",
        "Queue_Length": "Antre_Meter",
    }
    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(
        ws, df_custom, dataset_name="custom_kupang.csv", manual_mapping=manual_map, source_label="Eksternal (Menu 2)"
    )

    assert analysis.scenario == "A_TRAINING_AND_EVALUATION"
    assert list(ws.active_raw_df.columns) == raw_cols_before  # Raw data untouched
    assert "Traffic_Volume" in ws.active_mapped_df.columns
    assert "Delay" in ws.active_mapped_df.columns
    assert ws.cleaning_preview_report is not None
    assert ws.cleaning_preview_report.initial_rows == 50
    assert "ID_Simpang" in ws.cleaning_preview_report.metadata_columns_excluded


# 4. Pembacaan dataset yang sama di Menu 9 tanpa upload ulang
def test_04_menu9_reads_same_workspace_without_reupload(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=60, seed=41)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="single_upload_m2.csv", source_label="Eksternal (Menu 2)")

    # Menu 9 invokes training using existing workspace WITHOUT passing df again
    tr = pipeline.run_scenario_a_training(workspace=ws, missing_strategy="drop", test_size=0.20)
    assert tr.dataset_name == "single_upload_m2.csv"
    assert tr.n_train + tr.n_test == 60


# 5. Training Random Forest (Skenario A)
def test_05_scenario_a_trains_random_forest(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=65, seed=51)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="rf_train.csv")
    tr = pipeline.run_scenario_a_training(workspace=ws)

    assert ("random_forest", "Delay") in tr.models
    assert ("random_forest", "Queue_Length") in tr.models
    rf_rows = tr.evaluation_df[tr.evaluation_df["Model"] == "Random Forest"]
    assert set(rf_rows["Target"]) == {"Delay", "Queue_Length"}
    assert (rf_rows["RMSE"] >= 0).all()


# 6. Training XGBoost (Skenario A) pada test set identik
def test_06_scenario_a_trains_xgboost(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=65, seed=61)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="xgb_train.csv")
    tr = pipeline.run_scenario_a_training(workspace=ws)

    assert ("xgboost", "Delay") in tr.models
    assert ("xgboost", "Queue_Length") in tr.models
    xgb_rows = tr.evaluation_df[tr.evaluation_df["Model"] == "XGBoost"]
    rf_rows = tr.evaluation_df[tr.evaluation_df["Model"] == "Random Forest"]
    assert set(xgb_rows["Target"]) == {"Delay", "Queue_Length"}
    assert list(xgb_rows["Test_Samples"]) == list(rf_rows["Test_Samples"])


# 7. Model sesi tetap tersedia setelah rerun (tidak terhapus saat load_into_workspace ulang dengan dataset sama)
def test_07_session_models_persist_across_rerun(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=55, seed=71)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="persist_rerun.csv")
    tr_original = pipeline.run_scenario_a_training(workspace=ws)

    # Simulate Streamlit rerun navigating back to Menu 2 or Menu 9 with same dataset & mapping
    pipeline.load_into_workspace(ws, df_user, dataset_name="persist_rerun.csv")
    assert ws.training_result is tr_original
    assert ("random_forest", "Delay") in ws.training_result.models
    assert ("xgboost", "Queue_Length") in ws.training_result.models


# 8. Menu 5 membaca hasil evaluasi yang sama dari UserSessionWorkspace
def test_08_menu5_reads_exact_user_evaluation_from_workspace(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=60, seed=81)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="eval_sync.csv")
    tr = pipeline.run_scenario_a_training(workspace=ws)

    # Menu 5 reads workspace.training_result directly
    assert ws.training_result is not None
    assert ws.training_result.dataset_name == "eval_sync.csv"
    assert ws.training_result.evaluation_df.equals(tr.evaluation_df)
    assert {"Actual_Delay", "Predicted_Delay_RF", "Predicted_Delay_XGB"}.issubset(
        set(ws.training_result.test_predictions_df.columns)
    )
    assert {"Actual_Queue_Length", "Predicted_Queue_Length_RF", "Predicted_Queue_Length_XGB"}.issubset(
        set(ws.training_result.test_predictions_df.columns)
    )


# 9. Menu 10 mengekspor hasil yang sama (Markdown, CSV, dan multi-sheet Excel XLSX)
def test_09_menu10_exports_exact_session_markdown_csv_and_excel(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=60, seed=91)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="export_sync.csv")
    tr = pipeline.run_scenario_a_training(workspace=ws)
    ir = pipeline.run_scenario_b_dual_inference(workspace=ws, model_source="user_session_trained")

    md = pipeline.build_session_report_markdown(ws)
    assert "export_sync.csv" in md
    assert ws.session_id in md
    assert "Random Forest" in md and "XGBoost" in md
    assert "Laporan Pembersihan" in md

    xlsx_bytes = pipeline.build_session_export_excel_bytes(ws)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Metadata_Sesi" in wb.sheetnames
    assert "Laporan_Pembersihan" in wb.sheetnames
    assert "Evaluasi_RF_XGB" in wb.sheetnames
    assert "Prediksi_Test_Set" in wb.sheetnames
    assert "Hasil_Dual_Inference" in wb.sheetnames

    # Verify exact row counts match workspace
    df_eval_xl = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name="Evaluasi_RF_XGB")
    assert len(df_eval_xl) == len(tr.evaluation_df)
    df_inf_xl = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name="Hasil_Dual_Inference")
    assert len(df_inf_xl) == len(ir.results_df)


# 10. Dataset tanpa target (Skenario B)
def test_10_unlabeled_dataset_scenario_b_dual_inference(pipeline: UserDatasetPipeline):
    df_unlabeled = _make_unlabeled_df(n=15, seed=101)
    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_unlabeled, dataset_name="unlabeled_m2.csv")
    assert analysis.scenario == "B_INFERENCE_ONLY"
    assert ws.training_result is None

    dual_res = pipeline.run_scenario_b_dual_inference(workspace=ws, model_source="pretrained_synthetic")
    assert len(dual_res.results_df) == 15
    assert "Predicted_Delay_RF" in dual_res.results_df.columns
    assert "Predicted_Delay_XGB" in dual_res.results_df.columns
    assert "Predicted_Queue_Length_RF" in dual_res.results_df.columns
    assert "Predicted_Queue_Length_XGB" in dual_res.results_df.columns
    # Synthetic model warning must be present, and no fake accuracy training_result
    assert any("sintetis" in w.lower() for w in dual_res.warnings)
    assert ws.training_result is None


# 11. Dataset tidak kompatibel (Skenario C)
def test_11_incompatible_dataset_scenario_c_safe_stop(pipeline: UserDatasetPipeline):
    df_bad = pd.DataFrame({
        "Jalan": ["Jl. El Tari", "Jl. Sudirman"],
        "Traffic_Volume": [700, 900],
        "Capacity": [1400, 1500],
    })
    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_bad, dataset_name="broken.csv")

    assert analysis.scenario == "C_INCOMPATIBLE_SCHEMA"
    assert len(analysis.missing_features) == 6
    assert len(analysis.fix_recommendations) >= 1
    with pytest.raises(ValueError):
        pipeline.run_scenario_a_training(workspace=ws)


# 12. Isolasi dua sesi pengguna independen lintas Menu 2/9/5/10
def test_12_multiuser_isolation_across_menu_2_9_5_10(pipeline: UserDatasetPipeline):
    ws_a = UserSessionWorkspace()
    ws_b = UserSessionWorkspace()
    assert ws_a.session_id != ws_b.session_id

    df_a = _make_labeled_df(n=55, seed=121)
    df_b = _make_unlabeled_df(n=10, seed=122)

    pipeline.load_into_workspace(ws_a, df_a, dataset_name="dosen_A_labeled.csv")
    pipeline.run_scenario_a_training(workspace=ws_a)

    pipeline.load_into_workspace(ws_b, df_b, dataset_name="dosen_B_unlabeled.csv")
    pipeline.run_scenario_b_dual_inference(workspace=ws_b, model_source="pretrained_synthetic")

    assert ws_a.active_dataset_name == "dosen_A_labeled.csv"
    assert ws_b.active_dataset_name == "dosen_B_unlabeled.csv"
    assert ws_a.training_result is not None
    assert ws_b.training_result is None
    assert ws_a.inference_result is None
    assert ws_b.inference_result is not None

    md_a = pipeline.build_session_report_markdown(ws_a)
    md_b = pipeline.build_session_report_markdown(ws_b)
    assert "dosen_A_labeled.csv" in md_a and "dosen_B_unlabeled.csv" not in md_a
    assert "dosen_B_unlabeled.csv" in md_b and "dosen_A_labeled.csv" not in md_b


# 13. Reset sesi hanya membersihkan satu sesi pengguna tanpa mengganggu sesi lain
def test_13_reset_session_clears_only_target_user(pipeline: UserDatasetPipeline):
    ws_a = UserSessionWorkspace()
    ws_b = UserSessionWorkspace()

    pipeline.load_into_workspace(ws_a, _make_labeled_df(n=50, seed=131), dataset_name="userA.csv")
    pipeline.run_scenario_a_training(workspace=ws_a)
    pipeline.load_into_workspace(ws_b, _make_labeled_df(n=50, seed=132), dataset_name="userB.csv")
    pipeline.run_scenario_a_training(workspace=ws_b)

    ws_a.clear()
    assert ws_a.active_raw_df is None
    assert ws_a.training_result is None
    assert ws_a.history == []

    # User B remains completely unaffected
    assert ws_b.active_dataset_name == "userB.csv"
    assert ws_b.training_result is not None
    assert len(ws_b.history) >= 1


# 14. Alur spinner / status training selesai bersih tanpa macet & tanpa loop retraining
def test_14_training_spinner_status_completes_without_rerun_loop():
    src = (PROJECT_ROOT / "ui" / "batch_prediction_view.py").read_text(encoding="utf-8")
    # Scenario A training must use st.status(... state="complete") instead of stuck st.spinner
    assert "with st.status(" in src
    assert 'state="complete"' in src
    assert "with st.spinner(" not in src

    # Ensure no st.rerun() inside Scenario A training block (prevents accidental retraining loop)
    train_block_start = src.index("menu9_train_scenario_a_btn")
    train_block_end = src.index("# Display Scenario A Evaluation Results")
    train_block = src[train_block_start:train_block_end]
    assert "st.rerun()" not in train_block


# 15. Ekspor tanpa model terlatih tetap berjalan bersih
def test_15_export_without_trained_model_graceful(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_unlabeled_df(n=8, seed=151), dataset_name="preview_only.csv")

    assert ws.training_result is None
    assert ws.inference_result is None

    md = pipeline.build_session_report_markdown(ws)
    assert "preview_only.csv" in md
    assert "Laporan Pembersihan" in md
    assert "Belum ada proses training" in md

    xlsx_bytes = pipeline.build_session_export_excel_bytes(ws)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert set(wb.sheetnames) == {"Metadata_Sesi", "Laporan_Pembersihan"}


# 16. Ekspor dengan model terlatih & dual inference memuat semua peringatan ilmiah
def test_16_export_with_trained_model_and_dual_inference_complete(pipeline: UserDatasetPipeline):
    df_user = _make_labeled_df(n=55, seed=161)
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_user, dataset_name="full_export_test.csv")
    pipeline.run_scenario_a_training(workspace=ws)
    pipeline.run_scenario_b_dual_inference(workspace=ws, model_source="pretrained_synthetic")

    md = pipeline.build_session_report_markdown(ws)
    assert "Identitas Sumber Dataset" in md
    assert "Waktu Ekspor Laporan" in md
    assert "Catatan Integritas Ilmiah" in md
    assert "tidak diklaim sebagai model tervalidasi empiris lapangan" in md
    assert "Skenario A" in md
    assert "Skenario B" in md
    assert "sintetis" in md.lower()


# 17. Pemisahan tegas evaluasi sintetis vs dataset pengguna + penghapusan label statis 117/117
def test_17_strict_separation_synthetic_vs_user_evaluation_and_dynamic_metadata():
    eval_src = (PROJECT_ROOT / "ui" / "model_evaluation.py").read_text(encoding="utf-8")
    assert "Evaluasi Model Bawaan (Data Sintetis)" in eval_src
    assert "Evaluasi Dataset Pengguna" in eval_src
    assert "get_user_session_workspace" in eval_src

    comp_src = (PROJECT_ROOT / "ui" / "components.py").read_text(encoding="utf-8")
    export_src = (PROJECT_ROOT / "ui" / "export_report_view.py").read_text(encoding="utf-8")
    assert "117" not in comp_src
    assert "117" not in export_src
    assert APP_VERSION.startswith("v1.")
    assert CORE_ENGINE_VERSION == APP_VERSION
    assert VERIFIED_TEST_COUNT >= 208


# 18. Tidak ada mutasi ke saved_models/ selama alur lintas menu
def test_18_saved_models_zero_mutation_end_to_end(pipeline: UserDatasetPipeline):
    before = _snapshot_saved_models()

    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_labeled_df(n=55, seed=181), dataset_name="no_mutate.csv")
    pipeline.run_scenario_a_training(workspace=ws)
    pipeline.run_scenario_b_dual_inference(workspace=ws, model_source="user_session_trained")
    pipeline.run_scenario_b_dual_inference(workspace=ws, model_source="pretrained_synthetic")
    _ = pipeline.build_session_report_markdown(ws)
    _ = pipeline.build_session_export_excel_bytes(ws)

    after = _snapshot_saved_models()
    assert before == after
