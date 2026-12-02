"""Siklus 4 Production Readiness & Regression Test Suite for Traffic ML Studio v1.6.4.

Covers:
1. All 10 Excel (.xlsx) upload & parsing conditions (including multi-sheet selection,
   text-stored comma decimals, metadata isolation, manual mapping, missing values,
   incompatible schemas, and corrupted files).
2. Model Dropdown state synchronization & schema compatibility checks after Scenario A
   training, session reset, and incompatible new dataset upload.
3. Menu 7 interactive signal optimization multiuser disk-isolation verification.
"""

from pathlib import Path
import io
import numpy as np
import pandas as pd
import pytest

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from prediction.prediction_engine import TrafficPredictionEngine
from ui.batch_prediction_view import (
    check_session_model_compatibility,
    resolve_dual_inference_model_selection,
)
from ui.components import (
    inspect_excel_sheets,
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


def _build_traffic_df(n: int = 50, seed: int = 404, with_targets: bool = True, with_metadata: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cycle = rng.choice([80.0, 90.0, 100.0, 120.0], size=n)
    green = np.round(cycle * rng.uniform(0.32, 0.52, size=n), 1)
    red = np.round(cycle - green - 8.0, 1)
    gr = np.round(green / cycle, 4)
    lanes = rng.choice([2, 3], size=n)
    cap = np.round(lanes * 1650.0 * gr, 1)
    ds = np.round(rng.uniform(0.38, 1.08, size=n), 3)
    vol = np.round(cap * ds, 1)

    data = {}
    if with_metadata:
        data["Kode_Simpang"] = [f"KPG-{i:03d}" for i in range(n)]
        data["Nama_Jalan"] = [f"Jl. El Tari Segmen {i % 3 + 1}" for i in range(n)]

    data.update({
        "Traffic_Volume": vol,
        "Capacity": cap,
        "Degree_of_Saturation": ds,
        "Cycle_Time": cycle,
        "Effective_Green_Time": green,
        "Red_Time": red,
        "Green_Ratio": gr,
        "Approach_Lanes": lanes,
    })

    if with_targets:
        delay = np.round(13.0 + 37.0 * (ds ** 2) + 0.14 * red + rng.normal(0, 1.2, size=n), 2)
        queue = np.round(8.5 + 92.0 * (ds ** 2) + 0.02 * vol + rng.normal(0, 2.2, size=n), 2)
        data["Delay"] = np.clip(delay, 2.0, None)
        data["Queue_Length"] = np.clip(queue, 1.0, None)

    return pd.DataFrame(data)


def _df_to_xlsx_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


@pytest.fixture(scope="module")
def shared_engine() -> TrafficPredictionEngine:
    return TrafficPredictionEngine(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "predictions_output",
    )


@pytest.fixture(scope="module")
def pipeline(shared_engine: TrafficPredictionEngine) -> UserDatasetPipeline:
    return UserDatasetPipeline(pretrained_engine=shared_engine, n_estimators=25, random_state=42)


# =============================================================================
# EXCEL (.XLSX) 10-CONDITION VERIFICATION SUITE
# =============================================================================

def test_excel_01_valid_all_required_features(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=20, seed=1, with_targets=False)
    up = _FakeUpload("valid_8feat.xlsx", _df_to_xlsx_bytes({"Data": df_src}))
    sheets, err_s = inspect_excel_sheets(up)
    assert err_s is None and sheets == ["Data"]

    df_loaded, err = validate_and_load_uploaded_dataframe(up, sheet_name="Data")
    assert err is None and df_loaded is not None
    assert list(df_loaded.columns) == list(df_src.columns)
    assert len(df_loaded) == 20


def test_excel_02_with_targets_scenario_a_training(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=50, seed=2, with_targets=True)
    up = _FakeUpload("labeled.xlsx", _df_to_xlsx_bytes({"Sheet1": df_src}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_loaded, dataset_name="labeled.xlsx")
    assert analysis.scenario == "A_TRAINING_AND_EVALUATION"
    tr = pipeline.run_scenario_a_training(ws)
    assert set(tr.target_names) == {"Delay", "Queue_Length"}
    assert len(tr.evaluation_df) == 4  # RF + XGB for both targets


def test_excel_03_without_targets_scenario_b_dual_inference(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=12, seed=3, with_targets=False)
    up = _FakeUpload("unlabeled.xlsx", _df_to_xlsx_bytes({"Sheet1": df_src}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_loaded, dataset_name="unlabeled.xlsx")
    assert analysis.scenario == "B_INFERENCE_ONLY"
    res = pipeline.run_scenario_b_dual_inference(ws, model_source="pretrained_synthetic")
    assert len(res.results_df) == 12
    assert "Predicted_Delay_RF" in res.results_df.columns
    assert "Predicted_Delay_XGB" in res.results_df.columns


def test_excel_04_with_extra_metadata_excluded_from_features(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=45, seed=4, with_targets=True, with_metadata=True)
    up = _FakeUpload("with_meta.xlsx", _df_to_xlsx_bytes({"Survei": df_src}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_loaded, dataset_name="with_meta.xlsx")
    tr = pipeline.run_scenario_a_training(ws)
    assert "Kode_Simpang" in tr.cleaning_report.metadata_columns_excluded
    assert "Nama_Jalan" in tr.cleaning_report.metadata_columns_excluded
    assert "Kode_Simpang" not in tr.feature_names
    assert "Delay" not in tr.feature_names
    assert "Queue_Length" not in tr.feature_names


def test_excel_05_custom_columns_with_manual_mapping(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=45, seed=5, with_targets=True)
    rename_map = {
        "Traffic_Volume": "Q_Arus",
        "Capacity": "C_Kap",
        "Degree_of_Saturation": "Nilai_DS",
        "Cycle_Time": "Siklus_Detik",
        "Effective_Green_Time": "Hijau_Efektif",
        "Red_Time": "Merah_Detik",
        "Green_Ratio": "Rasio_G_C",
        "Approach_Lanes": "Jml_Lajur",
        "Delay": "Tundaan_Aktual",
        "Queue_Length": "Antrean_Aktual",
    }
    df_custom = df_src.rename(columns=rename_map)
    up = _FakeUpload("custom_cols.xlsx", _df_to_xlsx_bytes({"Custom": df_custom}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    manual_map = {std: raw for std, raw in rename_map.items()}
    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_loaded, dataset_name="custom_cols.xlsx", manual_mapping=manual_map)
    assert analysis.scenario == "A_TRAINING_AND_EVALUATION"
    tr = pipeline.run_scenario_a_training(ws)
    assert len(tr.feature_names) == 8
    assert set(tr.target_names) == {"Delay", "Queue_Length"}


def test_excel_06_with_missing_values_cleaning_report(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=50, seed=6, with_targets=True)
    df_src.loc[0, "Traffic_Volume"] = np.nan
    df_src.loc[1, "Capacity"] = np.nan
    df_src.loc[2, "Delay"] = np.nan  # Missing target must be dropped, never imputed
    up = _FakeUpload("missing_vals.xlsx", _df_to_xlsx_bytes({"Sheet1": df_src}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, df_loaded, dataset_name="missing_vals.xlsx")
    tr = pipeline.run_scenario_a_training(ws, missing_strategy="median")
    assert tr.cleaning_report.missing_values_before >= 3
    assert tr.cleaning_report.rows_dropped_missing >= 1  # Row with missing target dropped
    assert tr.cleaning_report.values_imputed >= 2  # Missing features imputed strictly via X_train stats


def test_excel_07_decimal_and_text_comma_decimal_values(pipeline: UserDatasetPipeline):
    df_src = _build_traffic_df(n=15, seed=7, with_targets=False)
    df_text_dec = df_src.copy()
    # Simulate Excel cells formatted as Text with Indonesian comma decimals
    df_text_dec["Degree_of_Saturation"] = df_text_dec["Degree_of_Saturation"].apply(lambda v: f"{v:.3f}".replace(".", ","))
    df_text_dec["Green_Ratio"] = df_text_dec["Green_Ratio"].apply(lambda v: f"{v:.4f}".replace(".", ","))

    up = _FakeUpload("decimals_id.xlsx", _df_to_xlsx_bytes({"Sheet1": df_text_dec}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None and df_loaded is not None
    assert pd.api.types.is_numeric_dtype(df_loaded["Degree_of_Saturation"])
    assert pd.api.types.is_numeric_dtype(df_loaded["Green_Ratio"])
    assert np.allclose(df_loaded["Degree_of_Saturation"].values, df_src["Degree_of_Saturation"].values, atol=1e-3)


def test_excel_08_incompatible_schema_safe_rejection(pipeline: UserDatasetPipeline):
    df_bad = pd.DataFrame({
        "Nama_Lokasi": ["Simpang A", "Simpang B", "Simpang C"],
        "Traffic_Volume": [500.0, 600.0, 700.0],
        "Capacity": [1200.0, 1300.0, 1400.0],
    })
    up = _FakeUpload("incompatible.xlsx", _df_to_xlsx_bytes({"Sheet1": df_bad}))
    df_loaded, err = validate_and_load_uploaded_dataframe(up)
    assert err is None

    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df_loaded, dataset_name="incompatible.xlsx")
    assert analysis.scenario == "C_INCOMPATIBLE_SCHEMA"
    assert len(analysis.missing_features) == 6
    with pytest.raises(ValueError):
        pipeline.run_scenario_a_training(ws)


def test_excel_09_multi_sheet_workbook_selection(pipeline: UserDatasetPipeline):
    df_notes = pd.DataFrame({"Catatan": ["Panduan Survei Kota Kupang"], "Tanggal": ["2026-12-01"]})
    df_data = _build_traffic_df(n=45, seed=9, with_targets=True)
    xlsx_bytes = _df_to_xlsx_bytes({"Panduan": df_notes, "Data_Survei": df_data})
    up = _FakeUpload("multisheet.xlsx", xlsx_bytes)

    sheets, err_s = inspect_excel_sheets(up)
    assert err_s is None
    assert sheets == ["Panduan", "Data_Survei"]

    # Sheet 0 ("Panduan") is incompatible, Sheet 1 ("Data_Survei") is Scenario A
    df_s0, err0 = validate_and_load_uploaded_dataframe(up, sheet_name="Panduan")
    assert err0 is None
    ws = UserSessionWorkspace()
    a0 = pipeline.load_into_workspace(ws, df_s0, dataset_name="multisheet.xlsx [Panduan]")
    assert a0.scenario == "C_INCOMPATIBLE_SCHEMA"

    df_s1, err1 = validate_and_load_uploaded_dataframe(up, sheet_name="Data_Survei")
    assert err1 is None
    a1 = pipeline.load_into_workspace(ws, df_s1, dataset_name="multisheet.xlsx [Data_Survei]")
    assert a1.scenario == "A_TRAINING_AND_EVALUATION"
    assert len(df_s1) == 45
    assert list(df_s1.columns) == list(df_data.columns)


def test_excel_10_corrupted_and_invalid_files_graceful_error():
    corrupt_up = _FakeUpload("corrupt.xlsx", b"NOT_A_VALID_ZIP_OR_EXCEL_PAYLOAD_12345")
    sheets, sheet_err = inspect_excel_sheets(corrupt_up)
    assert sheets == []
    assert sheet_err is not None and "rusak" in sheet_err.lower()

    df_bad, load_err = validate_and_load_uploaded_dataframe(corrupt_up)
    assert df_bad is None
    assert load_err is not None and "rusak" in load_err.lower()

    empty_up = _FakeUpload("empty.xlsx", b"")
    df_empty, empty_err = validate_and_load_uploaded_dataframe(empty_up)
    assert df_empty is None
    assert empty_err is not None and "kosong" in empty_err.lower()


# =============================================================================
# MODEL DROPDOWN STATE & COMPATIBILITY REGRESSION TESTS
# =============================================================================

def test_dropdown_11_before_training_defaults_to_pretrained(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _build_traffic_df(n=45, seed=11), dataset_name="before_train.csv")

    choices, selected, warn = resolve_dual_inference_model_selection(ws, current_selection=None, just_trained=False)
    assert "user_session_trained" not in choices
    assert selected == "pretrained_synthetic"
    assert warn is None


def test_dropdown_12_auto_selects_user_model_immediately_after_training(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _build_traffic_df(n=45, seed=12), dataset_name="trained.csv")
    pipeline.run_scenario_a_training(ws)

    # Even when previous widget state was 'pretrained_synthetic', just_trained=True MUST auto-switch
    choices, selected, warn = resolve_dual_inference_model_selection(
        ws, current_selection="pretrained_synthetic", just_trained=True
    )
    assert choices[0] == "user_session_trained"
    assert selected == "user_session_trained"
    assert warn is None


def test_dropdown_13_preserves_explicit_user_choice_between_reruns(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _build_traffic_df(n=45, seed=13), dataset_name="rerun_choice.csv")
    pipeline.run_scenario_a_training(ws)

    # If user explicitly picks pretrained_synthetic_optimized on a later rerun (just_trained=False), respect it
    choices, selected, warn = resolve_dual_inference_model_selection(
        ws, current_selection="pretrained_synthetic_optimized", just_trained=False
    )
    assert "user_session_trained" in choices
    assert selected == "pretrained_synthetic_optimized"
    assert warn is None


def test_dropdown_14_resets_cleanly_after_workspace_clear(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _build_traffic_df(n=45, seed=14), dataset_name="to_reset.csv")
    pipeline.run_scenario_a_training(ws)

    ws.clear()
    choices, selected, warn = resolve_dual_inference_model_selection(
        ws, current_selection="user_session_trained", just_trained=False
    )
    assert "user_session_trained" not in choices
    assert selected == "pretrained_synthetic"
    assert warn is None


def test_dropdown_15_blocks_incompatible_old_session_model_on_new_dataset(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    # Train on full 8-feature dataset
    pipeline.load_into_workspace(ws, _build_traffic_df(n=45, seed=15), dataset_name="full8.csv")
    pipeline.run_scenario_a_training(ws)
    assert len(ws.training_result.feature_names) == 8

    # Upload a new dataset with only 5 features (missing 3 required by old session model)
    df_subset = _build_traffic_df(n=45, seed=16).drop(columns=["Red_Time", "Green_Ratio", "Approach_Lanes"])
    pipeline.load_into_workspace(ws, df_subset, dataset_name="subset5.csv")

    is_compat, reason = check_session_model_compatibility(ws)
    assert is_compat is False
    assert "Red_Time" in reason

    choices, selected, warn = resolve_dual_inference_model_selection(
        ws, current_selection="user_session_trained", just_trained=False
    )
    assert "user_session_trained" not in choices
    assert selected == "pretrained_synthetic"
    assert warn is not None and "tidak kompatibel" in warn.lower()


# =============================================================================
# MENU 7 MULTIUSER DISK-ISOLATION REGRESSION TEST
# =============================================================================

def test_menu7_16_signal_optimization_view_uses_isolated_tempdir():
    src = (PROJECT_ROOT / "ui" / "signal_optimization_view.py").read_text(encoding="utf-8")
    assert "tempfile.TemporaryDirectory" in src
    assert "output_dir=Path(tmp_opt_dir)" in src
