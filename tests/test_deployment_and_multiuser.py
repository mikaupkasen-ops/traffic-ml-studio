"""Deployment, Security, Multiuser Isolation, and Upload Safety Tests."""

import ast
import io
from pathlib import Path
import tempfile
import pandas as pd
import pytest

from dataset.schema_mapper import apply_mapping, generate_compatibility_report
from prediction.prediction_engine import TrafficPredictionEngine
from simulation.simulation_config import create_simulation_config
from ui.components import (
    MAX_UPLOAD_SIZE_MB,
    get_shared_prediction_engine,
    validate_and_load_uploaded_dataframe,
)
from ui.hyperparameter_view import extract_best_parameters_dict
from ui.simulation_view import _create_isolated_runner


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DummyUploadedFile:
    """Minimal in-memory mock matching Streamlit UploadedFile interface."""

    def __init__(self, name: str, payload: bytes):
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


def test_01_all_python_files_syntax_valid():
    """Verify every project Python file compiles with zero syntax errors."""
    skip_dirs = {"venv", ".venv", "__pycache__", ".pytest_cache", ".git", "scratch"}
    checked = 0
    for py_file in PROJECT_ROOT.rglob("*.py"):
        rel_parts = py_file.relative_to(PROJECT_ROOT).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))
        checked += 1
    assert checked >= 60


def test_02_all_ui_and_core_modules_importable():
    """Verify entry point and all 11 UI modules import cleanly without error."""
    import app
    import ui.components
    import ui.overview
    import ui.dataset_explorer
    import ui.traffic_prediction
    import ui.model_comparison
    import ui.model_evaluation
    import ui.hyperparameter_view
    import ui.signal_optimization_view
    import ui.pareto_front_view
    import ui.batch_prediction_view
    import ui.export_report_view
    import ui.simulation_view
    import ui.traffic_3d_view

    assert callable(app.main)
    assert callable(ui.components.get_shared_prediction_engine)


def test_03_hyperparameter_parser_blocks_code_execution():
    """Verify extract_best_parameters_dict uses safe literal parsing, not eval()."""
    valid_dict = extract_best_parameters_dict("{'n_estimators': 200, 'max_depth': None}")
    assert valid_dict == {"n_estimators": 200, "max_depth": None}

    malicious_payload = "{__import__('os').system('echo SHOULD_NOT_RUN'): 1}"
    result = extract_best_parameters_dict(malicious_payload)
    assert isinstance(result, dict)
    assert "Parameter" in result


def test_04_upload_validator_accepts_valid_csv_and_excel():
    """Verify CSV (UTF-8 & Latin-1) and Excel XLSX upload parsing in memory."""
    csv_bytes = b"Traffic_Volume,Capacity\n850,1000\n900,1100\n"
    df_csv, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("test.csv", csv_bytes))
    assert err is None
    assert df_csv is not None and len(df_csv) == 2

    latin1_bytes = "Lokasi,Traffic_Volume\nSimpang_Kupang_\xe9,850\n".encode("latin1")
    df_latin, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("latin.csv", latin1_bytes))
    assert err is None
    assert df_latin is not None and len(df_latin) == 1

    buf = io.BytesIO()
    pd.DataFrame({"Traffic_Volume": [700, 800], "Capacity": [1000, 1000]}).to_excel(buf, index=False, engine="openpyxl")
    df_xlsx, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("data.xlsx", buf.getvalue()))
    assert err is None
    assert df_xlsx is not None and len(df_xlsx) == 2


def test_05_upload_validator_rejects_invalid_empty_oversized_and_corrupt():
    """Verify strict rejection of forbidden extensions, empty, oversized, and corrupt files."""
    # Forbidden extension (executable / script)
    df, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("malicious.py", b"import os"))
    assert df is None and err is not None

    # Empty 0-byte file
    df, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("empty.csv", b""))
    assert df is None and err is not None

    # Oversized file (> max_size_mb)
    big_bytes = b"a,b\n" + (b"1,2\n" * 400_000)  # ~1.6 MB
    df, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("big.csv", big_bytes), max_size_mb=1)
    assert df is None and "melebihi batas" in (err or "").lower()

    # Corrupted Excel bytes
    df, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("broken.xlsx", b"not-a-valid-zip-excel"))
    assert df is None and err is not None

    # Row cap exceeded
    many_rows = ("a,b\n" + "1,2\n" * 20).encode("utf-8")
    df, err = validate_and_load_uploaded_dataframe(DummyUploadedFile("many.csv", many_rows), max_rows=10)
    assert df is None and "melebihi batas" in (err or "").lower()


def test_06_batch_inference_unlabeled_and_alias_in_memory_only():
    """Verify unlabeled CSV and Indonesian alias CSV run batch prediction without writing server disk files."""
    output_dir = PROJECT_ROOT / "results" / "predictions_output"
    before_files = set(output_dir.glob("*")) if output_dir.exists() else set()

    # 1. Sample unlabeled dataset (no Delay / Queue_Length columns)
    df_sample = pd.read_csv(PROJECT_ROOT / "dataset" / "sample_intersection.csv")
    compat = generate_compatibility_report(df_sample, dataset_name="sample_intersection.csv")
    assert len(compat["missing_features"]) == 0
    assert not compat["ambiguous_columns"]

    # 2. Indonesian column aliases
    df_indo = pd.DataFrame({
        "volume_lalu_lintas": [850.0, 950.0],
        "kapasitas": [1000.0, 1100.0],
        "derajat_kejenuhan": [0.85, 0.864],
        "waktu_siklus": [90.0, 90.0],
        "hijau_efektif": [40.0, 42.0],
        "waktu_merah": [45.0, 42.0],
        "rasio_hijau": [0.444, 0.467],
        "jumlah_lajur": [2, 2],
    })
    compat_indo = generate_compatibility_report(df_indo, dataset_name="indo_upload.csv")
    assert len(compat_indo["missing_features"]) == 0
    df_mapped = apply_mapping(df_indo, compat_indo["mapping"])

    engine = TrafficPredictionEngine(models_dir=PROJECT_ROOT / "saved_models", output_dir=output_dir)
    res_rf = engine.predict_batch(df_mapped, model_name="random_forest", export_csv=False)
    res_xgb = engine.predict_batch(df_mapped, model_name="xgboost", export_csv=False)

    assert len(res_rf) == 2 and "Predicted_Delay" in res_rf.columns and "Predicted_Queue_Length" in res_rf.columns
    assert len(res_xgb) == 2 and "Predicted_Delay" in res_xgb.columns and "Predicted_Queue_Length" in res_xgb.columns

    # Ensure zero files were persisted to disk for user privacy & multiuser safety
    after_files = set(output_dir.glob("*")) if output_dir.exists() else set()
    assert after_files == before_files


def test_07_shared_prediction_engine_singleton_across_views():
    """Verify Menus 3, 4, 7, and 9 reuse the exact same cached prediction engine instance."""
    from ui.batch_prediction_view import get_prediction_engine as batch_eng
    from ui.model_comparison import get_prediction_engine as comp_eng
    from ui.signal_optimization_view import get_signal_optimizer
    from ui.traffic_prediction import get_prediction_engine as pred_eng

    shared = get_shared_prediction_engine()
    assert pred_eng() is shared
    assert comp_eng() is shared
    assert batch_eng() is shared
    assert get_signal_optimizer().engine is shared


def test_08_isolated_simulation_runner_no_shared_disk_mutation():
    """Verify UI isolated simulation runs cleanly inside temp workspace and cleans up automatically."""
    with tempfile.TemporaryDirectory(prefix="tms_sim_test_") as tmp:
        tmp_path = Path(tmp)
        runner = _create_isolated_runner(tmp_path)
        cfg = create_simulation_config(scenario="baseline", duration_s=30.0, random_seed=42)
        res = runner.run_simulation(cfg)

        assert res["summary"]["mean_delay_s"] >= 0
        assert len(res["frames"]) > 0
        assert runner.results_dir == tmp_path / "results"
        assert runner.network_builder.output_dir == tmp_path / "network"
        assert runner.demand_generator.output_dir == tmp_path / "demand"

    assert not tmp_path.exists()


def test_09_hosting_config_files_exist_and_safe():
    """Verify deployment configuration files exist and contain no secrets."""
    req_path = PROJECT_ROOT / "requirements.txt"
    cfg_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    render_path = PROJECT_ROOT / "render.yaml"

    assert req_path.exists()
    assert cfg_path.exists()
    assert render_path.exists()

    req_text = req_path.read_text(encoding="utf-8")
    for pkg in ["streamlit", "pandas", "numpy", "scipy", "scikit-learn==1.7.2", "xgboost==3.2.0", "plotly", "openpyxl"]:
        assert pkg in req_text

    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "headless = true" in cfg_text
    assert "maxUploadSize" in cfg_text
    assert not (PROJECT_ROOT / ".streamlit" / "secrets.toml").exists()
    assert MAX_UPLOAD_SIZE_MB <= 20
