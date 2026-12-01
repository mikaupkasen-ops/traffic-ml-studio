"""Test Suite for Model Persistence and Prediction Engine (v1.3.0).

Covers 15 scenarios:
1. Saving Random Forest model.
2. Saving XGBoost model.
3. Loading saved model.
4. Loading preprocessing transformer.
5. Single-data prediction.
6. Batch CSV prediction.
7. Input without required columns.
8. Input with missing/NaN values.
9. Input with infinity.
10. Selection of unavailable model.
11. Selection of unavailable target.
12. Consistency of feature order.
13. Export of prediction results.
14. Protection of older experiment baseline results.
15. Compatibility with CLI v1.2.0.
"""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from prediction.prediction_engine import TrafficPredictionEngine
from preprocessing.preprocessing import TrafficInputTransformer


def test_01_save_random_forest_model(tmp_path, sample_valid_df):
    """Test scenario 1: Saving Random Forest model with metadata and transformer."""
    X = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES]
    y = sample_valid_df["Delay"]

    model = TrafficRandomForest(target_name="Delay", n_estimators=10, random_state=42)
    model.train(X, y)

    transformer = TrafficInputTransformer(feature_names=list(X.columns))
    meta = {
        "training_dataset": "test_data.csv",
        "source_type": "synthetic",
        "software_version": "v1.3.0",
    }

    save_path = tmp_path / "test_rf_delay.joblib"
    saved_ret = model.save(save_path, metadata=meta, transformer=transformer)

    assert saved_ret.exists()
    assert save_path.with_suffix(".json").exists()

    # Load and verify contents
    loaded = TrafficRandomForest.load(save_path)
    assert loaded.is_fitted is True
    assert loaded.target_name == "Delay"
    assert loaded.metadata["training_dataset"] == "test_data.csv"
    assert loaded.transformer is not None


def test_02_save_xgboost_model(tmp_path, sample_valid_df):
    """Test scenario 2: Saving XGBoost model with metadata and transformer."""
    X = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES]
    y = sample_valid_df["Queue_Length"]

    model = TrafficXGBoost(target_name="Queue_Length", n_estimators=10, random_state=42)
    model.train(X, y)

    transformer = TrafficInputTransformer(feature_names=list(X.columns))
    meta = {
        "training_dataset": "test_data.csv",
        "source_type": "synthetic",
        "software_version": "v1.3.0",
    }

    save_path = tmp_path / "test_xgb_queue.joblib"
    saved_ret = model.save(save_path, metadata=meta, transformer=transformer)

    assert saved_ret.exists()
    assert save_path.with_suffix(".json").exists()

    loaded = TrafficXGBoost.load(save_path)
    assert loaded.is_fitted is True
    assert loaded.target_name == "Queue_Length"
    assert loaded.metadata["training_dataset"] == "test_data.csv"


def test_03_load_saved_model(tmp_path, sample_valid_df):
    """Test scenario 3: Loading saved model and generating test predictions."""
    X = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES]
    y = sample_valid_df["Delay"]

    model = TrafficRandomForest(target_name="Delay", n_estimators=10, random_state=42)
    model.train(X, y)
    save_path = tmp_path / "rf_delay_load_test.joblib"
    model.save(save_path)

    loaded = TrafficRandomForest.load(save_path)
    preds = loaded.predict(X.iloc[:5])
    assert len(preds) == 5
    assert isinstance(preds, np.ndarray)


def test_04_load_preprocessing_transformer(tmp_path, sample_valid_df):
    """Test scenario 4: Loading preprocessing transformer paired with saved model."""
    X = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES]
    y = sample_valid_df["Delay"]

    model = TrafficRandomForest(target_name="Delay", n_estimators=10, random_state=42)
    model.train(X, y)

    transformer = TrafficInputTransformer(feature_names=list(X.columns))
    save_path = tmp_path / "rf_transformer_test.joblib"
    model.save(save_path, transformer=transformer)

    loaded = TrafficRandomForest.load(save_path)
    assert hasattr(loaded, "transformer")
    assert isinstance(loaded.transformer, TrafficInputTransformer)
    config = loaded.transformer.get_config()
    assert config["feature_names"] == list(X.columns)


def test_05_predict_single_data(sample_single_input):
    """Test scenario 5: Prediction on a single data instance."""
    engine = TrafficPredictionEngine(models_dir="saved_models")
    res = engine.predict_single(sample_single_input, model_name="random_forest")

    assert "predictions" in res
    assert "Delay" in res["predictions"]
    assert "Queue_Length" in res["predictions"]
    assert res["predictions"]["Delay"]["unit"] == "detik/smp"
    assert res["predictions"]["Queue_Length"]["unit"] == "meter"
    assert isinstance(res["predictions"]["Delay"]["value"], (float, int))
    assert res["predictions"]["Delay"]["value"] > 0
    assert res["predictions"]["Queue_Length"]["value"] > 0


def test_06_predict_batch_data(tmp_path, sample_valid_df):
    """Test scenario 6: Prediction on batch data."""
    engine = TrafficPredictionEngine(models_dir="saved_models", output_dir=tmp_path / "preds")
    X_input = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES].copy()

    res_df = engine.predict_batch(X_input, model_name="random_forest", export_csv=False)
    assert len(res_df) == len(sample_valid_df)
    assert "Predicted_Delay" in res_df.columns
    assert "Predicted_Queue_Length" in res_df.columns
    assert "Delay_Unit" in res_df.columns
    assert "Queue_Length_Unit" in res_df.columns
    assert (res_df["Predicted_Delay"] > 0).all()


def test_07_input_without_required_columns(sample_single_input):
    """Test scenario 7: Input missing mandatory columns is rejected with ValueError."""
    engine = TrafficPredictionEngine(models_dir="saved_models")
    bad_input = sample_single_input.copy()
    del bad_input["Capacity"]

    with pytest.raises(ValueError, match="missing required feature column"):
        engine.predict_single(bad_input, model_name="random_forest")


def test_08_input_with_missing_value(sample_single_input):
    """Test scenario 8: Input containing NaN/None values is rejected with ValueError."""
    engine = TrafficPredictionEngine(models_dir="saved_models")
    bad_input = sample_single_input.copy()
    bad_input["Traffic_Volume"] = np.nan

    with pytest.raises(ValueError, match="missing/NaN values"):
        engine.predict_single(bad_input, model_name="random_forest")


def test_09_input_with_infinity(sample_single_input):
    """Test scenario 9: Input containing infinite values is rejected with ValueError."""
    engine = TrafficPredictionEngine(models_dir="saved_models")
    bad_input = sample_single_input.copy()
    bad_input["Degree_of_Saturation"] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        engine.predict_single(bad_input, model_name="random_forest")


def test_10_unavailable_model_selection(sample_single_input):
    """Test scenario 10: Selecting an unavailable model algorithm raises FileNotFoundError."""
    engine = TrafficPredictionEngine(models_dir="saved_models")

    with pytest.raises(FileNotFoundError, match="No saved model found"):
        engine.predict_single(sample_single_input, model_name="deep_neural_network")


def test_11_unavailable_target_prediction(sample_single_input):
    """Test scenario 11: Requesting an unavailable target raises FileNotFoundError."""
    engine = TrafficPredictionEngine(models_dir="saved_models")

    with pytest.raises(FileNotFoundError, match="No saved model found"):
        engine.predict_single(sample_single_input, model_name="random_forest", targets=["Carbon_Emissions"])


def test_12_feature_order_consistency(sample_valid_df):
    """Test scenario 12: Input with permuted columns is correctly aligned to standard feature order."""
    engine = TrafficPredictionEngine(models_dir="saved_models")

    # Reverse and shuffle feature columns
    features = list(TrafficInputTransformer.DEFAULT_FEATURES)
    shuffled_features = features[::-1]
    shuffled_df = sample_valid_df[shuffled_features].iloc[:3].copy()

    # Normal order prediction
    ordered_df = sample_valid_df[features].iloc[:3].copy()
    preds_ordered = engine.predict_batch(ordered_df, model_name="random_forest", export_csv=False)

    # Shuffled order prediction
    preds_shuffled = engine.predict_batch(shuffled_df, model_name="random_forest", export_csv=False)

    np.testing.assert_allclose(
        preds_ordered["Predicted_Delay"].values,
        preds_shuffled["Predicted_Delay"].values,
        rtol=1e-5,
    )


def test_13_export_prediction_results(tmp_path, sample_valid_df):
    """Test scenario 13: Exporting prediction results to CSV with metadata and units."""
    out_dir = tmp_path / "test_exports"
    engine = TrafficPredictionEngine(models_dir="saved_models", output_dir=out_dir)

    input_df = sample_valid_df[TrafficInputTransformer.DEFAULT_FEATURES].iloc[:4].copy()
    custom_fname = "my_custom_predictions.csv"
    engine.predict_batch(
        input_df,
        model_name="random_forest",
        export_csv=True,
        output_filename=custom_fname,
    )

    expected_file = out_dir / custom_fname
    assert expected_file.exists()

    df_read = pd.read_csv(expected_file)
    assert len(df_read) == 4
    assert "Predicted_Delay" in df_read.columns
    assert "Predicted_Queue_Length" in df_read.columns
    assert "Delay_Unit" in df_read.columns
    assert "Model_Used" in df_read.columns
    assert "Software_Version" in df_read.columns
    assert "Prediction_Date" in df_read.columns


def test_14_protection_of_old_experiment_results(tmp_path, sample_single_input):
    """Test scenario 14: Executing predictions does not overwrite or mutate baseline metrics in results/."""
    baseline_metrics = Path("results/metrics/model_comparison.csv")
    assert baseline_metrics.exists()
    mtime_before = baseline_metrics.stat().st_mtime
    content_before = baseline_metrics.read_text(encoding="utf-8")

    engine = TrafficPredictionEngine(models_dir="saved_models", output_dir=tmp_path / "isolated_preds")
    engine.predict_single(sample_single_input, model_name="random_forest")
    engine.predict_single(sample_single_input, model_name="xgboost")

    mtime_after = baseline_metrics.stat().st_mtime
    content_after = baseline_metrics.read_text(encoding="utf-8")

    assert mtime_before == mtime_after
    assert content_before == content_after


def test_15_cli_v1_2_0_compatibility(sample_valid_df):
    """Test scenario 15: v1.2.0 compatibility audit CLI still functions correctly without errors."""
    from main import parse_args
    import sys

    # Simulate sys.argv for v1.2.0 check-only
    sys.argv = ["main.py", "--check-only"]
    args = parse_args()
    assert args.check_only is True
    assert args.predict is False
    assert args.dataset == "dataset/dummy_traffic.csv"
