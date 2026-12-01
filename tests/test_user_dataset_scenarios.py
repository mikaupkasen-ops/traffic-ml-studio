"""Comprehensive Test Suite for Siklus 2: User Dataset Training, Evaluation, Dual Inference & Multiuser Isolation.

Covers all 17 required test scenarios (strictly in-memory / tmp_path, ZERO writes to saved_models/):
1. Training RF on new labeled dataset
2. Training XGBoost on new labeled dataset
3. Training single target Delay
4. Training single target Queue_Length
5. Dataset with dual targets (Delay & Queue_Length)
6. Evaluation of RF & XGBoost on identical held-out test set
7. Consistent preprocessing between training and inference
8. Zero data leakage (post-split train-only imputation & target separation)
9. Unlabeled dataset without target (Scenario B)
10. Dual inference RF & XGBoost side-by-side + synthetic disclaimer + out-of-domain flags
11. Incompatible dataset (Scenario C) with actionable guidance & no fabricated features
12. Too-small dataset rejected safely without misleading metrics
13. Dataset with extra metadata/text columns & time-column chronological split
14. Reusing session-trained models inside the same user session
15. Strict isolation between 2 independent user sessions (User A vs User B)
16. Zero modification to production saved_models/ directory
17. Model & error handling (missing model, invalid target, undefined R2 -> None)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from dataset.user_model_trainer import UserModelTrainer, safe_regression_metrics
from dataset.user_prediction_engine import (
    SYNTHETIC_MODEL_WARNING,
    UserPredictionEngine,
)
from prediction.prediction_engine import TrafficPredictionEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_user_dataset(
    n: int = 40,
    with_delay: bool = True,
    with_queue: bool = True,
    delay_offset: float = 15.0,
    queue_offset: float = 20.0,
    seed: int = 42,
    with_metadata: bool = False,
    with_time: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cap = rng.uniform(900.0, 1400.0, size=n).round(1)
    ds = rng.uniform(0.35, 1.15, size=n).round(3)
    vol = (cap * ds).round(1)
    cycle = rng.choice([70.0, 80.0, 90.0, 100.0, 110.0], size=n)
    green = (cycle * rng.uniform(0.35, 0.50, size=n)).round(1)
    lost = rng.uniform(3.5, 5.5, size=n).round(1)
    red = (cycle - green - lost).round(1)
    green_ratio = (green / cycle).round(3)
    lanes = rng.choice([1, 2, 3], size=n)

    data = {
        "Traffic_Volume": vol,
        "Capacity": cap,
        "Degree_of_Saturation": ds,
        "Cycle_Time": cycle,
        "Effective_Green_Time": green,
        "Red_Time": red,
        "Green_Ratio": green_ratio,
        "Approach_Lanes": lanes,
    }
    if with_metadata:
        data["Intersection_Name"] = [f"Simpang_{i % 3}" for i in range(n)]
        data["Surveyor"] = [f"Tim_{i % 2}" for i in range(n)]
    if with_time:
        data["Timestamp"] = pd.date_range("2026-11-01 07:00", periods=n, freq="15min").astype(str)
    if with_delay:
        data["Delay"] = (delay_offset + 40.0 * (ds ** 2) + 0.12 * red + rng.normal(0, 0.8, size=n)).clip(min=1.0).round(2)
    if with_queue:
        data["Queue_Length"] = (queue_offset + 95.0 * (ds ** 2) + 0.03 * vol + rng.normal(0, 1.5, size=n)).clip(min=1.0).round(2)
    return pd.DataFrame(data)


@pytest.fixture
def pretrained_engine():
    return TrafficPredictionEngine(models_dir=PROJECT_ROOT / "saved_models")


def test_01_02_05_06_scenario_a_rf_and_xgb_dual_target_same_test_set(pretrained_engine):
    """Tests 1, 2, 5, 6: RF & XGBoost train separately per target (Delay & Queue_Length) and evaluate on identical test set."""
    df = _make_user_dataset(n=45, with_delay=True, with_queue=True, seed=101)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=30)
    ws = UserSessionWorkspace()

    res = pipeline.run_scenario_a_training(ws, df=df, dataset_name="dosen_survey.csv")

    assert set(res.target_names) == {"Delay", "Queue_Length"}
    assert ("random_forest", "Delay") in res.models
    assert ("xgboost", "Delay") in res.models
    assert ("random_forest", "Queue_Length") in res.models
    assert ("xgboost", "Queue_Length") in res.models
    assert len(res.evaluation_df) == 4  # 2 models x 2 targets

    # Verify RF and XGBoost used the exact same test set length & samples
    assert len(res.test_predictions_df) == res.n_test
    for tgt in ("Delay", "Queue_Length"):
        assert f"Actual_{tgt}" in res.test_predictions_df.columns
        assert f"Predicted_{tgt}_RF" in res.test_predictions_df.columns
        assert f"Predicted_{tgt}_XGB" in res.test_predictions_df.columns
        sub = res.evaluation_df[res.evaluation_df["Target"] == tgt]
        assert set(sub["Model"]) == {"Random Forest", "XGBoost"}
        assert sub["Test_Samples"].nunique() == 1
        assert (sub["RMSE"] >= 0).all() and (sub["MAE"] >= 0).all() and (sub["MSE"] >= 0).all()


def test_03_single_target_delay_only(pretrained_engine):
    """Test 3: Dataset containing only Delay trains RF & XGBoost strictly for Delay."""
    df = _make_user_dataset(n=30, with_delay=True, with_queue=False, seed=102)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=25)
    ws = UserSessionWorkspace()

    res = pipeline.run_scenario_a_training(ws, df=df, dataset_name="delay_only.csv")
    assert res.target_names == ["Delay"]
    assert ("random_forest", "Delay") in res.models
    assert ("xgboost", "Delay") in res.models
    assert ("random_forest", "Queue_Length") not in res.models


def test_04_single_target_queue_length_only(pretrained_engine):
    """Test 4: Dataset containing only Queue_Length trains RF & XGBoost strictly for Queue_Length."""
    df = _make_user_dataset(n=30, with_delay=False, with_queue=True, seed=103)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=25)
    ws = UserSessionWorkspace()

    res = pipeline.run_scenario_a_training(ws, df=df, dataset_name="queue_only.csv")
    assert res.target_names == ["Queue_Length"]
    assert ("random_forest", "Queue_Length") in res.models
    assert ("xgboost", "Queue_Length") in res.models
    assert ("random_forest", "Delay") not in res.models


def test_07_08_consistent_preprocessing_and_zero_data_leakage():
    """Tests 7 & 8: Post-split imputer fits strictly on X_train and carries frozen stats to inference transformer."""
    df = _make_user_dataset(n=30, with_delay=True, with_queue=False, seed=104)
    # Put NaN in train region and extreme value strictly in final test row (chronological split)
    df.loc[0, "Traffic_Volume"] = np.nan
    df.loc[28, "Traffic_Volume"] = np.nan
    df.loc[29, "Traffic_Volume"] = 500_000.0

    trainer = UserModelTrainer(n_estimators=20, random_state=42)
    res = trainer.train_and_evaluate(
        df_mapped=df,
        dataset_name="leakage_check.csv",
        missing_strategy="mean",
        test_size=0.20,
        chronological=True,
    )
    assert res.imputer_stats is not None
    # Train-only mean cannot reflect the 500,000 test outlier (< 5,000 vs > 16,000 if leaked)
    assert res.imputer_stats["Traffic_Volume"] < 5_000.0
    rf_model = res.models[("random_forest", "Delay")]
    assert rf_model.transformer.imputer_stats == res.imputer_stats

    # Inference on a new row with missing Traffic_Volume reuses exact frozen train statistic
    df_new = _make_user_dataset(n=2, with_delay=False, with_queue=False, seed=105)
    df_new.loc[0, "Traffic_Volume"] = np.nan
    X_inf = rf_model.transformer.validate_and_transform(df_new)
    assert pytest.approx(res.imputer_stats["Traffic_Volume"], rel=1e-6) == float(X_inf.iloc[0]["Traffic_Volume"])


def test_09_10_unlabeled_scenario_b_dual_inference_with_synthetic_warning_and_ood(pretrained_engine):
    """Tests 9 & 10: Unlabeled dataset runs dual RF & XGBoost inference with synthetic warning & OOD detection."""
    df = _make_user_dataset(n=6, with_delay=False, with_queue=False, seed=106)
    # Inject 1 clear out-of-domain row (DS = 2.1 > 1.419 synthetic max)
    df.loc[0, "Capacity"] = 1000.0
    df.loc[0, "Traffic_Volume"] = 2100.0
    df.loc[0, "Degree_of_Saturation"] = 2.100

    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine)
    ws = UserSessionWorkspace()
    analysis = pipeline.load_into_workspace(ws, df, "unlabeled_field.csv")
    assert analysis.scenario == "B_INFERENCE_ONLY"

    dual_res = pipeline.run_scenario_b_dual_inference(
        ws, model_source="pretrained_synthetic", missing_strategy="drop"
    )
    assert len(dual_res.results_df) == 6
    assert "Predicted_Delay_RF" in dual_res.results_df.columns
    assert "Predicted_Delay_XGB" in dual_res.results_df.columns
    assert "Predicted_Queue_Length_RF" in dual_res.results_df.columns
    assert "Predicted_Queue_Length_XGB" in dual_res.results_df.columns
    assert dual_res.out_of_domain_count >= 1
    assert any(SYNTHETIC_MODEL_WARNING in w for w in dual_res.warnings)
    # No fabricated accuracy metrics on unlabeled data
    assert "MAE" not in dual_res.comparison_summary
    assert "RMSE" not in dual_res.comparison_summary


def test_11_incompatible_dataset_scenario_c_guidance(pretrained_engine):
    """Test 11: Incompatible dataset triggers Scenario C with found/required/missing guidance and blocks run."""
    df_bad = pd.DataFrame({"Lokasi": ["A", "B"], "Cuaca": ["Cerah", "Hujan"], "Volume_X": [500, 600]})
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine)
    ws = UserSessionWorkspace()

    analysis = pipeline.load_into_workspace(ws, df_bad, "incompatible.csv")
    assert analysis.scenario == "C_INCOMPATIBLE_SCHEMA"
    assert len(analysis.missing_features) == 8
    assert len(analysis.fix_recommendations) >= 1

    with pytest.raises(ValueError, match="tidak kompatibel"):
        pipeline.run_scenario_a_training(ws)
    with pytest.raises(ValueError, match="tidak kompatibel"):
        pipeline.run_scenario_b_dual_inference(ws)


def test_12_too_small_dataset_rejected_cleanly(pretrained_engine):
    """Test 12: Tiny labeled dataset (< min_rows) is blocked with clear warning, not fake metrics."""
    df_tiny = _make_user_dataset(n=5, with_delay=True, with_queue=True, seed=107)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, min_training_rows=10, n_estimators=20)
    ws = UserSessionWorkspace()

    analysis = pipeline.load_into_workspace(ws, df_tiny, "tiny.csv")
    assert analysis.can_train_new_models is False
    with pytest.raises(ValueError, match="terlalu kecil"):
        pipeline.run_scenario_a_training(ws)


def test_13_extra_metadata_and_chronological_time_split(pretrained_engine):
    """Test 13: Extra metadata/text columns excluded from predictors; time column detected & chronological split supported."""
    df = _make_user_dataset(n=35, with_delay=True, with_queue=True, with_metadata=True, with_time=True, seed=108)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=20)
    ws = UserSessionWorkspace()

    analysis = pipeline.load_into_workspace(ws, df, "survey_with_time.csv")
    assert "Timestamp" in analysis.time_columns_detected

    res = pipeline.run_scenario_a_training(
        ws, chronological=True, time_column="Timestamp"
    )
    assert res.split_mode == "chronological"
    assert "Intersection_Name" in res.cleaning_report.metadata_columns_excluded
    assert "Surveyor" in res.cleaning_report.metadata_columns_excluded
    assert "Timestamp" in res.cleaning_report.metadata_columns_excluded
    assert len(res.feature_names) == 8


def test_14_session_trained_models_reusable_for_inference_in_same_session(pretrained_engine):
    """Test 14: Models trained in Scenario A can immediately run Scenario B dual inference in the same session."""
    df_train = _make_user_dataset(n=35, with_delay=True, with_queue=True, delay_offset=80.0, seed=109)
    df_new = _make_user_dataset(n=4, with_delay=False, with_queue=False, seed=110)

    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=25)
    ws = UserSessionWorkspace()

    pipeline.run_scenario_a_training(ws, df=df_train, dataset_name="train_dosen.csv")
    dual_res = pipeline.run_scenario_b_dual_inference(
        ws, df=df_new, dataset_name="new_unlabeled.csv", model_source="user_session_trained"
    )
    assert dual_res.model_source == "user_session_trained"
    assert len(dual_res.results_df) == 4
    # Predictions must reflect user's delay_offset (~80+), proving user-trained models were executed
    assert dual_res.comparison_summary["Delay"]["rf_mean"] > 70.0
    assert dual_res.comparison_summary["Delay"]["xgb_mean"] > 70.0


def test_15_strict_isolation_between_two_independent_user_sessions(pretrained_engine):
    """Test 15: User A and User B sessions never share datasets, trained models, predictions, or history."""
    df_user_a = _make_user_dataset(n=35, with_delay=True, with_queue=False, delay_offset=10.0, seed=201)
    df_user_b = _make_user_dataset(n=35, with_delay=True, with_queue=False, delay_offset=180.0, seed=202)
    df_probe = _make_user_dataset(n=5, with_delay=False, with_queue=False, seed=203)

    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=25)
    ws_a = UserSessionWorkspace()
    ws_b = UserSessionWorkspace()
    assert ws_a.session_id != ws_b.session_id

    pipeline.run_scenario_a_training(ws_a, df=df_user_a, dataset_name="user_a_low_delay.csv")
    pipeline.run_scenario_a_training(ws_b, df=df_user_b, dataset_name="user_b_high_delay.csv")

    inf_a = pipeline.run_scenario_b_dual_inference(
        ws_a, df=df_probe, dataset_name="probe_a.csv", model_source="user_session_trained"
    )
    inf_b = pipeline.run_scenario_b_dual_inference(
        ws_b, df=df_probe, dataset_name="probe_b.csv", model_source="user_session_trained"
    )

    # User A predictions stay in low-delay regime (~10–60s), User B in high-delay regime (~180–240s)
    assert inf_a.comparison_summary["Delay"]["rf_mean"] < 80.0
    assert inf_b.comparison_summary["Delay"]["rf_mean"] > 170.0
    assert ws_a.active_dataset_name == "probe_a.csv"
    assert ws_b.active_dataset_name == "probe_b.csv"
    assert all(h["Sesi"] == ws_a.session_id for h in ws_a.history)
    assert all(h["Sesi"] == ws_b.session_id for h in ws_b.history)

    # Clearing User A must NOT affect User B
    ws_a.clear()
    assert ws_a.training_result is None
    assert ws_b.training_result is not None
    assert ws_b.training_result.dataset_name == "user_b_high_delay.csv"


def test_16_zero_mutation_to_production_saved_models(pretrained_engine):
    """Test 16: Training and dual inference never write, modify, or delete any file in saved_models/."""
    models_dir = PROJECT_ROOT / "saved_models"
    before_snapshot = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in models_dir.glob("*.*")}

    df_train = _make_user_dataset(n=30, with_delay=True, with_queue=True, seed=301)
    pipeline = UserDatasetPipeline(pretrained_engine=pretrained_engine, n_estimators=20)
    ws = UserSessionWorkspace()
    pipeline.run_scenario_a_training(ws, df=df_train, dataset_name="isolation_audit.csv")
    pipeline.run_scenario_b_dual_inference(ws, model_source="user_session_trained")
    pipeline.run_scenario_b_dual_inference(ws, model_source="pretrained_synthetic")

    after_snapshot = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in models_dir.glob("*.*")}
    assert after_snapshot == before_snapshot


def test_17_error_handling_and_undefined_r2_is_none(pretrained_engine):
    """Test 17: Missing session model raises clear error, and constant-target R2 returns None (not 0.0)."""
    # Constant y_true -> R2 mathematically undefined -> MUST be None, NEVER 0.0
    metrics_const = safe_regression_metrics([10.0, 10.0, 10.0], [10.5, 9.8, 10.1])
    assert metrics_const["R2"] is None
    assert metrics_const["MAE"] > 0

    # Single sample -> R2 undefined -> None
    metrics_one = safe_regression_metrics([25.0], [26.0])
    assert metrics_one["R2"] is None

    # Requesting user_session_trained without prior training raises actionable ValueError
    eng = UserPredictionEngine(pretrained_engine=pretrained_engine)
    df_probe = _make_user_dataset(n=3, with_delay=False, with_queue=False, seed=401)
    with pytest.raises(ValueError, match="Belum ada model terlatih"):
        eng.predict_dual(df_probe, model_source="user_session_trained", session_training=None)
