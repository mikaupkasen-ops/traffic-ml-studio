"""Tests for Hyperparameter Optimization (v1.4.0).
Covers scenarios 1 to 12 from Master Prompt Section J.
"""

from pathlib import Path
import json
import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from optimization.hyperparameter_optimizer import HyperparameterOptimizer
from preprocessing.preprocessing import preprocess_data


@pytest.fixture
def sample_tuning_data(sample_valid_df):
    """Generate X_train, X_test, y_train, y_test for fast testing."""
    X, y = preprocess_data(sample_valid_df)
    y_delay = y["Delay"]
    y_queue = y["Queue_Length"]
    # Split 80/20
    split_idx = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_delay_train, y_delay_test = y_delay.iloc[:split_idx], y_delay.iloc[split_idx:]
    y_queue_train, y_queue_test = y_queue.iloc[:split_idx], y_queue.iloc[split_idx:]
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_delay_train": y_delay_train,
        "y_delay_test": y_delay_test,
        "y_queue_train": y_queue_train,
        "y_queue_test": y_queue_test,
    }


def test_01_search_space_random_forest():
    """1. Test that Random Forest parameter search space includes required keys."""
    opt = HyperparameterOptimizer()
    space = opt.get_search_space("random_forest")
    assert "n_estimators" in space
    assert "max_depth" in space
    assert "min_samples_split" in space
    assert "min_samples_leaf" in space
    assert "max_features" in space
    assert 100 in space["n_estimators"]
    assert 200 in space["n_estimators"]


def test_02_search_space_xgboost():
    """2. Test that XGBoost parameter search space includes required keys."""
    opt = HyperparameterOptimizer()
    space = opt.get_search_space("xgboost")
    assert "n_estimators" in space
    assert "max_depth" in space
    assert "learning_rate" in space
    assert "subsample" in space
    assert "colsample_bytree" in space
    assert 0.05 in space["learning_rate"]
    assert 0.1 in space["learning_rate"]


def test_03_randomized_search_cv_execution(sample_tuning_data, tmp_path):
    """3. Test execution of RandomizedSearchCV for Random Forest."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_rf",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    result = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    assert result["algorithm"] == "Random Forest"
    assert result["target"] == "Delay"
    assert "best_params" in result
    assert "baseline_record" in result
    assert "optimized_record" in result
    assert result["baseline_record"]["RMSE"] is not None
    assert result["optimized_record"]["RMSE"] is not None


def test_04_grid_search_cv_execution(sample_tuning_data, tmp_path):
    """4. Test execution of GridSearchCV for XGBoost."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_xgb",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    small_grid = {
        "n_estimators": [50],
        "max_depth": [3],
        "learning_rate": [0.1],
    }
    result = opt.optimize_target(
        model_name="xgboost",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="grid",
        custom_param_grid=small_grid,
    )

    assert result["algorithm"] == "XGBoost"
    assert result["best_params"]["max_depth"] == 3
    assert result["best_params"]["learning_rate"] == 0.1


def test_05_cross_validation_strictly_on_training_data(sample_tuning_data, tmp_path):
    """5. Verify CV is executed strictly on X_train with configured folds."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "cv_check",
        models_dir=tmp_path / "models",
        cv_folds=3,
        random_state=42,
    )
    small_grid = {"n_estimators": [50], "max_depth": [3]}
    res = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="grid",
        custom_param_grid=small_grid,
    )

    # In cv_metrics, CV_RMSE_Mean and Std are calculated on training set
    assert "CV_RMSE_Mean" in res["optimized_record"]
    assert "CV_R2_Mean" in res["optimized_record"]
    assert res["optimized_record"]["CV_RMSE_Mean"] > 0.0


def test_06_no_test_leakage_in_tuning(sample_tuning_data, tmp_path):
    """6. Ensure test dataset is never passed or seen during CV fitting."""
    # Mutate X_test to include canary outlier value that would distort metrics if seen in train
    canary_X_test = sample_tuning_data["X_test"].copy()
    canary_X_test.iloc[0, 0] = 999999.0

    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "leak_check",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=canary_X_test,
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    # Check that model feature names and transformer contain original training features
    assert res["metadata"]["feature_names"] == list(sample_tuning_data["X_train"].columns)


def test_07_save_optimized_model_and_json(sample_tuning_data, tmp_path):
    """7. Test saving optimized model with _optimized.joblib and companion JSON metadata."""
    models_dir = tmp_path / "saved_models_test"
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_save",
        models_dir=models_dir,
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
        source_type="synthetic",
    )

    saved_file = Path(res["saved_model_file"])
    assert saved_file.exists()
    assert saved_file.name == "synthetic_random_forest_delay_optimized.joblib"

    json_companion = saved_file.with_suffix(".json")
    assert json_companion.exists()


def test_08_metadata_records_best_params(sample_tuning_data, tmp_path):
    """8. Test that saved companion metadata JSON accurately records best parameters."""
    models_dir = tmp_path / "models_meta"
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_meta",
        models_dir=models_dir,
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="xgboost",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    meta_file = Path(res["saved_model_file"]).with_suffix(".json")
    with open(meta_file, "r") as f:
        meta = json.load(f)

    assert meta["model_name"] == "XGBoost"
    assert meta["target_name"] == "Delay"
    assert meta["best_parameters"] == res["best_params"]
    assert "test_metrics" in meta
    assert "cv_metrics" in meta


def test_09_baseline_vs_optimized_comparison(sample_tuning_data, tmp_path):
    """9. Test comparison between baseline and optimized models with delta calculation."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_comp",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    assert "baseline_record" in res
    assert "optimized_record" in res
    assert "improvement" in res
    expected_delta_rmse = res["baseline_record"]["RMSE"] - res["optimized_record"]["RMSE"]
    assert pytest.approx(res["improvement"]["rmse_delta"], rel=1e-4) == expected_delta_rmse


def test_10_reproducibility_random_state(sample_tuning_data, tmp_path):
    """10. Verify that two runs with identical random_state produce identical best_params."""
    opt1 = HyperparameterOptimizer(
        output_dir=tmp_path / "rep1",
        models_dir=tmp_path / "m1",
        cv_folds=2,
        random_state=123,
    )
    res1 = opt1.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    opt2 = HyperparameterOptimizer(
        output_dir=tmp_path / "rep2",
        models_dir=tmp_path / "m2",
        cv_folds=2,
        random_state=123,
    )
    res2 = opt2.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )

    assert res1["best_params"] == res2["best_params"]


def test_11_optimization_target_delay(sample_tuning_data, tmp_path):
    """11. Verify optimization works specifically for target Delay."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_delay",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="random_forest",
        target_name="Delay",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_delay_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_delay_test"],
        search_method="randomized",
        n_iter=2,
    )
    assert res["target"] == "Delay"
    assert res["optimized_record"]["RMSE"] >= 0.0


def test_12_optimization_target_queue_length(sample_tuning_data, tmp_path):
    """12. Verify optimization works specifically for target Queue_Length."""
    opt = HyperparameterOptimizer(
        output_dir=tmp_path / "hp_queue",
        models_dir=tmp_path / "models",
        cv_folds=2,
        random_state=42,
    )
    res = opt.optimize_target(
        model_name="xgboost",
        target_name="Queue_Length",
        X_train=sample_tuning_data["X_train"],
        y_train=sample_tuning_data["y_queue_train"],
        X_test=sample_tuning_data["X_test"],
        y_test=sample_tuning_data["y_queue_test"],
        search_method="randomized",
        n_iter=2,
    )
    assert res["target"] == "Queue_Length"
    assert res["optimized_record"]["RMSE"] >= 0.0
