"""Controlled Test Suite for New User Datasets, Anti-Leakage Preprocessing, RF & XGBoost (Siklus 1).

Covers all 12 controlled synthetic testing datasets (strictly isolated via tmp_path,
never mutating saved_models/ or official research datasets):
1. Normal CSV (UTF-8, comma)
2. Semicolon-delimited CSV (Excel Indonesia)
3. Normal Excel (.xlsx)
4. Mappable column names (spaces, mixed case, Indonesian aliases, different order)
5. Incomplete / missing required columns (Scenario C)
6. Missing values (drop vs leakage-free post-split mean/median imputation)
7. Duplicate rows (transparent DatasetCleaningReport accounting)
8. Categorical / metadata extra columns cleanly separated from predictor matrix X
9. Numeric values stored as text (dot decimal, comma decimal '0,85', thousands '1.250,50')
10. Small dataset handling
11. Unlabeled dataset without targets (Scenario B: inference only, RF & XGBoost)
12. Full labeled dataset + extreme values + subset-feature TrafficInputTransformer + save/load + evaluation
"""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from dataset.schema_mapper import apply_mapping, generate_compatibility_report
from evaluation.evaluation import calculate_metrics
from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from prediction.prediction_engine import TrafficPredictionEngine
from preprocessing.preprocessing import (
    DatasetCleaningReport,
    LeakageSafeImputer,
    TrafficInputTransformer,
    clean_dataset_with_report,
    coerce_numeric_series,
    preprocess_data,
    split_and_impute_without_leakage,
)
from ui.components import validate_and_load_uploaded_dataframe


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MockUpload:
    """In-memory upload stub matching Streamlit UploadedFile."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def make_controlled_traffic_df(n: int = 30, with_targets: bool = True, seed: int = 42) -> pd.DataFrame:
    """Create a physically consistent synthetic testing DataFrame (strictly for unit tests)."""
    rng = np.random.default_rng(seed)
    cap = rng.uniform(900.0, 1400.0, size=n).round(1)
    ds = rng.uniform(0.35, 1.15, size=n).round(3)
    vol = (cap * ds).round(1)
    cycle = rng.choice([70.0, 80.0, 90.0, 100.0, 110.0], size=n)
    green = (cycle * rng.uniform(0.35, 0.52, size=n)).round(1)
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
    if with_targets:
        data["Delay"] = (12.0 + 45.0 * (ds ** 2) + 0.15 * red + rng.normal(0, 1.0, size=n)).clip(min=1.0).round(2)
        data["Queue_Length"] = (15.0 + 110.0 * (ds ** 2) + 0.04 * vol + rng.normal(0, 2.0, size=n)).clip(min=1.0).round(2)
    return pd.DataFrame(data)


def test_01_normal_csv_and_semicolon_excel_id_csv():
    """Datasets 1 & 2: Both standard comma CSV and Indonesian Excel semicolon CSV parse cleanly."""
    df_src = make_controlled_traffic_df(12, with_targets=True)

    # 1. Standard comma CSV
    csv_comma = df_src.to_csv(index=False, sep=",").encode("utf-8")
    df_c, err_c = validate_and_load_uploaded_dataframe(MockUpload("normal.csv", csv_comma))
    assert err_c is None
    assert df_c is not None and df_c.shape == (12, 10)

    # 2. Semicolon CSV (common Excel Indonesia export)
    csv_semi = df_src.to_csv(index=False, sep=";").encode("utf-8")
    df_s, err_s = validate_and_load_uploaded_dataframe(MockUpload("excel_id.csv", csv_semi))
    assert err_s is None
    assert df_s is not None and df_s.shape == (12, 10)
    assert list(df_s.columns) == list(df_src.columns)

    # 2b. Semicolon CSV combined with Indonesian comma decimals (0,850 / 0,444)
    csv_semi_comma = (
        "Traffic_Volume;Capacity;Degree_of_Saturation;Cycle_Time;Effective_Green_Time;Red_Time;Green_Ratio;Approach_Lanes\n"
        "850,0;1000,0;0,850;90,0;40,0;45,0;0,444;2\n"
        "920,0;1100,0;0,836;90,0;42,0;42,0;0,467;2\n"
        "650,0;1000,0;0,650;80,0;36,0;40,0;0,450;2\n"
    ).encode("utf-8")
    df_sc, err_sc = validate_and_load_uploaded_dataframe(MockUpload("excel_id_comma_dec.csv", csv_semi_comma))
    assert err_sc is None
    assert df_sc is not None and df_sc.shape == (3, 8)
    assert np.issubdtype(df_sc["Traffic_Volume"].dtype, np.number)
    assert pytest.approx(650.0) == float(df_sc["Traffic_Volume"].min())
    assert pytest.approx(920.0) == float(df_sc["Traffic_Volume"].max())
    assert pytest.approx(0.444) == float(df_sc["Green_Ratio"].iloc[0])
    assert list(df_sc.columns) == [
        "Traffic_Volume", "Capacity", "Degree_of_Saturation", "Cycle_Time",
        "Effective_Green_Time", "Red_Time", "Green_Ratio", "Approach_Lanes",
    ]
    eng = TrafficPredictionEngine(models_dir=PROJECT_ROOT / "saved_models")
    res_rf = eng.predict_batch(df_sc, model_name="random_forest", export_csv=False)
    res_xgb = eng.predict_batch(df_sc, model_name="xgboost", export_csv=False)
    assert len(res_rf) == 3 and len(res_xgb) == 3


def test_02_normal_excel_xlsx_upload():
    """Dataset 3: Normal Excel .xlsx file parses cleanly in memory."""
    df_src = make_controlled_traffic_df(10, with_targets=True)
    buf = io.BytesIO()
    df_src.to_excel(buf, index=False, engine="openpyxl")

    df_x, err_x = validate_and_load_uploaded_dataframe(MockUpload("survey.xlsx", buf.getvalue()))
    assert err_x is None
    assert df_x is not None and df_x.shape == (10, 10)


def test_03_mappable_columns_reordered_spaces_and_aliases():
    """Dataset 4: Different column order, spaces, mixed case, and Indonesian aliases map accurately."""
    df_src = make_controlled_traffic_df(8, with_targets=True)
    df_renamed = df_src[[
        "Approach_Lanes", "Queue_Length", "Green_Ratio", "Red_Time",
        "Effective_Green_Time", "Cycle_Time", "Degree_of_Saturation",
        "Capacity", "Traffic_Volume", "Delay",
    ]].rename(columns={
        "Traffic_Volume": "Volume Lalu Lintas",
        "Capacity": "KAPASITAS",
        "Degree_of_Saturation": "Derajat Kejenuhan",
        "Cycle_Time": "waktu siklus",
        "Effective_Green_Time": "Hijau Efektif",
        "Red_Time": "Waktu Merah",
        "Green_Ratio": "Rasio Hijau",
        "Approach_Lanes": "Jumlah Lajur",
        "Delay": "Tundaan",
        "Queue_Length": "Panjang Antrean",
    })

    rep = generate_compatibility_report(df_renamed, dataset_name="alias_test.csv")
    assert rep["training_ready"] is True
    assert rep["inference_ready"] is True
    assert rep["scenario_detected"] == "A_TRAINING_AND_EVALUATION"
    assert len(rep["missing_features"]) == 0
    assert len(rep["missing_targets"]) == 0

    mapped = apply_mapping(df_renamed, rep["mapping"])
    X, y = preprocess_data(mapped)
    assert list(X.columns) == [
        "Traffic_Volume", "Capacity", "Degree_of_Saturation", "Cycle_Time",
        "Effective_Green_Time", "Red_Time", "Green_Ratio", "Approach_Lanes",
    ]
    assert list(y.columns) == ["Delay", "Queue_Length"]


def test_04_incomplete_columns_scenario_c_rejected_cleanly():
    """Dataset 5: Incomplete feature schema triggers Scenario C without fabricating missing features."""
    df_incomplete = pd.DataFrame({
        "Traffic_Volume": [800.0, 900.0],
        "Capacity": [1000.0, 1000.0],
        "Delay": [30.0, 40.0],
    })
    rep = generate_compatibility_report(df_incomplete, dataset_name="incomplete.csv")
    assert rep["inference_ready"] is False
    assert rep["training_ready"] is False
    assert rep["scenario_detected"] == "C_INCOMPATIBLE_SCHEMA"
    assert len(rep["missing_features"]) == 6


def test_05_anti_leakage_post_split_imputation_strictly_uses_train_stats():
    """Dataset 6: Prove X_test extreme values NEVER leak into LeakageSafeImputer statistics."""
    df = make_controlled_traffic_df(20, with_targets=True, seed=7)
    X, y = preprocess_data(df, defer_imputation=True)

    # Inject NaN in train region and huge extreme value strictly in test region (chronological split)
    X.iloc[0, X.columns.get_loc("Traffic_Volume")] = np.nan
    X.iloc[18, X.columns.get_loc("Traffic_Volume")] = np.nan
    X.iloc[19, X.columns.get_loc("Traffic_Volume")] = 999_999.0  # strictly in test set!

    train_expected_mean = float(X.iloc[:16]["Traffic_Volume"].mean())
    global_leaked_mean = float(X["Traffic_Volume"].mean())
    assert abs(train_expected_mean - global_leaked_mean) > 10_000.0

    splits = split_and_impute_without_leakage(
        X, y, test_size=0.20, missing_strategy="mean", chronological=True
    )
    imputer: LeakageSafeImputer = splits["imputer"]
    assert imputer is not None
    # Imputer MUST match train-only mean, NEVER leaked global mean
    assert pytest.approx(train_expected_mean, rel=1e-6) == imputer.statistics_["Traffic_Volume"]
    assert pytest.approx(train_expected_mean, rel=1e-6) == float(splits["X_train"].iloc[0]["Traffic_Volume"])
    assert pytest.approx(train_expected_mean, rel=1e-6) == float(splits["X_test"].iloc[2]["Traffic_Volume"])
    assert splits["X_train"].isna().sum().sum() == 0
    assert splits["X_test"].isna().sum().sum() == 0


def test_06_duplicate_rows_and_cleaning_report_accounting():
    """Dataset 7: Duplicate rows, missing values, and physical anomalies are transparently counted."""
    df_base = make_controlled_traffic_df(10, with_targets=True, seed=11)
    # Add 2 exact duplicates
    df_dup = pd.concat([df_base, df_base.iloc[:2]], ignore_index=True)
    # Inject 1 missing feature row and 1 physically invalid row (Capacity <= 0)
    df_dup.loc[3, "Traffic_Volume"] = np.nan
    df_dup.loc[4, "Capacity"] = -50.0

    cleaned, report = clean_dataset_with_report(
        df_dup, missing_strategy="drop", drop_duplicates=True, quarantine_invalid_rows=True
    )
    assert isinstance(report, DatasetCleaningReport)
    assert report.initial_rows == 12
    assert report.duplicate_rows_removed == 2
    assert report.rows_dropped_missing == 1
    assert report.invalid_rows_quarantined == 1
    assert report.final_rows == 8
    assert len(cleaned) == 8
    assert len(report.quarantined_df) == 2
    assert "Quarantine_Reason" in report.quarantined_df.columns
    summary_dict = report.to_dict()
    assert summary_dict["final_rows"] == 8


def test_07_extra_metadata_and_categorical_columns_excluded_from_predictors():
    """Dataset 8: String/categorical metadata columns never crash RF or XGBoost training."""
    df = make_controlled_traffic_df(25, with_targets=True, seed=19)
    df["Intersection_Name"] = ["Simpang Oebobo" if i % 2 == 0 else "Simpang El Tari" for i in range(len(df))]
    df["Weather_Category"] = ["Cerah" if i % 3 else "Hujan Ringan" for i in range(len(df))]
    df["Observer_ID"] = [f"OBS-{i:02d}" for i in range(len(df))]

    cleaned, report = clean_dataset_with_report(df, missing_strategy="drop")
    assert set(report.metadata_columns_excluded) == {"Intersection_Name", "Weather_Category", "Observer_ID"}
    assert len(report.selected_features) == 8

    X, y = preprocess_data(df)
    assert list(X.columns) == report.selected_features
    assert "Intersection_Name" not in X.columns

    # Verify both RF and XGBoost fit cleanly without string-to-float crash
    rf = TrafficRandomForest(target_name="Delay", n_estimators=20, random_state=42)
    rf.train(X, y["Delay"])
    assert len(rf.predict(X)) == len(X)

    xgb = TrafficXGBoost(target_name="Delay", n_estimators=20, random_state=42)
    xgb.train(X, y["Delay"])
    assert len(xgb.predict(X)) == len(X)


def test_08_numeric_stored_as_text_and_indonesian_comma_decimals():
    """Dataset 9: Text-stored numbers, 2/3-digit comma decimals ('0,85', '0,444', '1,150'), and thousands normalize cleanly."""
    s_raw = pd.Series([" 850 ", "1.250,50", "0,85", "0,444", "1,150", "1,250.50", "N/A", "-"])
    s_num, coerced, unparseable = coerce_numeric_series(s_raw)
    assert unparseable == 0
    assert coerced == 6
    assert pytest.approx(850.0) == s_num.iloc[0]
    assert pytest.approx(1250.5) == s_num.iloc[1]
    assert pytest.approx(0.85) == s_num.iloc[2]
    assert pytest.approx(0.444) == s_num.iloc[3]
    assert pytest.approx(1.150) == s_num.iloc[4]
    assert pytest.approx(1250.5) == s_num.iloc[5]
    assert pd.isna(s_num.iloc[6]) and pd.isna(s_num.iloc[7])

    # End-to-end inference with comma decimals in DataFrame
    df_text = make_controlled_traffic_df(6, with_targets=False, seed=21).astype(str)
    df_text["Degree_of_Saturation"] = df_text["Degree_of_Saturation"].str.replace(".", ",", regex=False)
    df_text["Green_Ratio"] = df_text["Green_Ratio"].str.replace(".", ",", regex=False)

    transformer = TrafficInputTransformer()
    X_clean = transformer.validate_and_transform(df_text)
    assert len(X_clean) == 6
    assert X_clean.isna().sum().sum() == 0
    assert np.issubdtype(X_clean["Degree_of_Saturation"].dtype, np.number)


def test_09_small_dataset_and_subset_feature_transformer():
    """Dataset 10: Small datasets and subset-feature TrafficInputTransformer work without KeyError."""
    df_small = make_controlled_traffic_df(6, with_targets=True, seed=31)
    subset_cols = ["Traffic_Volume", "Capacity", "Degree_of_Saturation", "Approach_Lanes"]

    X, y = preprocess_data(df_small, feature_cols=subset_cols, target_cols=["Delay"])
    splits = split_and_impute_without_leakage(X, y, test_size=0.33, random_state=42, missing_strategy="drop")
    assert len(splits["X_train"]) == 4 and len(splits["X_test"]) == 2

    # Subset-feature TrafficInputTransformer must NOT raise KeyError for omitted signal timing columns
    subset_transformer = TrafficInputTransformer(feature_names=subset_cols)
    X_val = subset_transformer.validate_and_transform(splits["X_test"])
    assert list(X_val.columns) == subset_cols

    rf = TrafficRandomForest(target_name="Delay", n_estimators=15, random_state=42)
    rf.train(splits["X_train"], splits["y_train_delay"])
    preds = rf.predict(X_val)
    assert len(preds) == 2 and np.isfinite(preds).all()


def test_10_unlabeled_dataset_scenario_b_rf_and_xgboost_inference():
    """Dataset 11: Unlabeled dataset detected as Scenario B; RF & XGBoost predict without mutating disk."""
    df_unlabeled = make_controlled_traffic_df(8, with_targets=False, seed=41)
    rep = generate_compatibility_report(df_unlabeled, dataset_name="unlabeled_field.csv")
    assert rep["inference_ready"] is True
    assert rep["training_ready"] is False
    assert rep["scenario_detected"] == "B_INFERENCE_ONLY"

    engine = TrafficPredictionEngine(models_dir=PROJECT_ROOT / "saved_models")
    res_rf = engine.predict_batch(df_unlabeled, model_name="random_forest", export_csv=False)
    res_xgb = engine.predict_batch(df_unlabeled, model_name="xgboost", export_csv=False)

    assert len(res_rf) == 8 and len(res_xgb) == 8
    assert not res_rf["Predicted_Delay"].isna().any()
    assert not res_xgb["Predicted_Queue_Length"].isna().any()


def test_11_labeled_dataset_full_rf_xgb_train_save_load_eval_and_extreme_values(tmp_path):
    """Dataset 12: Full labeled dataset RF & XGBoost train, save/load, evaluation, extreme values, & export."""
    df_full = make_controlled_traffic_df(40, with_targets=True, seed=55)
    # Inject 2 extreme oversaturated rows (DS ~ 2.2) consistent with Q / c
    df_full.loc[0, "Capacity"] = 1000.0
    df_full.loc[0, "Traffic_Volume"] = 2200.0
    df_full.loc[0, "Degree_of_Saturation"] = 2.200
    df_full.loc[1, "Traffic_Volume"] = np.nan  # test leakage-free median imputation end-to-end

    X, y = preprocess_data(df_full, missing_strategy="median", defer_imputation=True)
    splits = split_and_impute_without_leakage(X, y, test_size=0.25, random_state=42, missing_strategy="median")
    X_train, X_test = splits["X_train"], splits["X_test"]
    imputer_stats = splits["imputer"].statistics_
    transformer = TrafficInputTransformer(feature_names=list(X_train.columns), imputer_stats=imputer_stats)

    for target in ("Delay", "Queue_Length"):
        y_tr = splits["y_train"][target]
        y_te = splits["y_test"][target]

        # Random Forest train -> save -> reload -> predict -> evaluate
        rf = TrafficRandomForest(target_name=target, n_estimators=30, random_state=42)
        rf.train(X_train, y_tr)
        rf_path = tmp_path / f"test_rf_{target.lower()}.joblib"
        rf.save(rf_path, transformer=transformer, metadata={"source_type": "user_test"})
        rf_loaded = TrafficRandomForest.load(rf_path)
        X_te_inf = rf_loaded.transformer.validate_and_transform(X_test)
        pred_rf = rf_loaded.predict(X_te_inf)
        metrics_rf = calculate_metrics(y_te, pred_rf)

        # XGBoost train -> save -> reload -> predict -> evaluate
        xgb = TrafficXGBoost(target_name=target, n_estimators=30, max_depth=4, learning_rate=0.08, random_state=42)
        xgb.train(X_train, y_tr)
        xgb_path = tmp_path / f"test_xgb_{target.lower()}.joblib"
        xgb.save(xgb_path, transformer=transformer, metadata={"source_type": "user_test"})
        xgb_loaded = TrafficXGBoost.load(xgb_path)
        pred_xgb = xgb_loaded.predict(xgb_loaded.transformer.validate_and_transform(X_test))
        metrics_xgb = calculate_metrics(y_te, pred_xgb)

        assert len(pred_rf) == len(y_te) == len(pred_xgb)
        assert np.isfinite(pred_rf).all() and np.isfinite(pred_xgb).all()
        assert metrics_rf["RMSE"] >= 0.0 and metrics_xgb["RMSE"] >= 0.0
        assert metrics_rf["MAE"] >= 0.0 and metrics_xgb["MAE"] >= 0.0

    # Verify export to isolated tmp CSV works cleanly
    export_df = X_test.copy()
    export_df["Predicted_Delay_RF"] = rf_loaded.predict(X_test)
    out_csv = tmp_path / "export_verified.csv"
    export_df.to_csv(out_csv, index=False)
    assert out_csv.exists() and len(pd.read_csv(out_csv)) == len(X_test)
