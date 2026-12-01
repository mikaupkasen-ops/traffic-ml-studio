"""Session-Isolated User Model Trainer for Traffic ML Studio (Siklus 2).

Trains Random Forest and XGBoost regression models strictly in-memory on
user-uploaded labeled datasets (Scenario A) without modifying or overwriting
saved_models/ or historical research artifacts.

Scientific & Anti-Leakage Guarantees:
- Metadata and text columns are explicitly excluded from predictors X.
- Target rows with missing ground truth are quarantined (never imputed).
- Train/test split occurs BEFORE statistical imputation; LeakageSafeImputer
  is fitted strictly on X_train and applied to X_test and future inference.
- Random Forest and XGBoost are trained separately per target and evaluated
  on the exact same held-out test set (X_test, y_test).
- Undefined R2 (e.g. constant target or < 2 test samples) is returned as None
  ("Tidak tersedia"), never coerced to 0.0.
- Supports chronological split when a time column is detected or requested.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from preprocessing.preprocessing import (
    DatasetCleaningReport,
    TrafficInputTransformer,
    clean_dataset_with_report,
    split_and_impute_without_leakage,
)


MIN_TRAINING_ROWS_DEFAULT = 10
TIME_COLUMN_KEYWORDS = (
    "timestamp",
    "datetime",
    "date",
    "tanggal",
    "waktu_pengamatan",
    "waktu_survei",
    "time_period",
    "jam_survei",
    "periode",
)


def detect_time_columns(df: pd.DataFrame) -> List[str]:
    """Detect columns likely representing timestamps or chronological ordering."""
    detected: List[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            detected.append(col)
            continue
        norm = str(col).strip().lower().replace(" ", "_")
        if any(kw in norm for kw in TIME_COLUMN_KEYWORDS):
            detected.append(col)
    return detected


def safe_regression_metrics(
    y_true: Any,
    y_pred: Any,
) -> Dict[str, Optional[float]]:
    """Compute MAE, MSE, RMSE, and safe R2 (returns None when R2 is undefined)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    if not (np.isfinite(y_t).all() and np.isfinite(y_p).all()):
        raise ValueError("Non-finite (NaN/Inf) values detected in evaluation arrays.")

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))

    r2_val: Optional[float]
    if len(y_t) < 2 or float(np.var(y_t)) == 0.0:
        r2_val = None
    else:
        raw_r2 = float(r2_score(y_t, y_p))
        r2_val = round(raw_r2, 4) if np.isfinite(raw_r2) else None

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": r2_val,
    }


@dataclass
class UserTrainingResult:
    """In-memory container holding a single user session's trained models and evaluation."""

    dataset_name: str
    trained_at: str
    feature_names: List[str]
    target_names: List[str]
    split_mode: str
    test_size: float
    random_state: int
    n_train: int
    n_test: int
    cleaning_report: DatasetCleaningReport
    models: Dict[Tuple[str, str], Any]  # (algo_slug, target_name) -> TrafficRandomForest | TrafficXGBoost
    evaluation_df: pd.DataFrame
    target_summaries: Dict[str, Dict[str, Any]]
    test_predictions_df: pd.DataFrame
    feature_importances: Dict[Tuple[str, str], pd.DataFrame]
    training_domain: Dict[str, Tuple[float, float]]
    warnings: List[str] = field(default_factory=list)
    time_columns_detected: List[str] = field(default_factory=list)
    imputer_stats: Optional[Dict[str, float]] = None


class UserModelTrainer:
    """Trains and compares Random Forest and XGBoost on a user's labeled dataset strictly in-memory."""

    def __init__(
        self,
        min_rows: int = MIN_TRAINING_ROWS_DEFAULT,
        n_estimators: int = 200,
        random_state: int = 42,
        cv_folds: int = 5,
    ):
        self.min_rows = min_rows
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.cv_folds = cv_folds

    def _compute_cv_rmse(
        self,
        estimator: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        chronological: bool,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Run CV strictly inside X_train without leaking X_test."""
        n_train = len(X_train)
        if n_train < 4:
            return None, None
        n_splits = min(self.cv_folds, max(2, n_train // 2))
        if n_splits < 2:
            return None, None

        if chronological:
            splitter = TimeSeriesSplit(n_splits=n_splits)
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        try:
            neg_mse = cross_val_score(
                estimator, X_train, y_train, cv=splitter, scoring="neg_mean_squared_error", n_jobs=1
            )
            rmse_scores = np.sqrt(-neg_mse)
            if not np.isfinite(rmse_scores).all():
                return None, None
            return round(float(np.mean(rmse_scores)), 4), round(float(np.std(rmse_scores)), 4)
        except Exception:
            return None, None

    def train_and_evaluate(
        self,
        df_mapped: pd.DataFrame,
        dataset_name: str = "user_dataset",
        feature_cols: Optional[List[str]] = None,
        target_cols: Optional[List[str]] = None,
        missing_strategy: str = "drop",
        test_size: float = 0.20,
        chronological: Optional[bool] = None,
        time_column: Optional[str] = None,
        check_ds_consistency: bool = False,
    ) -> UserTrainingResult:
        """Clean, split without leakage, train RF & XGBoost per target, and evaluate on identical test set."""
        warnings_list: List[str] = []
        time_cols = detect_time_columns(df_mapped)

        # Sort chronologically before cleaning if a time column is used for chronological split
        work_df = df_mapped.copy()
        use_chronological = bool(chronological) if chronological is not None else False
        if use_chronological and time_column and time_column in work_df.columns:
            try:
                parsed_time = pd.to_datetime(work_df[time_column], errors="coerce")
                if parsed_time.notna().all():
                    work_df = work_df.assign(_sort_ts=parsed_time).sort_values("_sort_ts").drop(columns=["_sort_ts"]).reset_index(drop=True)
            except Exception:
                warnings_list.append(f"Kolom waktu '{time_column}' tidak dapat diurutkan otomatis; menggunakan urutan baris asli.")
        elif time_cols and not use_chronological:
            warnings_list.append(
                f"Terdeteksi kolom waktu {time_cols}. Split acak digunakan; pertimbangkan chronological split jika data bersifat deret waktu (time-series)."
            )

        defer_imp = missing_strategy in ("mean", "median")
        cleaned_df, cleaning_report = clean_dataset_with_report(
            work_df,
            feature_cols=feature_cols,
            target_cols=target_cols,
            missing_strategy=missing_strategy,
            drop_duplicates=True,
            quarantine_invalid_rows=True,
            defer_feature_imputation=defer_imp,
            check_ds_consistency=check_ds_consistency,
        )

        selected_features = list(cleaning_report.selected_features)
        selected_targets = list(cleaning_report.selected_targets)

        if not selected_targets:
            raise ValueError(
                "Dataset tidak memiliki kolom target valid ('Delay' atau 'Queue_Length') untuk training. "
                "Gunakan Skenario B (Dual Inference) untuk dataset tanpa target."
            )
        if not selected_features:
            raise ValueError("Tidak ada fitur prediktor numerik valid yang dapat digunakan untuk training.")

        # Ensure strict target-leakage prevention
        for tgt in selected_targets:
            if tgt in selected_features:
                raise ValueError(f"Target leakage terdeteksi: kolom target '{tgt}' tidak boleh masuk sebagai fitur prediktor.")

        n_clean = len(cleaned_df)
        if n_clean < self.min_rows:
            raise ValueError(
                f"Jumlah baris valid terlalu kecil untuk training yang dapat dipertanggungjawabkan "
                f"({n_clean} baris valid setelah pembersihan; minimal {self.min_rows} baris). "
                "Tambahkan sampel data atau gunakan inferensi pada model bawaan."
            )

        X = cleaned_df[selected_features].copy()
        y = cleaned_df[selected_targets].copy()

        # Leakage-free train/test split + post-split imputation strictly fitted on X_train
        splits = split_and_impute_without_leakage(
            X=X,
            y=y,
            test_size=test_size,
            random_state=self.random_state,
            missing_strategy=missing_strategy,
            chronological=use_chronological,
        )
        X_train: pd.DataFrame = splits["X_train"]
        X_test: pd.DataFrame = splits["X_test"]
        y_train_df: pd.DataFrame = splits["y_train"]
        y_test_df: pd.DataFrame = splits["y_test"]
        fitted_imputer = splits.get("imputer")
        imputer_stats = dict(fitted_imputer.statistics_) if fitted_imputer is not None else None
        imp_counts = splits.get("imputation_counts", {})
        cleaning_report.values_imputed += int(imp_counts.get("train_imputed", 0)) + int(imp_counts.get("test_imputed", 0))

        if len(X_train) < 3 or len(X_test) < 2:
            raise ValueError(
                f"Partisi train/test tidak memadai (Train={len(X_train)}, Test={len(X_test)}). "
                "Minimal diperlukan 3 sampel latih dan 2 sampel uji agar evaluasi regresi valid."
            )

        if len(X_test) < 5:
            warnings_list.append(
                f"Ukuran data uji relatif kecil ({len(X_test)} baris). Interpretasikan metrik evaluasi dengan hati-hati."
            )

        # Record numeric bounds strictly from X_train for verifiable out-of-domain checks
        training_domain: Dict[str, Tuple[float, float]] = {
            col: (float(X_train[col].min()), float(X_train[col].max()))
            for col in selected_features
        }

        timestamp_now = time.strftime("%Y-%m-%d %H:%M:%S")
        trained_models: Dict[Tuple[str, str], Any] = {}
        feature_importances: Dict[Tuple[str, str], pd.DataFrame] = {}
        eval_rows: List[Dict[str, Any]] = []
        target_summaries: Dict[str, Dict[str, Any]] = {}
        test_pred_df = X_test.copy().reset_index(drop=True)

        for target in selected_targets:
            y_tr = y_train_df[target]
            y_te = y_test_df[target]
            test_pred_df[f"Actual_{target}"] = y_te.values

            # Consistent preprocessing transformer paired with each model (frozen X_train imputer stats)
            transformer = TrafficInputTransformer(
                feature_names=selected_features,
                imputer_stats=imputer_stats,
            )

            # 1. Train Random Forest (separate per target; n_jobs=1 avoids OpenMP/loky
            # thread-pool thrashing on 1-vCPU Linux cloud containers while keeping identical trees)
            rf = TrafficRandomForest(
                target_name=target,
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=1,
            )
            cv_rf_mean, cv_rf_std = self._compute_cv_rmse(rf.model, X_train, y_tr, use_chronological)
            t0 = time.time()
            rf.train(X_train, y_tr)
            t_rf = round(time.time() - t0, 3)
            rf.transformer = transformer
            rf.metadata = {
                "model_name": "Random Forest",
                "target_name": target,
                "source_type": "user_session",
                "training_dataset": dataset_name,
                "training_date": timestamp_now,
                "feature_names": list(selected_features),
                "training_domain": training_domain,
                "split_mode": "chronological" if use_chronological else "random",
            }
            pred_rf = rf.predict(transformer.validate_and_transform(X_test))
            metrics_rf = safe_regression_metrics(y_te, pred_rf)
            rf.metadata["evaluation_metrics"] = dict(metrics_rf)

            trained_models[("random_forest", target)] = rf
            feature_importances[("random_forest", target)] = rf.get_feature_importance()
            test_pred_df[f"Predicted_{target}_RF"] = np.round(pred_rf, 4)

            eval_rows.append({
                "Model": "Random Forest",
                "Target": target,
                "MAE": metrics_rf["MAE"],
                "MSE": metrics_rf["MSE"],
                "RMSE": metrics_rf["RMSE"],
                "R2": metrics_rf["R2"],
                "CV_RMSE_Mean": cv_rf_mean,
                "CV_RMSE_Std": cv_rf_std,
                "Training_Time_s": t_rf,
                "Test_Samples": len(y_te),
            })

            # 2. Train XGBoost (separate per target, exact same X_train/y_tr and X_test/y_te;
            # n_jobs=1 prevents OpenMP thread contention on shared 1-vCPU cloud containers)
            xgb = TrafficXGBoost(
                target_name=target,
                n_estimators=self.n_estimators,
                max_depth=5,
                learning_rate=0.05,
                random_state=self.random_state,
                n_jobs=1,
            )
            cv_xgb_mean, cv_xgb_std = self._compute_cv_rmse(xgb.model, X_train, y_tr, use_chronological)
            t0 = time.time()
            xgb.train(X_train, y_tr)
            t_xgb = round(time.time() - t0, 3)
            xgb.transformer = transformer
            xgb.metadata = {
                "model_name": "XGBoost",
                "target_name": target,
                "source_type": "user_session",
                "training_dataset": dataset_name,
                "training_date": timestamp_now,
                "feature_names": list(selected_features),
                "training_domain": training_domain,
                "split_mode": "chronological" if use_chronological else "random",
            }
            pred_xgb = xgb.predict(transformer.validate_and_transform(X_test))
            metrics_xgb = safe_regression_metrics(y_te, pred_xgb)
            xgb.metadata["evaluation_metrics"] = dict(metrics_xgb)

            trained_models[("xgboost", target)] = xgb
            feature_importances[("xgboost", target)] = xgb.get_feature_importance()
            test_pred_df[f"Predicted_{target}_XGB"] = np.round(pred_xgb, 4)

            eval_rows.append({
                "Model": "XGBoost",
                "Target": target,
                "MAE": metrics_xgb["MAE"],
                "MSE": metrics_xgb["MSE"],
                "RMSE": metrics_xgb["RMSE"],
                "R2": metrics_xgb["R2"],
                "CV_RMSE_Mean": cv_xgb_mean,
                "CV_RMSE_Std": cv_xgb_std,
                "Training_Time_s": t_xgb,
                "Test_Samples": len(y_te),
            })

            # Balanced multi-metric explanation (never claiming superiority from a single metric alone)
            rf_r2_txt = f"{metrics_rf['R2']:.4f}" if metrics_rf["R2"] is not None else "Tidak tersedia"
            xgb_r2_txt = f"{metrics_xgb['R2']:.4f}" if metrics_xgb["R2"] is not None else "Tidak tersedia"
            lower_rmse_model = "Random Forest" if metrics_rf["RMSE"] <= metrics_xgb["RMSE"] else "XGBoost"
            lower_mae_model = "Random Forest" if metrics_rf["MAE"] <= metrics_xgb["MAE"] else "XGBoost"
            if lower_rmse_model == lower_mae_model:
                verdict_note = (
                    f"Pada test set yang sama ({len(y_te)} sampel), {lower_rmse_model} mencatat RMSE dan MAE lebih rendah "
                    f"(RF: RMSE={metrics_rf['RMSE']:.4f}, MAE={metrics_rf['MAE']:.4f}, R²={rf_r2_txt} | "
                    f"XGB: RMSE={metrics_xgb['RMSE']:.4f}, MAE={metrics_xgb['MAE']:.4f}, R²={xgb_r2_txt})."
                )
            else:
                verdict_note = (
                    f"Hasil komparasi beragam antar metrik pada test set ({len(y_te)} sampel): "
                    f"{lower_rmse_model} unggul pada RMSE sedangkan {lower_mae_model} unggul pada MAE "
                    f"(RF: RMSE={metrics_rf['RMSE']:.4f}, MAE={metrics_rf['MAE']:.4f}, R²={rf_r2_txt} | "
                    f"XGB: RMSE={metrics_xgb['RMSE']:.4f}, MAE={metrics_xgb['MAE']:.4f}, R²={xgb_r2_txt}). "
                    "Pertimbangkan kedua metrik serta kestabilan CV sebelum memilih model."
                )

            target_summaries[target] = {
                "rf_metrics": metrics_rf,
                "xgb_metrics": metrics_xgb,
                "lower_rmse_model": lower_rmse_model,
                "lower_mae_model": lower_mae_model,
                "explanation": verdict_note,
            }

        eval_df = pd.DataFrame(eval_rows)

        return UserTrainingResult(
            dataset_name=dataset_name,
            trained_at=timestamp_now,
            feature_names=selected_features,
            target_names=selected_targets,
            split_mode="chronological" if use_chronological else "random",
            test_size=test_size,
            random_state=self.random_state,
            n_train=len(X_train),
            n_test=len(X_test),
            cleaning_report=cleaning_report,
            models=trained_models,
            evaluation_df=eval_df,
            target_summaries=target_summaries,
            test_predictions_df=test_pred_df,
            feature_importances=feature_importances,
            training_domain=training_domain,
            warnings=warnings_list,
            time_columns_detected=time_cols,
            imputer_stats=imputer_stats,
        )
