"""Session-Isolated Dual Inference Engine for Traffic ML Studio (Siklus 2).

Runs Random Forest and XGBoost simultaneously on identical, validated input rows
for unlabeled user datasets (Scenario B), supporting either:
1. Pretrained synthetic models (read-only shared TrafficPredictionEngine) with
   explicit synthetic-data disclaimers and verifiable out-of-domain detection.
2. User session-trained models (in-memory UserTrainingResult) strictly isolated
   to the active user session.

Never fabricates MAE/MSE/RMSE/R2 when actual ground-truth targets are absent,
and never writes user datasets or outputs to shared server storage.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from dataset.user_model_trainer import UserTrainingResult
from prediction.prediction_engine import TrafficPredictionEngine
from preprocessing.preprocessing import (
    DatasetCleaningReport,
    TrafficInputTransformer,
    clean_dataset_with_report,
)


# Verifiable training domain bounds from dataset/dummy_traffic.csv (1,500 synthetic samples)
SYNTHETIC_TRAINING_DOMAIN: Dict[str, Tuple[float, float]] = {
    "Traffic_Volume": (146.5, 2514.2),
    "Capacity": (602.0, 2198.0),
    "Degree_of_Saturation": (0.200, 1.419),
    "Cycle_Time": (50.0, 140.0),
    "Effective_Green_Time": (15.0, 75.0),
    "Red_Time": (15.0, 105.0),
    "Green_Ratio": (0.180, 0.650),
    "Approach_Lanes": (1.0, 4.0),
}

SYNTHETIC_MODEL_WARNING = (
    "PERINGATAN INTEGRITAS ILMIAH: Prediksi ini dihasilkan oleh model bawaan yang dilatih "
    "menggunakan dataset SINTETIS (formula Webster & Akcelik, dummy_traffic.csv), bukan model "
    "yang telah divalidasi secara empiris di lapangan. Karena dataset unggahan tidak memiliki "
    "kolom target aktual (Delay / Queue_Length), metrik akurasi (MAE, MSE, RMSE, R²) tidak "
    "dapat dihitung dan tidak diklaim."
)

USER_TRAINED_UNLABELED_WARNING = (
    "Prediksi ini menggunakan model yang dilatih secara in-memory pada sesi aktif Anda. "
    "Karena dataset inferensi ini tidak memuat target aktual, metrik akurasi aktual tidak dapat dihitung."
)


def detect_out_of_domain_rows(
    X_clean: pd.DataFrame,
    domain_bounds: Dict[str, Tuple[float, float]],
) -> Tuple[pd.Series, pd.Series]:
    """Flag rows whose feature values fall outside the verifiable training domain bounds."""
    reasons = pd.Series("", index=X_clean.index, dtype="object")
    for col, (lo, hi) in domain_bounds.items():
        if col not in X_clean.columns:
            continue
        vals = X_clean[col]
        below = vals < lo
        above = vals > hi
        if below.any():
            msg = f"{col} < {lo:.3g}"
            reasons = pd.Series(
                np.where(below, np.where(reasons == "", msg, reasons + "; " + msg), reasons),
                index=X_clean.index,
                dtype="object",
            )
        if above.any():
            msg = f"{col} > {hi:.3g}"
            reasons = pd.Series(
                np.where(above, np.where(reasons == "", msg, reasons + "; " + msg), reasons),
                index=X_clean.index,
                dtype="object",
            )
    flags = reasons != ""
    return flags, reasons


@dataclass
class DualInferenceResult:
    """In-memory result of side-by-side Random Forest and XGBoost batch inference."""

    dataset_name: str
    executed_at: str
    model_source: str  # 'pretrained_synthetic' | 'pretrained_synthetic_optimized' | 'user_session_trained'
    targets_predicted: List[str]
    results_df: pd.DataFrame
    comparison_summary: Dict[str, Dict[str, float]]
    cleaning_report: DatasetCleaningReport
    out_of_domain_count: int
    warnings: List[str] = field(default_factory=list)


class UserPredictionEngine:
    """Executes side-by-side Random Forest and XGBoost inference strictly in memory."""

    def __init__(self, pretrained_engine: Optional[TrafficPredictionEngine] = None):
        self.pretrained_engine = pretrained_engine

    def _resolve_models_and_schema(
        self,
        model_source: str,
        targets: Optional[List[str]],
        session_training: Optional[UserTrainingResult],
    ) -> Tuple[Dict[Tuple[str, str], Any], List[str], List[str], Dict[str, Tuple[float, float]], List[str]]:
        """Resolve paired RF & XGBoost model instances, expected features, targets, and domain bounds."""
        warnings_list: List[str] = []

        if model_source == "user_session_trained":
            if session_training is None or not session_training.models:
                raise ValueError(
                    "Belum ada model terlatih pada sesi pengguna aktif. "
                    "Jalankan Skenario A (Training) terlebih dahulu atau pilih model bawaan."
                )
            resolved_targets = targets or list(session_training.target_names)
            for tgt in resolved_targets:
                if ("random_forest", tgt) not in session_training.models or ("xgboost", tgt) not in session_training.models:
                    raise ValueError(f"Model sesi untuk target '{tgt}' tidak tersedia. Target terlatih: {session_training.target_names}")
            warnings_list.append(USER_TRAINED_UNLABELED_WARNING)
            return (
                session_training.models,
                list(session_training.feature_names),
                list(resolved_targets),
                dict(session_training.training_domain),
                warnings_list,
            )

        if self.pretrained_engine is None:
            raise RuntimeError("Pretrained TrafficPredictionEngine belum dikonfigurasi.")

        is_opt = "opt" in model_source.lower()
        rf_key = "random_forest_optimized" if is_opt else "random_forest"
        xgb_key = "xgboost_optimized" if is_opt else "xgboost"
        resolved_targets = targets or ["Delay", "Queue_Length"]

        models_map: Dict[Tuple[str, str], Any] = {}
        expected_features: Optional[List[str]] = None

        for tgt in resolved_targets:
            rf_inst = self.pretrained_engine.load_model(rf_key, tgt)
            xgb_inst = self.pretrained_engine.load_model(xgb_key, tgt)

            rf_feats = list(rf_inst.feature_names or TrafficInputTransformer.DEFAULT_FEATURES)
            xgb_feats = list(xgb_inst.feature_names or TrafficInputTransformer.DEFAULT_FEATURES)
            if rf_feats != xgb_feats:
                raise ValueError(
                    f"Ketidakcocokan urutan fitur metadata antara RF ({rf_feats}) dan XGBoost ({xgb_feats}) untuk target '{tgt}'."
                )
            if expected_features is None:
                expected_features = rf_feats
            elif expected_features != rf_feats:
                raise ValueError("Ketidakcocokan skema fitur antar target model.")

            models_map[("random_forest", tgt)] = rf_inst
            models_map[("xgboost", tgt)] = xgb_inst

        warnings_list.append(SYNTHETIC_MODEL_WARNING)
        return (
            models_map,
            expected_features or list(TrafficInputTransformer.DEFAULT_FEATURES),
            list(resolved_targets),
            dict(SYNTHETIC_TRAINING_DOMAIN),
            warnings_list,
        )

    def predict_dual(
        self,
        df_mapped: pd.DataFrame,
        dataset_name: str = "user_upload",
        model_source: str = "pretrained_synthetic",
        targets: Optional[List[str]] = None,
        missing_strategy: str = "drop",
        session_training: Optional[UserTrainingResult] = None,
    ) -> DualInferenceResult:
        """Validate schema, clean safely with quarantine, and run RF & XGBoost side-by-side."""
        models_map, expected_features, resolved_targets, domain_bounds, warnings_list = (
            self._resolve_models_and_schema(
                model_source=model_source,
                targets=targets,
                session_training=session_training,
            )
        )

        # Strict schema check before inference (never fabricate missing features)
        missing_cols = [c for c in expected_features if c not in df_mapped.columns]
        if missing_cols:
            raise ValueError(
                f"Skema fitur dataset tidak kompatibel dengan metadata model. "
                f"Kolom wajib yang belum tersedia: {missing_cols}. "
                f"Kolom yang dibutuhkan model: {expected_features}."
            )

        # Clean dataset with full row accounting & anomaly quarantine (preserve original row order, no duplicate drop)
        # If using session-trained model with frozen imputer_stats, preserve feature NaNs for transformer imputation
        sample_model = models_map[("random_forest", resolved_targets[0])]
        has_frozen_imputer = bool(getattr(getattr(sample_model, "transformer", None), "imputer_stats", None))
        cleaned_df, cleaning_report = clean_dataset_with_report(
            df_mapped,
            feature_cols=expected_features,
            target_cols=[],
            missing_strategy=missing_strategy,
            drop_duplicates=False,
            quarantine_invalid_rows=True,
            defer_feature_imputation=has_frozen_imputer and missing_strategy in ("mean", "median"),
            check_ds_consistency=False,
        )

        if cleaned_df.empty:
            raise ValueError(
                "Tidak ada baris valid yang tersisa untuk diprediksi setelah pembersihan nilai kosong dan validasi fisika."
            )

        # Prepare exact ordered feature matrix once using model's paired transformer
        X_clean = sample_model.transformer.validate_and_transform(cleaned_df[expected_features])
        if len(X_clean) != len(cleaned_df):
            raise RuntimeError("Inkonsistensi jumlah baris antara input bersih dan output transformasi.")

        # Detect verifiable out-of-domain rows
        ood_flags, ood_reasons = detect_out_of_domain_rows(X_clean, domain_bounds)
        ood_count = int(ood_flags.sum())
        if ood_count > 0:
            warnings_list.append(
                f"Terdeteksi {ood_count} dari {len(X_clean)} baris berada di luar rentang domain data latih "
                "(Out-of-Domain). Model pohon regresi (Random Forest & XGBoost) memiliki keterbatasan ekstrapolasi."
            )

        result_df = cleaned_df.copy().reset_index(drop=True)
        comparison_summary: Dict[str, Dict[str, float]] = {}

        for tgt in resolved_targets:
            rf_inst = models_map[("random_forest", tgt)]
            xgb_inst = models_map[("xgboost", tgt)]

            X_rf = rf_inst.transformer.validate_and_transform(cleaned_df[expected_features])
            X_xgb = xgb_inst.transformer.validate_and_transform(cleaned_df[expected_features])

            pred_rf = np.asarray(rf_inst.predict(X_rf), dtype=float)
            pred_xgb = np.asarray(xgb_inst.predict(X_xgb), dtype=float)

            if not (np.isfinite(pred_rf).all() and np.isfinite(pred_xgb).all()):
                raise ValueError(f"Output prediksi mengandung nilai NaN/Inf untuk target '{tgt}'.")

            abs_diff = np.abs(pred_rf - pred_xgb)
            denom = np.maximum(np.abs(pred_rf), 1e-6)
            pct_diff = (abs_diff / denom) * 100.0

            result_df[f"Predicted_{tgt}_RF"] = np.round(pred_rf, 2)
            result_df[f"Predicted_{tgt}_XGB"] = np.round(pred_xgb, 2)
            result_df[f"{tgt}_Abs_Diff"] = np.round(abs_diff, 2)
            result_df[f"{tgt}_Pct_Diff"] = np.round(pct_diff, 2)

            comparison_summary[tgt] = {
                "rf_mean": round(float(np.mean(pred_rf)), 2),
                "xgb_mean": round(float(np.mean(pred_xgb)), 2),
                "mean_abs_diff": round(float(np.mean(abs_diff)), 2),
                "max_abs_diff": round(float(np.max(abs_diff)), 2),
                "mean_pct_diff": round(float(np.mean(pct_diff)), 2),
            }

        result_df["Out_of_Domain_Flag"] = ood_flags.values
        result_df["Out_of_Domain_Reason"] = ood_reasons.values
        result_df["Model_Source"] = model_source
        result_df["Software_Version"] = "v1.6.2"
        timestamp_now = time.strftime("%Y-%m-%d %H:%M:%S")
        result_df["Prediction_Date"] = timestamp_now

        return DualInferenceResult(
            dataset_name=dataset_name,
            executed_at=timestamp_now,
            model_source=model_source,
            targets_predicted=resolved_targets,
            results_df=result_df,
            comparison_summary=comparison_summary,
            cleaning_report=cleaning_report,
            out_of_domain_count=ood_count,
            warnings=warnings_list,
        )
