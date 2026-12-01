"""Experiment Runner Module for Traffic Intersection Prediction (v1.2.0).

Primary experiment engine supporting:
- Multi-format dataset ingestion (CSV & Excel XLSX with sheet selection).
- Automated schema mapping and compatibility reporting.
- Source-based result isolation (synthetic, external, empirical) without overwriting v1.1.0 baseline.
- 5-Fold Cross-Validation strictly on training sets.
- Single-target (Delay only or Queue only) and dual-target predictive modeling.
- Comprehensive experiment metadata tracking.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from dataset.dataset_importer import inspect_dataset, load_dataset
from dataset.schema_mapper import (
    apply_mapping,
    generate_compatibility_report,
    get_mapping_report,
)
from evaluation.evaluation import (
    analyze_saturation_condition,
    calculate_metrics,
    compare_models,
    evaluate_model,
    save_metrics_summary,
)
from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from preprocessing.preprocessing import (
    preprocess_data,
    split_and_impute_without_leakage,
    split_dataset,
    TrafficInputTransformer,
)
from visualization.visualization import (
    plot_actual_vs_predicted,
    plot_correlation_matrix,
    plot_feature_importance,
    plot_metric_comparison,
    plot_residuals,
    plot_saturation_distribution,
    plot_traffic_distribution,
)

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Primary experiment engine comparing Random Forest and XGBoost across dataset sources."""

    def __init__(
        self,
        dataset_path: Union[str, Path] = "dataset/dummy_traffic.csv",
        sheet_name: Optional[Union[str, int]] = 0,
        source_type: Optional[str] = None,
        manual_mapping: Optional[Dict[str, str]] = None,
        declared_units: Optional[Dict[str, str]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        models_dir: Union[str, Path] = "saved_models",
        random_state: int = 42,
    ):
        self.dataset_path = Path(dataset_path)
        self.sheet_name = sheet_name
        self.manual_mapping = manual_mapping
        self.declared_units = declared_units
        self.random_state = random_state

        # Auto-detect source_type if not provided
        if source_type is None:
            path_str = str(self.dataset_path).lower()
            if "dummy_traffic" in path_str or "synthetic" in path_str:
                self.source_type = "synthetic"
            elif any(k in path_str for k in ["empiris", "survei", "kupang"]):
                self.source_type = "empirical"
            else:
                self.source_type = "external"
        else:
            self.source_type = source_type.lower()

        # Isolate results under results/<source_type>/ to prevent overwriting v1.1.0 baseline
        if output_dir is None:
            self.output_dir = Path("results") / self.source_type
        else:
            self.output_dir = Path(output_dir)

        self.models_dir = Path(models_dir)

        # Ensure isolated subdirectories exist
        (self.output_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "predictions").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "figures").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reports").mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.raw_df = None
        self.mapped_df = None
        self.compatibility_report = None
        self.splits = None
        self.experiment_records = []
        self.cv_records = []
        self.models = {}

    def run_cv(self, model, X_train: pd.DataFrame, y_train: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """Perform k-fold cross validation strictly on the training set."""
        n_samples = len(X_train)
        effective_folds = min(cv_folds, n_samples)
        if effective_folds < 2:
            logger.warning(f"Training set has only {n_samples} samples; skipping K-fold cross validation.")
            return {
                "CV_RMSE_Mean": 0.0,
                "CV_RMSE_Std": 0.0,
                "CV_R2_Mean": 0.0,
                "CV_R2_Std": 0.0,
            }

        kf = KFold(n_splits=effective_folds, shuffle=True, random_state=self.random_state)
        neg_mse_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_mean_squared_error")
        rmse_scores = np.sqrt(-neg_mse_scores)
        r2_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
        return {
            "CV_RMSE_Mean": round(float(np.mean(rmse_scores)), 4),
            "CV_RMSE_Std": round(float(np.std(rmse_scores)), 4),
            "CV_R2_Mean": round(float(np.mean(r2_scores)), 4),
            "CV_R2_Std": round(float(np.std(r2_scores)), 4),
        }

    def generate_visualizations(
        self,
        X_test: pd.DataFrame,
        df_comparison: pd.DataFrame,
        targets: List[str],
        predictions: Dict[str, Dict[str, np.ndarray]],
        feature_importances: Dict[str, Dict[str, pd.DataFrame]],
        y_test_dict: Dict[str, pd.Series],
    ) -> List[Path]:
        """Generate academic plots for available targets."""
        created = []
        fig_dir = self.output_dir / "figures"

        # 1. Traffic Volume Distribution (if present)
        if "Traffic_Volume" in self.mapped_df.columns:
            created.append(plot_traffic_distribution(self.mapped_df, output_dir=fig_dir))

        # 2. Degree of Saturation Distribution (if present)
        if "Degree_of_Saturation" in self.mapped_df.columns:
            created.append(plot_saturation_distribution(self.mapped_df, output_dir=fig_dir))

        # 3. Correlation Matrix (if >= 2 numeric cols)
        num_cols = self.mapped_df.select_dtypes(include=[np.number]).columns
        if len(num_cols) >= 2:
            created.append(plot_correlation_matrix(self.mapped_df[num_cols], output_dir=fig_dir))

        # 4. Metrics Comparison
        created.extend(plot_metric_comparison(df_comparison, output_dir=fig_dir))

        # 5. Target-specific plots
        if "Delay" in targets and "Delay" in predictions:
            y_true_d = y_test_dict["Delay"]
            y_rf_d = predictions["Delay"]["RF"]
            y_xgb_d = predictions["Delay"]["XGB"]
            created.append(
                plot_actual_vs_predicted(
                    y_true_d, y_rf_d, y_xgb_d, target_name="Delay", unit="s/pcu", output_dir=fig_dir
                )
            )
            created.append(
                plot_residuals(y_true_d, y_rf_d, y_xgb_d, target_name="Delay", unit="s/pcu", output_dir=fig_dir)
            )
            if "RF" in feature_importances["Delay"]:
                created.append(
                    plot_feature_importance(
                        feature_importances["Delay"]["RF"], "Random Forest", "Delay", output_dir=fig_dir
                    )
                )
            if "XGB" in feature_importances["Delay"]:
                created.append(
                    plot_feature_importance(
                        feature_importances["Delay"]["XGB"], "XGBoost", "Delay", output_dir=fig_dir
                    )
                )

        if "Queue_Length" in targets and "Queue_Length" in predictions:
            y_true_q = y_test_dict["Queue_Length"]
            y_rf_q = predictions["Queue_Length"]["RF"]
            y_xgb_q = predictions["Queue_Length"]["XGB"]
            created.append(
                plot_actual_vs_predicted(
                    y_true_q, y_rf_q, y_xgb_q, target_name="Queue Length", unit="meters", output_dir=fig_dir
                )
            )
            created.append(
                plot_residuals(y_true_q, y_rf_q, y_xgb_q, target_name="Queue Length", unit="meters", output_dir=fig_dir)
            )
            if "RF" in feature_importances["Queue_Length"]:
                created.append(
                    plot_feature_importance(
                        feature_importances["Queue_Length"]["RF"], "Random Forest", "Queue Length", output_dir=fig_dir
                    )
                )
            if "XGB" in feature_importances["Queue_Length"]:
                created.append(
                    plot_feature_importance(
                        feature_importances["Queue_Length"]["XGB"], "XGBoost", "Queue Length", output_dir=fig_dir
                    )
                )

        return created

    def run_pipeline(self, missing_strategy: str = "drop") -> Dict[str, Any]:
        """Execute full experimental pipeline with compatibility verification and isolated output."""
        start_time = time.time()
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
        exp_id = f"EXP-{self.source_type.upper()}-{time.strftime('%Y%m%d-%H%M%S')}"

        logger.info("=" * 75)
        logger.info(f"STARTING EXPERIMENT PIPELINE v1.2.0 [{exp_id}] (Source: {self.source_type})")
        logger.info("=" * 75)

        # 1. Loading dataset
        print(f"\n[1/10] Loading dataset from: {self.dataset_path}...")
        self.raw_df = load_dataset(self.dataset_path, sheet_name=self.sheet_name)
        info = inspect_dataset(self.raw_df)

        # 2. Schema compatibility analysis
        print("[2/10] Analyzing schema mapping and dataset compatibility...")
        self.compatibility_report = generate_compatibility_report(
            df=self.raw_df,
            dataset_name=self.dataset_path.name,
            source_type=self.source_type,
            manual_mapping=self.manual_mapping,
            declared_units=self.declared_units,
        )

        # Save compatibility report
        compat_file = self.output_dir / "reports" / "COMPATIBILITY_REPORT.md"
        with open(compat_file, "w", encoding="utf-8") as f:
            f.write(get_mapping_report(self.compatibility_report))

        print(f"       Compatibility Status: {self.compatibility_report['status']}")
        print(f"       Recommendation      : {self.compatibility_report['recommendation']}")

        # Enforce technical compatibility gate
        if self.compatibility_report["status"] == "NOT COMPATIBLE":
            msg = (
                f"Dataset '{self.dataset_path.name}' is NOT COMPATIBLE for predictive modeling.\n"
                f"Reason: {self.compatibility_report['recommendation']}\n"
                f"Full report saved at: {compat_file.resolve()}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # 3. Apply schema mapping
        print("[3/10] Applying schema mapping to standard features and targets...")
        self.mapped_df = apply_mapping(self.raw_df, self.compatibility_report["mapping"])

        # 4. Preprocessing & validation (defer statistical imputation until after split to prevent data leakage)
        print("[4/10] Running preprocessing with domain physical validations...")
        defer_imp = missing_strategy in ("mean", "median")
        X, y = preprocess_data(
            self.mapped_df,
            missing_strategy=missing_strategy,
            defer_imputation=defer_imp,
        )

        # 5. Train-test split (80:20, seed 42) + leakage-free post-split imputation fitted strictly on X_train
        print("[5/10] Splitting dataset into train (80%) and test (20%)...")
        if defer_imp:
            self.splits = split_and_impute_without_leakage(
                X,
                y,
                test_size=0.20,
                random_state=self.random_state,
                missing_strategy=missing_strategy,
            )
        else:
            self.splits = split_dataset(X, y, test_size=0.20, random_state=self.random_state)
        X_train, X_test = self.splits["X_train"], self.splits["X_test"]
        fitted_imputer = self.splits.get("imputer")
        imputer_stats = fitted_imputer.statistics_ if fitted_imputer is not None else None

        # 6. Model Training, 5-Fold Cross-Validation & Predictions
        print("[6/10] Running 5-Fold CV and training models on training set...")
        available_targets = list(y.columns)
        predictions = {}
        feature_importances = {}
        y_test_dict = {}
        self.experiment_records = []
        self.cv_records = []

        for target in available_targets:
            predictions[target] = {}
            feature_importances[target] = {}
            y_train_target = y.loc[X_train.index, target]
            y_test_target = y.loc[X_test.index, target]
            y_test_dict[target] = y_test_target

            # Pair with dedicated input transformer (carrying train-fitted imputer stats if applicable)
            input_transformer = TrafficInputTransformer(
                feature_names=list(X_train.columns),
                imputer_stats=imputer_stats,
            )

            # Train Random Forest
            rf_model = TrafficRandomForest(target_name=target, n_estimators=200, random_state=self.random_state)
            cv_rf = self.run_cv(rf_model.model, X_train, y_train_target)
            t0 = time.time()
            rf_model.train(X_train, y_train_target)
            t_rf = time.time() - t0
            pred_rf = rf_model.predict(X_test)
            fi_rf = rf_model.get_feature_importance()
            rf_save_path = self.models_dir / f"{self.source_type}_random_forest_{target.lower()}.joblib"

            predictions[target]["RF"] = pred_rf
            feature_importances[target]["RF"] = fi_rf

            rec_rf = evaluate_model("Random Forest", target, y_test_target, pred_rf)
            rec_rf.update({"Training_Time_s": round(t_rf, 3), **cv_rf, "Model_File": str(rf_save_path)})
            self.experiment_records.append(rec_rf)
            self.cv_records.append({"Model": "Random Forest", "Target": target, **cv_rf})

            # Save RF with metadata bundle
            meta_rf = {
                "training_dataset": self.dataset_path.name,
                "source_type": self.source_type,
                "training_date": timestamp_str,
                "evaluation_metrics": rec_rf,
                "software_version": "v1.3.0",
            }
            rf_model.save(rf_save_path, metadata=meta_rf, transformer=input_transformer)

            # Train XGBoost
            xgb_model = TrafficXGBoost(
                target_name=target, n_estimators=200, max_depth=5, learning_rate=0.05, random_state=self.random_state
            )
            cv_xgb = self.run_cv(xgb_model.model, X_train, y_train_target)
            t0 = time.time()
            xgb_model.train(X_train, y_train_target)
            t_xgb = time.time() - t0
            pred_xgb = xgb_model.predict(X_test)
            fi_xgb = xgb_model.get_feature_importance()
            xgb_save_path = self.models_dir / f"{self.source_type}_xgboost_{target.lower()}.joblib"

            predictions[target]["XGB"] = pred_xgb
            feature_importances[target]["XGB"] = fi_xgb

            rec_xgb = evaluate_model("XGBoost", target, y_test_target, pred_xgb)
            rec_xgb.update({"Training_Time_s": round(t_xgb, 3), **cv_xgb, "Model_File": str(xgb_save_path)})
            self.experiment_records.append(rec_xgb)
            self.cv_records.append({"Model": "XGBoost", "Target": target, **cv_xgb})

            # Save XGB with metadata bundle
            meta_xgb = {
                "training_dataset": self.dataset_path.name,
                "source_type": self.source_type,
                "training_date": timestamp_str,
                "evaluation_metrics": rec_xgb,
                "software_version": "v1.3.0",
            }
            xgb_model.save(xgb_save_path, metadata=meta_xgb, transformer=input_transformer)

        # 7. Evaluate and compare models
        print("[7/10] Computing comparison metrics and selecting best models...")
        df_comparison, best_models = compare_models(self.experiment_records)
        df_cv = pd.DataFrame(self.cv_records)

        # Save metrics CSVs
        save_metrics_summary(df_comparison, self.output_dir / "metrics" / "model_comparison.csv")
        test_cols = ["Model", "Target", "MAE", "MSE", "RMSE", "R2", "Training_Time_s"]
        df_comparison[test_cols].to_csv(self.output_dir / "metrics" / "test_metrics.csv", index=False)
        df_cv.to_csv(self.output_dir / "metrics" / "cv_metrics.csv", index=False)

        # 8. Visualizations
        print("[8/10] Generating academic visualization figures...")
        created_figs = self.generate_visualizations(
            X_test, df_comparison, available_targets, predictions, feature_importances, y_test_dict
        )

        # 9. Save predictions and operational analysis
        print("[9/10] Saving test predictions and operational breakdown...")
        df_pred = X_test.copy()
        for target in available_targets:
            df_pred[f"Actual_{target}"] = y_test_dict[target].values
            df_pred[f"Predicted_{target}_RF"] = np.round(predictions[target]["RF"], 2)
            df_pred[f"Predicted_{target}_XGB"] = np.round(predictions[target]["XGB"], 2)

        pred_file = self.output_dir / "predictions" / "test_set_predictions.csv"
        df_pred.to_csv(pred_file, index=False)

        # Operational condition breakdown if Degree_of_Saturation present
        if "Degree_of_Saturation" in df_pred.columns:
            df_sat = analyze_saturation_condition(df_pred, ds_col="Degree_of_Saturation")
            sat_file = self.output_dir / "reports" / "operational_saturation_breakdown.csv"
            agg_cols = [c for c in df_sat.columns if c.startswith("Actual_") or c.startswith("Predicted_")]
            if agg_cols:
                df_sat.groupby("Operational_Condition")[agg_cols].mean().round(2).to_csv(sat_file)

        # 10. Metadata and experiment report
        print("[10/10] Saving experiment metadata and final report...")
        elapsed_total = time.time() - start_time

        metadata = {
            "experiment_id": exp_id,
            "timestamp": timestamp_str,
            "dataset_source": self.source_type,
            "dataset_filename": self.dataset_path.name,
            "sample_counts": {
                "total_rows": len(self.raw_df),
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            },
            "features_used": list(X.columns),
            "targets_evaluated": available_targets,
            "models_tested": ["Random Forest", "XGBoost"],
            "split_strategy": "Train 80% / Test 20%, random_state=42",
            "random_seed": self.random_state,
            "elapsed_seconds": round(elapsed_total, 2),
            "metrics_summary": df_comparison.to_dict(orient="records"),
        }

        meta_file = self.output_dir / "reports" / "experiment_metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # Generate markdown report
        rep_file = self.output_dir / "reports" / "EXPERIMENT_REPORT.md"
        self._write_markdown_report(rep_file, exp_id, timestamp_str, elapsed_total, df_comparison, df_cv, best_models, X.columns, available_targets)

        logger.info(f"Experiment [{exp_id}] completed successfully in {elapsed_total:.2f} seconds.")
        return {
            "experiment_id": exp_id,
            "source_type": self.source_type,
            "df_comparison": df_comparison,
            "df_cv": df_cv,
            "best_models": best_models,
            "created_figures": created_figs,
            "elapsed_seconds": elapsed_total,
            "output_dir": str(self.output_dir),
        }

    def _write_markdown_report(
        self,
        report_path: Path,
        exp_id: str,
        timestamp: str,
        elapsed: float,
        df_comp: pd.DataFrame,
        df_cv: pd.DataFrame,
        best_models: Dict[str, Any],
        features: List[str],
        targets: List[str],
    ) -> None:
        """Write structured markdown report for the specific experiment."""
        content = f"""# LAPORAN EKSPERIMEN MACHINE LEARNING v1.2.0
## Sumber Dataset: `{self.source_type.upper()}` | ID: `{exp_id}`

- **Waktu Eksekusi**: {timestamp}
- **Durasi Eksekusi**: {elapsed:.2f} detik
- **File Dataset**: `{self.dataset_path.name}`
- **Direktori Output**: `{self.output_dir}`
- **Fitur Digunakan ({len(features)})**: {list(features)}
- **Target Diuji ({len(targets)})**: {targets}

---

## 1. Hasil Evaluasi Test Set Independen

| Model | Target | MAE | MSE | RMSE | R² Score |
|:---|:---|:---:|:---:|:---:|:---:|
"""
        for _, r in df_comp.iterrows():
            content += f"| {r['Model']} | {r['Target']} | {r['MAE']:.4f} | {r['MSE']:.4f} | {r['RMSE']:.4f} | {r['R2']:.4f} |\n"

        content += """
---

## 2. Hasil 5-Fold Cross-Validation (Training Set)

| Model | Target | CV RMSE (Mean) | CV RMSE (Std) | CV R² (Mean) | CV R² (Std) |
|:---|:---|:---:|:---:|:---:|:---:|
"""
        for _, r in df_cv.iterrows():
            content += f"| {r['Model']} | {r['Target']} | {r['CV_RMSE_Mean']:.4f} | {r['CV_RMSE_Std']:.4f} | {r['CV_R2_Mean']:.4f} | {r['CV_R2_Std']:.4f} |\n"

        content += """
---

## 3. Penentuan Model Terbaik

"""
        for target, binfo in best_models.items():
            content += f"### A. Target: {target}\n"
            content += f"- **Model Terbaik**: **{binfo['best_model']}**\n"
            content += f"- **Test Metrik**: RMSE = {binfo['best_rmse']:.4f}, MAE = {binfo['best_mae']:.4f}, R² = {binfo['best_r2']:.4f}\n"
            content += f"- **Justifikasi Teknis**: {binfo['explanation']}\n\n"

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(content)
