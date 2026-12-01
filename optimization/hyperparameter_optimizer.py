"""Hyperparameter Optimization Module for Traffic Intersection Prediction (v1.4.0).

Supports:
- Systematic parameter search via GridSearchCV and RandomizedSearchCV.
- Strict data leakage prevention: CV strictly executed on training set (80%).
- Target-specific optimization for Delay and Queue_Length across Random Forest & XGBoost.
- Baseline vs Optimized performance comparison across MAE, MSE, RMSE, R², and CV stability.
- Serializing optimized models with TrafficInputTransformer and comprehensive metadata into saved_models/.
- Exporting isolated optimization artifacts to results/optimization/hyperparameter/.
"""

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from xgboost import XGBRegressor

from evaluation.evaluation import calculate_metrics
from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from preprocessing.preprocessing import (
    TrafficInputTransformer,
    load_dataset,
    preprocess_data,
    split_dataset,
)

logger = logging.getLogger(__name__)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as a Markdown table without requiring tabulate."""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        row_vals = [str(val) for val in row]
        lines.append("| " + " | ".join(row_vals) + " |")
    return "\n".join(lines)


class HyperparameterOptimizer:
    """Orchestrates systematic hyperparameter tuning for Random Forest and XGBoost."""

    DEFAULT_RF_PARAM_DIST = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5, 1.0],
    }

    DEFAULT_XGB_PARAM_DIST = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
        "reg_alpha": [0.0, 0.01, 0.1, 1.0],
        "reg_lambda": [1.0, 2.0, 5.0, 10.0],
    }

    def __init__(
        self,
        output_dir: Union[str, Path] = "results/optimization/hyperparameter",
        models_dir: Union[str, Path] = "saved_models",
        cv_folds: int = 5,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        """Initialize HyperparameterOptimizer."""
        self.output_dir = Path(output_dir)
        self.models_dir = Path(models_dir)
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "figures").mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def get_search_space(self, model_name: str) -> Dict[str, List[Any]]:
        """Return recommended hyperparameter search space for specified algorithm."""
        m_lower = model_name.lower().strip()
        if "forest" in m_lower or "rf" in m_lower:
            return dict(self.DEFAULT_RF_PARAM_DIST)
        elif "xgb" in m_lower or "boost" in m_lower:
            return dict(self.DEFAULT_XGB_PARAM_DIST)
        else:
            raise ValueError(f"Unknown model '{model_name}'. Choose 'random_forest' or 'xgboost'.")

    def _compute_cv_metrics(
        self,
        estimator: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Dict[str, float]:
        """Compute K-fold cross-validation RMSE and R2 on training set strictly."""
        n_samples = len(X_train)
        effective_folds = min(self.cv_folds, n_samples)
        if effective_folds < 2:
            return {
                "CV_RMSE_Mean": 0.0,
                "CV_RMSE_Std": 0.0,
                "CV_R2_Mean": 0.0,
                "CV_R2_Std": 0.0,
            }

        kf = KFold(n_splits=effective_folds, shuffle=True, random_state=self.random_state)
        neg_mse = cross_val_score(estimator, X_train, y_train, cv=kf, scoring="neg_mean_squared_error", n_jobs=self.n_jobs)
        rmse_scores = np.sqrt(-neg_mse)
        r2_scores = cross_val_score(estimator, X_train, y_train, cv=kf, scoring="r2", n_jobs=self.n_jobs)

        return {
            "CV_RMSE_Mean": round(float(np.mean(rmse_scores)), 4),
            "CV_RMSE_Std": round(float(np.std(rmse_scores)), 4),
            "CV_R2_Mean": round(float(np.mean(r2_scores)), 4),
            "CV_R2_Std": round(float(np.std(r2_scores)), 4),
        }

    def optimize_target(
        self,
        model_name: str,
        target_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        search_method: str = "randomized",
        n_iter: int = 30,
        custom_param_grid: Optional[Dict[str, List[Any]]] = None,
        source_type: str = "synthetic",
        dataset_name: str = "dummy_traffic.csv",
    ) -> Dict[str, Any]:
        """Perform hyperparameter search strictly on training set and evaluate on test set.

        Parameters
        ----------
        model_name : str
            'random_forest' or 'xgboost'.
        target_name : str
            'Delay' or 'Queue_Length'.
        X_train, y_train : pd.DataFrame, pd.Series
            Training features and target.
        X_test, y_test : pd.DataFrame, pd.Series
            Held-out independent test set.
        search_method : str
            'randomized' or 'grid'.
        n_iter : int
            Number of iterations for RandomizedSearchCV.
        custom_param_grid : dict, optional
            Custom parameter search space.
        source_type : str
            Dataset source tag ('synthetic', 'external', 'empirical').
        dataset_name : str
            Filename of source dataset.

        Returns
        -------
        dict
            Comprehensive optimization record comparing baseline and tuned performance.
        """
        m_lower = model_name.lower().strip()
        is_rf = "forest" in m_lower or "rf" in m_lower
        algorithm_name = "Random Forest" if is_rf else "XGBoost"
        algorithm_slug = "random_forest" if is_rf else "xgboost"
        target_slug = "delay" if "delay" in target_name.lower() else "queue_length"

        logger.info(f"[{algorithm_name} | {target_name}] Starting {search_method.upper()} optimization...")
        param_space = custom_param_grid or self.get_search_space(algorithm_slug)

        # 1. Base Estimator setup
        if is_rf:
            base_estimator = RandomForestRegressor(random_state=self.random_state, n_jobs=self.n_jobs)
            default_baseline_params = {"n_estimators": 200, "random_state": self.random_state}
            baseline_model = RandomForestRegressor(**default_baseline_params, n_jobs=self.n_jobs)
        else:
            base_estimator = XGBRegressor(random_state=self.random_state, n_jobs=self.n_jobs, objective="reg:squarederror")
            default_baseline_params = {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "random_state": self.random_state}
            baseline_model = XGBRegressor(**default_baseline_params, n_jobs=self.n_jobs, objective="reg:squarederror")

        # 2. Evaluate Baseline Model (Strictly on Training & Tested on X_test)
        t_base_start = time.time()
        cv_base = self._compute_cv_metrics(baseline_model, X_train, y_train)
        baseline_model.fit(X_train, y_train)
        t_base_train = time.time() - t_base_start

        y_pred_base = baseline_model.predict(X_test)
        metrics_base = calculate_metrics(y_test, y_pred_base)
        baseline_record = {
            "Type": "Baseline",
            "Model": algorithm_name,
            "Target": target_name,
            "Parameters": default_baseline_params,
            "Training_Time_s": round(t_base_train, 3),
            **metrics_base,
            **cv_base,
        }

        # 3. Setup Hyperparameter Search strictly on X_train (CV = 5 folds)
        effective_folds = min(self.cv_folds, len(X_train))
        kf = KFold(n_splits=effective_folds, shuffle=True, random_state=self.random_state)

        t_opt_start = time.time()
        if search_method.lower() == "grid":
            searcher = GridSearchCV(
                estimator=base_estimator,
                param_grid=param_space,
                scoring="neg_root_mean_squared_error",
                cv=kf,
                n_jobs=self.n_jobs,
                refit=True,
                verbose=0,
            )
        else:
            searcher = RandomizedSearchCV(
                estimator=base_estimator,
                param_distributions=param_space,
                n_iter=min(n_iter, np.prod([len(v) for v in param_space.values()])),
                scoring="neg_root_mean_squared_error",
                cv=kf,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                refit=True,
                verbose=0,
            )

        searcher.fit(X_train, y_train)
        opt_duration = time.time() - t_opt_start

        best_params = searcher.best_params_
        best_cv_rmse = round(float(-searcher.best_score_), 4)
        best_estimator = searcher.best_estimator_

        # 4. Measure Cross-Validation stability of Best Estimator on Training Set
        cv_opt = self._compute_cv_metrics(best_estimator, X_train, y_train)

        # 5. Evaluate Optimized Model on Held-out Test Set
        y_pred_opt = best_estimator.predict(X_test)
        metrics_opt = calculate_metrics(y_test, y_pred_opt)

        optimized_record = {
            "Type": "Optimized",
            "Model": algorithm_name,
            "Target": target_name,
            "Parameters": best_params,
            "Optimization_Time_s": round(opt_duration, 2),
            "Best_CV_Score_RMSE": best_cv_rmse,
            **metrics_opt,
            **cv_opt,
        }

        # 6. Calculate Improvement Deltas
        rmse_imp = baseline_record["RMSE"] - optimized_record["RMSE"]
        rmse_pct = (rmse_imp / baseline_record["RMSE"]) * 100 if baseline_record["RMSE"] > 0 else 0.0
        r2_imp = optimized_record["R2"] - baseline_record["R2"]

        logger.info(
            f"[{algorithm_name} | {target_name}] Tuning Complete in {opt_duration:.1f}s. "
            f"Test RMSE: {baseline_record['RMSE']:.4f} -> {optimized_record['RMSE']:.4f} (Delta: {rmse_imp:+.4f}, {rmse_pct:+.2f}%), "
            f"Test R2: {baseline_record['R2']:.4f} -> {optimized_record['R2']:.4f}"
        )

        # 7. Package and Persist Optimized Model into saved_models/
        transformer = TrafficInputTransformer(feature_names=list(X_train.columns))
        save_filename = f"{source_type}_{algorithm_slug}_{target_slug}_optimized.joblib"
        save_path = self.models_dir / save_filename

        metadata_payload = {
            "model_name": algorithm_name,
            "target_name": target_name,
            "source_type": source_type,
            "dataset_name": dataset_name,
            "search_method": search_method,
            "search_space": param_space,
            "best_parameters": best_params,
            "best_cv_score_rmse": best_cv_rmse,
            "cv_metrics": cv_opt,
            "test_metrics": metrics_opt,
            "baseline_metrics": metrics_base,
            "optimization_duration_s": round(opt_duration, 2),
            "training_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "random_state": self.random_state,
            "feature_names": list(X_train.columns),
            "software_version": "v1.4.0",
        }

        # Wrap into standard Traffic model container
        if is_rf:
            opt_wrapper = TrafficRandomForest(target_name=target_name, random_state=self.random_state)
            opt_wrapper.model = best_estimator
            opt_wrapper.feature_names = list(X_train.columns)
            opt_wrapper.is_fitted = True
            opt_wrapper.save(save_path, metadata=metadata_payload, transformer=transformer)
        else:
            opt_wrapper = TrafficXGBoost(target_name=target_name, random_state=self.random_state)
            opt_wrapper.model = best_estimator
            opt_wrapper.feature_names = list(X_train.columns)
            opt_wrapper.is_fitted = True
            opt_wrapper.save(save_path, metadata=metadata_payload, transformer=transformer)

        return {
            "algorithm": algorithm_name,
            "target": target_name,
            "search_method": search_method,
            "optimization_duration_s": round(opt_duration, 2),
            "best_params": best_params,
            "best_cv_rmse": best_cv_rmse,
            "baseline_record": baseline_record,
            "optimized_record": optimized_record,
            "improvement": {
                "rmse_delta": round(rmse_imp, 4),
                "rmse_pct": round(rmse_pct, 2),
                "r2_delta": round(r2_imp, 4),
            },
            "saved_model_file": str(save_path),
            "metadata": metadata_payload,
        }

    def run_full_tuning_suite(
        self,
        dataset_path: Union[str, Path] = "dataset/dummy_traffic.csv",
        sheet_name: Union[str, int] = 0,
        source_type: str = "synthetic",
        model_choice: str = "all",
        target_choice: str = "all",
        search_method: str = "randomized",
        n_iter: int = 30,
    ) -> Dict[str, Any]:
        """Execute full hyperparameter optimization pipeline across selected algorithms and targets."""
        start_time = time.time()
        logger.info(f"Starting Hyperparameter Optimization Suite for model='{model_choice}', target='{target_choice}'")

        # 1. Load and Preprocess Dataset
        df_raw = load_dataset(dataset_path)
        X, y = preprocess_data(df_raw)
        splits = split_dataset(X, y, test_size=0.20, random_state=self.random_state)
        X_train, X_test = splits["X_train"], splits["X_test"]

        # 2. Resolve Models and Targets to Optimize
        m_lower = model_choice.lower().strip()
        if m_lower == "all":
            models_to_run = ["random_forest", "xgboost"]
        elif "forest" in m_lower or "rf" in m_lower:
            models_to_run = ["random_forest"]
        elif "xgb" in m_lower or "boost" in m_lower:
            models_to_run = ["xgboost"]
        else:
            raise ValueError(f"Unsupported model choice: '{model_choice}'")

        t_lower = target_choice.lower().strip()
        if t_lower == "all":
            targets_to_run = [c for c in ["Delay", "Queue_Length"] if c in y.columns]
        elif "delay" in t_lower:
            targets_to_run = ["Delay"]
        elif "queue" in t_lower:
            targets_to_run = ["Queue_Length"]
        else:
            raise ValueError(f"Unsupported target choice: '{target_choice}'")

        comparison_rows = []
        detailed_results = []

        # 3. Iterate through combinations
        for m_name in models_to_run:
            for t_name in targets_to_run:
                y_train_t = y.loc[X_train.index, t_name]
                y_test_t = y.loc[X_test.index, t_name]

                res = self.optimize_target(
                    model_name=m_name,
                    target_name=t_name,
                    X_train=X_train,
                    y_train=y_train_t,
                    X_test=X_test,
                    y_test=y_test_t,
                    search_method=search_method,
                    n_iter=n_iter,
                    source_type=source_type,
                    dataset_name=Path(dataset_path).name,
                )
                detailed_results.append(res)

                base_rec = res["baseline_record"]
                opt_rec = res["optimized_record"]
                imp = res["improvement"]

                is_improved = opt_rec["RMSE"] < base_rec["RMSE"]
                verdict = "Improved" if is_improved else "Regressed (Baseline Maintained as Default)"

                comparison_rows.append({
                    "Model": res["algorithm"],
                    "Target": res["target"],
                    "Search_Method": search_method,
                    # Test Metrik Baseline
                    "Baseline_MAE": base_rec["MAE"],
                    "Baseline_MSE": base_rec["MSE"],
                    "Baseline_RMSE": base_rec["RMSE"],
                    "Baseline_R2": base_rec["R2"],
                    # Test Metrik Optimized
                    "Optimized_MAE": opt_rec["MAE"],
                    "Optimized_MSE": opt_rec["MSE"],
                    "Optimized_RMSE": opt_rec["RMSE"],
                    "Optimized_R2": opt_rec["R2"],
                    # Delta dan Persentase
                    "RMSE_Delta": imp["rmse_delta"],
                    "RMSE_Improvement_Pct": f"{imp['rmse_pct']:+.2f}%",
                    "R2_Delta": imp["r2_delta"],
                    # Cross-Validation 5-Fold pada Data Latih
                    "Baseline_CV_RMSE_Mean": base_rec["CV_RMSE_Mean"],
                    "Baseline_CV_RMSE_Std": base_rec["CV_RMSE_Std"],
                    "Baseline_CV_R2_Mean": base_rec["CV_R2_Mean"],
                    "Baseline_CV_R2_Std": base_rec["CV_R2_Std"],
                    "Optimized_CV_RMSE_Mean": opt_rec["CV_RMSE_Mean"],
                    "Optimized_CV_RMSE_Std": opt_rec["CV_RMSE_Std"],
                    "Optimized_CV_R2_Mean": opt_rec["CV_R2_Mean"],
                    "Optimized_CV_R2_Std": opt_rec["CV_R2_Std"],
                    # Waktu Eksekusi
                    "Training_Time_s": base_rec["Training_Time_s"],
                    "Optimization_Time_s": opt_rec["Optimization_Time_s"],
                    # Status & Parameter
                    "Verdict": verdict,
                    "Best_Parameters": str(opt_rec["Parameters"]),
                })

        df_comparison = pd.DataFrame(comparison_rows)

        # 4. Save Artifacts in results/optimization/hyperparameter/
        csv_comp_file = self.output_dir / "evaluation_comparison.csv"
        df_comparison.to_csv(csv_comp_file, index=False)

        json_meta_file = self.output_dir / "experiment_metadata.json"
        suite_metadata = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": str(dataset_path),
            "source_type": source_type,
            "models_optimized": models_to_run,
            "targets_optimized": targets_to_run,
            "search_method": search_method,
            "cv_folds": self.cv_folds,
            "random_state": self.random_state,
            "total_elapsed_s": round(time.time() - start_time, 2),
            "results_summary": comparison_rows,
        }
        with open(json_meta_file, "w", encoding="utf-8") as f:
            json.dump(suite_metadata, f, indent=2)

        # 5. Generate Visualizations (300 DPI Agg)
        self._generate_comparison_plots(df_comparison)

        # 6. Generate Markdown Report
        report_file = self.output_dir / "optimization_report.md"
        self._write_markdown_report(report_file, df_comparison, suite_metadata)

        logger.info(f"Hyperparameter Optimization Suite completed in {suite_metadata['total_elapsed_s']}s.")
        return {
            "comparison_df": df_comparison,
            "detailed_results": detailed_results,
            "metadata": suite_metadata,
            "output_dir": str(self.output_dir),
        }

    def _generate_comparison_plots(self, df_comp: pd.DataFrame) -> None:
        """Create academic comparison plots for baseline vs optimized models."""
        fig_dir = self.output_dir / "figures"
        labels = [f"{r['Model']}\n({r['Target']})" for _, r in df_comp.iterrows()]
        x = np.arange(len(labels))
        width = 0.35

        # 1. RMSE Comparison Barplot
        plt.figure(figsize=(9, 5))
        plt.bar(x - width/2, df_comp["Baseline_RMSE"], width, label="Baseline", color="#1f77b4")
        plt.bar(x + width/2, df_comp["Optimized_RMSE"], width, label="Optimized", color="#2ca02c")
        plt.xlabel("Model and Target Evaluated", fontweight="bold")
        plt.ylabel("Test RMSE (Lower is Better)", fontweight="bold")
        plt.title("Hyperparameter Tuning: Baseline vs Optimized Test RMSE", fontweight="bold", pad=12)
        plt.xticks(x, labels)
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "01_baseline_vs_optimized_rmse.png", dpi=300)
        plt.close()

        # 2. MAE Comparison Barplot
        plt.figure(figsize=(9, 5))
        plt.bar(x - width/2, df_comp["Baseline_MAE"], width, label="Baseline", color="#ff7f0e")
        plt.bar(x + width/2, df_comp["Optimized_MAE"], width, label="Optimized", color="#d62728")
        plt.xlabel("Model and Target Evaluated", fontweight="bold")
        plt.ylabel("Test MAE (Lower is Better)", fontweight="bold")
        plt.title("Hyperparameter Tuning: Baseline vs Optimized Test MAE", fontweight="bold", pad=12)
        plt.xticks(x, labels)
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "02_baseline_vs_optimized_mae.png", dpi=300)
        plt.close()

        # 3. R2 Comparison Barplot
        plt.figure(figsize=(9, 5))
        plt.bar(x - width/2, df_comp["Baseline_R2"], width, label="Baseline", color="#9467bd")
        plt.bar(x + width/2, df_comp["Optimized_R2"], width, label="Optimized", color="#8c564b")
        plt.xlabel("Model and Target Evaluated", fontweight="bold")
        plt.ylabel("Test R² Score (Higher is Better)", fontweight="bold")
        plt.title("Hyperparameter Tuning: Baseline vs Optimized Test R²", fontweight="bold", pad=12)
        plt.xticks(x, labels)
        plt.ylim(min(df_comp["Baseline_R2"].min(), df_comp["Optimized_R2"].min()) - 0.05, 1.01)
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "03_baseline_vs_optimized_r2.png", dpi=300)
        plt.close()

    def _write_markdown_report(
        self,
        filepath: Path,
        df_comp: pd.DataFrame,
        metadata: Dict[str, Any],
    ) -> None:
        """Write formal markdown report detailing hyperparameter search and findings."""
        md = []
        md.append("# LAPORAN HASIL HYPERPARAMETER OPTIMIZATION (v1.4.0)\n")
        md.append(f"- **Tanggal Eksekusi**: {metadata['timestamp']}")
        md.append(f"- **Metode Pencarian**: `{metadata['search_method'].upper()}` ({self.cv_folds}-Fold Cross-Validation)")
        md.append(f"- **Dataset Sumber**: `{metadata['dataset']}` (Source: `{metadata['source_type']}`)")
        md.append(f"- **Total Durasi Optimasi**: {metadata['total_elapsed_s']} detik\n")
        md.append("---\n")

        md.append("## 1. Ringkasan Perbandingan Performa (Baseline vs Optimized)\n")
        disp_cols = [
            "Model", "Target", "Baseline_RMSE", "Optimized_RMSE", "RMSE_Delta",
            "RMSE_Improvement_Pct", "Baseline_R2", "Optimized_R2", "Verdict", "Optimization_Time_s"
        ]
        md.append(_df_to_markdown(df_comp[disp_cols]))
        md.append("\n---\n")

        md.append("## 2. Konfigurasi Parameter Terbaik yang Ditemukan\n")
        for _, r in df_comp.iterrows():
            md.append(f"### [*] {r['Model']} — Target: `{r['Target']}` ({r['Verdict']})")
            md.append(f"- **CV RMSE Terbaik (Data Latih)**: `{r['Optimized_CV_RMSE_Mean']:.4f} ± {r['Optimized_CV_RMSE_Std']:.4f}`")
            md.append(f"- **Test RMSE**: `{r['Baseline_RMSE']:.4f}` $\\to$ `{r['Optimized_RMSE']:.4f}` ({r['RMSE_Improvement_Pct']})")
            md.append(f"- **Test $R^2$**: `{r['Baseline_R2']:.4f}` $\\to$ `{r['Optimized_R2']:.4f}`")
            md.append(f"- **Hiperparameter Terpilih**:\n```json\n{r['Best_Parameters']}\n```\n")

        md.append("## 3. Metodologi Pencegahan Data Leakage\n")
        md.append("1. **Strict Split**: Data uji (20%) dipisahkan sepenuhnya di awal dan tidak pernah dilihat oleh proses pencarian hiperparameter.")
        md.append("2. **In-fold Tuning**: Seleksi parameter terbaik dilakukan 100% menggunakan 5-Fold Cross Validation pada data latih (80%).")
        md.append("3. **Independent Evaluation**: Model akhir dengan parameter terbaik dilatih ulang pada seluruh data latih, lalu dievaluasi pada data uji yang tidak pernah disentuh.")
        md.append("4. **Artifact Persistence**: Model hasil tuning disimpan dengan penamaan `_optimized.joblib` di `saved_models/` terpisah dari model baseline.")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
