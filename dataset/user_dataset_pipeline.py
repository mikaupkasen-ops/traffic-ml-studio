"""Unified Multiuser Session Pipeline for Traffic ML Studio (Siklus 2).

Coordinates Scenario A (Labeled Training & Evaluation), Scenario B (Unlabeled
Dual Inference RF vs XGBoost), and Scenario C (Incompatible Schema Guidance)
inside strictly isolated per-user UserSessionWorkspace instances.

Zero cross-user leakage:
- Each user session owns an independent UserSessionWorkspace (in Streamlit
  session_state or dedicated object in tests).
- Never mutates or writes to saved_models/ or shared server directories.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional
import uuid
import pandas as pd

from dataset.schema_mapper import (
    STANDARD_FEATURE_COLUMNS,
    STANDARD_TARGET_COLUMNS,
    apply_mapping,
    generate_compatibility_report,
)
from dataset.user_model_trainer import (
    MIN_TRAINING_ROWS_DEFAULT,
    UserModelTrainer,
    UserTrainingResult,
    detect_time_columns,
)
from dataset.user_prediction_engine import (
    DualInferenceResult,
    UserPredictionEngine,
)
from prediction.prediction_engine import TrafficPredictionEngine


@dataclass
class ScenarioAnalysisResult:
    """Result of inspecting an uploaded dataset before executing training or inference."""

    dataset_name: str
    scenario: str  # 'A_TRAINING_AND_EVALUATION' | 'B_INFERENCE_ONLY' | 'C_INCOMPATIBLE_SCHEMA'
    row_count: int
    column_count: int
    found_columns: List[str]
    required_features: List[str]
    available_features: List[str]
    missing_features: List[str]
    available_targets: List[str]
    missing_targets: List[str]
    ambiguous_columns: Dict[str, List[str]]
    mapping: Dict[str, str]
    time_columns_detected: List[str]
    can_train_new_models: bool
    can_run_pretrained_inference: bool
    compatibility_report: Dict[str, Any]
    fix_recommendations: List[str] = field(default_factory=list)


@dataclass
class UserSessionWorkspace:
    """Strictly isolated per-user workspace for uploaded datasets, session models, and history."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    active_dataset_name: Optional[str] = None
    active_raw_df: Optional[pd.DataFrame] = None
    active_mapped_df: Optional[pd.DataFrame] = None
    active_analysis: Optional[ScenarioAnalysisResult] = None
    training_result: Optional[UserTrainingResult] = None
    inference_result: Optional[DualInferenceResult] = None
    history: List[Dict[str, Any]] = field(default_factory=list)

    def clear(self) -> None:
        """Reset all mutable session state for this user only."""
        self.active_dataset_name = None
        self.active_raw_df = None
        self.active_mapped_df = None
        self.active_analysis = None
        self.training_result = None
        self.inference_result = None
        self.history.clear()


class UserDatasetPipeline:
    """High-level orchestrator for Skenario A, B, and C within an isolated UserSessionWorkspace."""

    def __init__(
        self,
        pretrained_engine: Optional[TrafficPredictionEngine] = None,
        min_training_rows: int = MIN_TRAINING_ROWS_DEFAULT,
        n_estimators: int = 200,
        random_state: int = 42,
    ):
        self.pretrained_engine = pretrained_engine
        self.trainer = UserModelTrainer(
            min_rows=min_training_rows,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self.prediction_engine = UserPredictionEngine(pretrained_engine=pretrained_engine)

    def inspect_dataset(
        self,
        df: pd.DataFrame,
        dataset_name: str = "uploaded_dataset.csv",
        manual_mapping: Optional[Dict[str, str]] = None,
    ) -> ScenarioAnalysisResult:
        """Inspect schema, classify Scenario A/B/C, and build actionable guidance for Scenario C."""
        compat = generate_compatibility_report(
            df=df,
            dataset_name=dataset_name,
            source_type="external",
            manual_mapping=manual_mapping,
        )
        available_features = list(compat.get("available_features", []))
        missing_features = list(compat.get("missing_features", []))
        available_targets = list(compat.get("available_targets", []))
        missing_targets = list(compat.get("missing_targets", []))
        ambiguous = dict(compat.get("ambiguous_columns", {}))
        mapping = dict(compat.get("mapping", {}))
        time_cols = detect_time_columns(df)

        can_infer = (not bool(ambiguous)) and (len(missing_features) == 0)
        can_train = (not bool(ambiguous)) and (len(available_targets) >= 1) and (len(available_features) >= 3)

        if can_train:
            scenario = "A_TRAINING_AND_EVALUATION"
        elif can_infer:
            scenario = "B_INFERENCE_ONLY"
        else:
            scenario = "C_INCOMPATIBLE_SCHEMA"

        fix_steps: List[str] = []
        if ambiguous:
            fix_steps.append(
                f"Selesaikan nama kolom ambigu melalui pemetaan manual atau ubah nama kolom di berkas: {ambiguous}."
            )
        if missing_features:
            fix_steps.append(
                f"Lengkapi kolom fitur fisik yang belum ditemukan ({len(missing_features)} kolom): {missing_features}. "
                "Sistem tidak akan mengisi fitur yang hilang dengan angka sembarang."
            )
        if scenario == "C_INCOMPATIBLE_SCHEMA" and len(available_targets) == 0:
            fix_steps.append(
                "Untuk inferensi model bawaan (Skenario B), seluruh 8 fitur fisik wajib tersedia. "
                "Untuk melatih model baru (Skenario A), sertakan minimal 3 fitur fisik valid serta target 'Delay' dan/atau 'Queue_Length'."
            )
        if can_train and len(df) < self.trainer.min_rows:
            fix_steps.append(
                f"Jumlah baris ({len(df)}) kurang dari batas minimal training ({self.trainer.min_rows} baris). "
                "Tambahkan sampel pengamatan agar evaluasi train/test valid."
            )

        return ScenarioAnalysisResult(
            dataset_name=dataset_name,
            scenario=scenario,
            row_count=len(df),
            column_count=len(df.columns),
            found_columns=list(df.columns),
            required_features=list(STANDARD_FEATURE_COLUMNS),
            available_features=available_features,
            missing_features=missing_features,
            available_targets=available_targets,
            missing_targets=missing_targets,
            ambiguous_columns=ambiguous,
            mapping=mapping,
            time_columns_detected=time_cols,
            can_train_new_models=can_train and (len(df) >= self.trainer.min_rows),
            can_run_pretrained_inference=can_infer,
            compatibility_report=compat,
            fix_recommendations=fix_steps,
        )

    def load_into_workspace(
        self,
        workspace: UserSessionWorkspace,
        df: pd.DataFrame,
        dataset_name: str,
        manual_mapping: Optional[Dict[str, str]] = None,
    ) -> ScenarioAnalysisResult:
        """Analyze dataset and bind it strictly to the caller's UserSessionWorkspace."""
        analysis = self.inspect_dataset(df, dataset_name=dataset_name, manual_mapping=manual_mapping)
        workspace.active_dataset_name = dataset_name
        workspace.active_raw_df = df.copy()
        workspace.active_mapped_df = apply_mapping(df, analysis.mapping) if analysis.mapping else df.copy()
        workspace.active_analysis = analysis
        return analysis

    def run_scenario_a_training(
        self,
        workspace: UserSessionWorkspace,
        df: Optional[pd.DataFrame] = None,
        dataset_name: Optional[str] = None,
        manual_mapping: Optional[Dict[str, str]] = None,
        missing_strategy: str = "drop",
        test_size: float = 0.20,
        chronological: bool = False,
        time_column: Optional[str] = None,
    ) -> UserTrainingResult:
        """Execute Scenario A: train & evaluate RF and XGBoost strictly inside the user's session."""
        if df is not None:
            analysis = self.load_into_workspace(
                workspace, df, dataset_name or "user_dataset.csv", manual_mapping=manual_mapping
            )
        elif workspace.active_analysis is not None and workspace.active_mapped_df is not None:
            analysis = workspace.active_analysis
        else:
            raise ValueError("Belum ada dataset yang dimuat pada sesi pengguna ini.")

        if analysis.scenario == "C_INCOMPATIBLE_SCHEMA":
            raise ValueError(
                "Dataset tidak kompatibel (Skenario C). " + " ".join(analysis.fix_recommendations)
            )
        if not analysis.available_targets:
            raise ValueError(
                "Dataset tidak memiliki target 'Delay' atau 'Queue_Length'. Jalankan Skenario B (Dual Inference)."
            )

        res = self.trainer.train_and_evaluate(
            df_mapped=workspace.active_mapped_df,
            dataset_name=workspace.active_dataset_name or "user_dataset",
            feature_cols=analysis.available_features,
            target_cols=analysis.available_targets,
            missing_strategy=missing_strategy,
            test_size=test_size,
            chronological=chronological,
            time_column=time_column,
        )
        workspace.training_result = res
        workspace.history.append({
            "Waktu": res.trained_at,
            "Sesi": workspace.session_id,
            "Mode": "Skenario A (Training RF vs XGB)",
            "Sumber": res.dataset_name,
            "Baris Valid": res.cleaning_report.final_rows,
            "Target": ", ".join(res.target_names),
            "Catatan": f"Train={res.n_train}, Test={res.n_test}, Split={res.split_mode}",
        })
        return res

    def run_scenario_b_dual_inference(
        self,
        workspace: UserSessionWorkspace,
        df: Optional[pd.DataFrame] = None,
        dataset_name: Optional[str] = None,
        manual_mapping: Optional[Dict[str, str]] = None,
        model_source: str = "pretrained_synthetic",
        targets: Optional[List[str]] = None,
        missing_strategy: str = "drop",
    ) -> DualInferenceResult:
        """Execute Scenario B: side-by-side RF & XGBoost dual inference strictly in user session."""
        if df is not None:
            analysis = self.load_into_workspace(
                workspace, df, dataset_name or "user_upload.csv", manual_mapping=manual_mapping
            )
        elif workspace.active_analysis is not None and workspace.active_mapped_df is not None:
            analysis = workspace.active_analysis
        else:
            raise ValueError("Belum ada dataset yang dimuat pada sesi pengguna ini.")

        if analysis.ambiguous_columns:
            raise ValueError(
                f"Ditemukan kolom ambigu pada dataset: {analysis.ambiguous_columns}. Selesaikan pemetaan kolom terlebih dahulu."
            )

        res = self.prediction_engine.predict_dual(
            df_mapped=workspace.active_mapped_df,
            dataset_name=workspace.active_dataset_name or "user_upload",
            model_source=model_source,
            targets=targets,
            missing_strategy=missing_strategy,
            session_training=workspace.training_result if model_source == "user_session_trained" else None,
        )
        workspace.inference_result = res
        delay_summary = res.comparison_summary.get("Delay", {})
        queue_summary = res.comparison_summary.get("Queue_Length", {})
        workspace.history.append({
            "Waktu": res.executed_at,
            "Sesi": workspace.session_id,
            "Mode": f"Skenario B (Dual Inference • {model_source})",
            "Sumber": res.dataset_name,
            "Baris Valid": res.cleaning_report.final_rows,
            "Target": ", ".join(res.targets_predicted),
            "Catatan": (
                f"RF/XGB Delay={delay_summary.get('rf_mean', '-')}/{delay_summary.get('xgb_mean', '-')}s | "
                f"Queue={queue_summary.get('rf_mean', '-')}/{queue_summary.get('xgb_mean', '-')}m | "
                f"OOD={res.out_of_domain_count}"
            ),
        })
        return res

    def build_session_report_markdown(self, workspace: UserSessionWorkspace) -> str:
        """Build a clean, scientifically honest Markdown summary report for the active user session."""
        lines = [
            f"# Laporan Analisis Dataset Pengguna — Traffic ML Studio (Sesi `{workspace.session_id}`)",
            f"- **Dataset:** `{workspace.active_dataset_name or '-'}`",
            f"- **Waktu Ekspor:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
        ]
        if workspace.training_result is not None:
            tr = workspace.training_result
            cr = tr.cleaning_report
            lines.extend([
                "## 1. Skenario A — Training & Evaluasi Random Forest vs XGBoost",
                f"- **Split:** `{tr.split_mode}` (Train = {tr.n_train}, Test = {tr.n_test}, test_size = {tr.test_size:.0%})",
                f"- **Audit Baris:** Awal={cr.initial_rows} | Duplikat={cr.duplicate_rows_removed} | "
                f"Missing Dibuang={cr.rows_dropped_missing} | Imputasi={cr.values_imputed} | "
                f"Anomali Dikarantina={cr.invalid_rows_quarantined} | Akhir={cr.final_rows}",
                f"- **Fitur Prediktor ({len(tr.feature_names)}):** `{', '.join(tr.feature_names)}`",
                f"- **Kolom Metadata Dipisahkan:** `{', '.join(cr.metadata_columns_excluded) if cr.metadata_columns_excluded else 'Tidak ada'}`",
                "",
                "| Model | Target | MAE | MSE | RMSE | R² | CV RMSE (Mean) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ])
            for _, r in tr.evaluation_df.iterrows():
                r2_s = f"{r['R2']:.4f}" if pd.notna(r["R2"]) else "Tidak tersedia"
                cv_s = f"{r['CV_RMSE_Mean']:.4f}" if pd.notna(r["CV_RMSE_Mean"]) else "-"
                lines.append(
                    f"| {r['Model']} | {r['Target']} | {r['MAE']:.4f} | {r['MSE']:.4f} | {r['RMSE']:.4f} | {r2_s} | {cv_s} |"
                )
            lines.append("")

        if workspace.inference_result is not None:
            ir = workspace.inference_result
            lines.extend([
                "## 2. Skenario B — Dual Inference (Random Forest vs XGBoost)",
                f"- **Sumber Model:** `{ir.model_source}`",
                f"- **Baris Diprediksi:** {len(ir.results_df)} (Out-of-Domain: {ir.out_of_domain_count})",
                "",
                "| Target | Mean RF | Mean XGBoost | Mean Abs Diff | Max Abs Diff |",
                "|---|---:|---:|---:|---:|",
            ])
            for tgt, s in ir.comparison_summary.items():
                lines.append(
                    f"| {tgt} | {s['rf_mean']:.2f} | {s['xgb_mean']:.2f} | {s['mean_abs_diff']:.2f} | {s['max_abs_diff']:.2f} |"
                )
            lines.append("")
            for w in ir.warnings:
                lines.append(f"> ⚠️ {w}")
            lines.append("")

        return "\n".join(lines)
