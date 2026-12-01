"""Prediction Engine Module for Traffic Intersection Prediction (v1.3.0).

Supports:
- Loading saved model artifacts and paired input transformers.
- Strict traffic engineering input validation (no NaN, no Inf, positive physical quantities).
- Single-instance (record/dict) and batch CSV predictions.
- Model selection (Random Forest or XGBoost).
- Target flexibility (Delay only, Queue Length only, or both).
- Comprehensive prediction result logging and isolated CSV export.
"""

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from models.random_forest import TrafficRandomForest
from models.xgboost_model import TrafficXGBoost
from preprocessing.preprocessing import TrafficInputTransformer

logger = logging.getLogger(__name__)


class TrafficPredictionEngine:
    """Production-grade prediction engine for traffic delay and queue length inference."""

    TARGET_UNITS = {
        "Delay": "detik/smp",
        "Queue_Length": "meter",
    }

    def __init__(
        self,
        models_dir: Union[str, Path] = "saved_models",
        output_dir: Union[str, Path] = "results/predictions_output",
    ):
        """Initialize prediction engine.

        Parameters
        ----------
        models_dir : str or Path
            Directory where trained model .joblib artifacts reside.
        output_dir : str or Path
            Directory where inference prediction exports are saved.
        """
        self.models_dir = Path(models_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_models: Dict[str, Any] = {}

    def list_available_models(self) -> List[Dict[str, Any]]:
        """List all trained model artifacts available on disk with their metadata.

        Returns
        -------
        list of dict
            Inventory of available models, their targets, sources, and paths.
        """
        available = []
        if not self.models_dir.exists():
            return available

        for model_file in self.models_dir.glob("*.joblib"):
            file_stem = model_file.stem.lower()

            # Identify model algorithm and variant
            is_optimized = "optimized" in file_stem or "_opt" in file_stem
            variant = "Optimized" if is_optimized else "Baseline"

            if "random_forest" in file_stem:
                model_type = "random_forest_optimized" if is_optimized else "random_forest"
                model_display = f"Random Forest ({variant})"
            elif "xgboost" in file_stem:
                model_type = "xgboost_optimized" if is_optimized else "xgboost"
                model_display = f"XGBoost ({variant})"
            else:
                continue

            # Identify target
            if "delay" in file_stem:
                target_name = "Delay"
            elif "queue" in file_stem:
                target_name = "Queue_Length"
            else:
                continue

            # Identify source type
            source_type = "unknown"
            for src in ["synthetic", "external", "empirical"]:
                if file_stem.startswith(src):
                    source_type = src
                    break

            meta_file = model_file.with_suffix(".json")
            metadata = {}
            if meta_file.exists():
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        metadata = json.load(f)
                except Exception as exc:
                    logger.warning(f"Failed to read metadata JSON for {model_file.name}: {exc}")

            available.append({
                "model_type": model_type,
                "model_display": model_display,
                "target_name": target_name,
                "source_type": source_type,
                "file_path": str(model_file),
                "file_name": model_file.name,
                "file_size_kb": round(model_file.stat().st_size / 1024, 1),
                "metadata": metadata,
            })

        return available

    def find_model_file(
        self,
        model_name: str,
        target_name: str,
        source_type: Optional[str] = None,
    ) -> Path:
        """Find matching model file on disk based on algorithm, target, and source.

        Parameters
        ----------
        model_name : str
            'random_forest' or 'xgboost'.
        target_name : str
            'Delay' or 'Queue_Length'.
        source_type : str, optional
            'synthetic', 'external', or 'empirical'.

        Returns
        -------
        Path
            Path to matching model file.
        """
        m_lower = model_name.lower().strip()
        if "forest" in m_lower or "rf" in m_lower or m_lower == "random_forest":
            m_slug = "random_forest"
        elif "xgb" in m_lower or "boost" in m_lower or m_lower == "xgboost":
            m_slug = "xgboost"
        else:
            raise FileNotFoundError(
                f"No saved model found: Unsupported or unavailable model algorithm: '{model_name}'. Choose 'random_forest' or 'xgboost'."
            )

        t_lower = target_name.lower().strip()
        if "delay" in t_lower or "tundaan" in t_lower:
            t_slug = "delay"
            t_short = "delay"
        elif "queue" in t_lower or "antre" in t_lower or "antri" in t_lower:
            t_slug = "queue_length"
            t_short = "queue"
        else:
            raise FileNotFoundError(
                f"No saved model found: Unsupported or unavailable target: '{target_name}'. Available targets: ['Delay', 'Queue_Length']."
            )

        # Preferred pattern candidates in order
        is_opt = "opt" in m_lower
        candidates = []
        if is_opt:
            if source_type:
                candidates.append(f"{source_type}_{m_slug}_{t_slug}_optimized.joblib")
                candidates.append(f"{source_type}_{m_slug}_{t_short}_optimized.joblib")
            candidates.append(f"synthetic_{m_slug}_{t_slug}_optimized.joblib")
            candidates.append(f"synthetic_{m_slug}_{t_short}_optimized.joblib")
            candidates.append(f"{m_slug}_{t_slug}_optimized.joblib")
            candidates.append(f"{m_slug}_{t_short}_optimized.joblib")
        else:
            if source_type:
                candidates.append(f"{source_type}_{m_slug}_{t_slug}.joblib")
                candidates.append(f"{source_type}_{m_slug}_{t_short}.joblib")
            candidates.append(f"synthetic_{m_slug}_{t_slug}.joblib")
            candidates.append(f"synthetic_{m_slug}_{t_short}.joblib")
            candidates.append(f"{m_slug}_{t_slug}.joblib")
            candidates.append(f"{m_slug}_{t_short}.joblib")

        for cand in candidates:
            cand_path = self.models_dir / cand
            if cand_path.exists():
                return cand_path

        # If not found via exact names, search flexibly in models_dir
        for p in self.models_dir.glob("*.joblib"):
            p_stem = p.stem.lower()
            if is_opt and "opt" not in p_stem:
                continue
            if not is_opt and "opt" in p_stem:
                continue
            if m_slug in p_stem and (t_slug in p_stem or t_short in p_stem):
                if source_type is None or source_type in p_stem:
                    return p

        avail = [f"{m['model_type']} ({m['target_name']}, source={m['source_type']})" for m in self.list_available_models()]
        raise FileNotFoundError(
            f"No saved model found for model='{model_name}', target='{target_name}', source='{source_type}' "
            f"in directory '{self.models_dir.resolve()}'.\nAvailable models: {avail}"
        )

    def load_model(
        self,
        model_name: str,
        target_name: str,
        source_type: Optional[str] = None,
    ) -> Any:
        """Load and cache model instance and its transformer from disk.

        Parameters
        ----------
        model_name : str
            'random_forest' or 'xgboost'.
        target_name : str
            'Delay' or 'Queue_Length'.
        source_type : str, optional
            'synthetic', 'external', or 'empirical'.

        Returns
        -------
        Loaded model wrapper (TrafficRandomForest or TrafficXGBoost).
        """
        model_path = self.find_model_file(model_name, target_name, source_type)
        cache_key = str(model_path.resolve())

        if cache_key in self._loaded_models:
            return self._loaded_models[cache_key]

        m_type = "random_forest" if "forest" in model_name.lower() or "rf" in model_name.lower() else "xgboost"
        if m_type == "random_forest":
            instance = TrafficRandomForest.load(model_path)
        else:
            instance = TrafficXGBoost.load(model_path)

        # Ensure transformer is present; if not saved with model, construct standard transformer
        if instance.transformer is None:
            features = instance.feature_names or TrafficInputTransformer.DEFAULT_FEATURES
            instance.transformer = TrafficInputTransformer(feature_names=features)

        self._loaded_models[cache_key] = instance
        return instance

    def predict_single(
        self,
        input_data: Union[dict, pd.Series, pd.DataFrame],
        model_name: str = "random_forest",
        targets: Optional[List[str]] = None,
        source_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate prediction for a single traffic intersection observation.

        Parameters
        ----------
        input_data : dict, pd.Series, or 1-row pd.DataFrame
            Traffic intersection parameters.
        model_name : str
            'random_forest' or 'xgboost'.
        targets : list of str, optional
            Target variables to predict (['Delay'], ['Queue_Length'], or None for both).
        source_type : str, optional
            Source tag for model selection.

        Returns
        -------
        dict
            Prediction results with original inputs, predicted values, units, and model metadata.
        """
        if targets is None:
            target_list = ["Delay", "Queue_Length"]
        elif isinstance(targets, str):
            target_list = [targets]
        else:
            target_list = list(targets)

        # Standardize single record input
        if isinstance(input_data, dict):
            raw_input = input_data.copy()
            df_input = pd.DataFrame([raw_input])
        elif isinstance(input_data, pd.Series):
            raw_input = input_data.to_dict()
            df_input = pd.DataFrame([raw_input])
        elif isinstance(input_data, pd.DataFrame):
            if len(input_data) != 1:
                raise ValueError(f"predict_single expects exactly 1 row, got {len(input_data)} rows.")
            raw_input = input_data.iloc[0].to_dict()
            df_input = input_data.copy()
        else:
            raise TypeError(f"Unsupported single input type: {type(input_data)}")

        predictions_out: Dict[str, Any] = {
            "model_used": "Random Forest" if "forest" in model_name.lower() or "rf" in model_name.lower() else "XGBoost",
            "prediction_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "software_version": "v1.3.0",
            "input_features": raw_input,
            "predictions": {},
            "model_info": {},
        }

        for target in target_list:
            model_inst = self.load_model(model_name, target, source_type)
            # Use model's paired transformer for strict validation and consistent feature ordering
            X_clean = model_inst.transformer.validate_and_transform(df_input)
            pred_val = float(model_inst.predict(X_clean)[0])

            unit = self.TARGET_UNITS.get(target, "unknown")
            predictions_out["predictions"][target] = {
                "value": round(pred_val, 2),
                "unit": unit,
            }

            eval_metrics = model_inst.metadata.get("evaluation_metrics", {})
            predictions_out["model_info"][target] = {
                "training_dataset": model_inst.metadata.get("training_dataset", "unknown"),
                "source_type": model_inst.metadata.get("source_type", source_type or "unknown"),
                "training_date": model_inst.metadata.get("training_date", "unknown"),
                "test_rmse": eval_metrics.get("RMSE"),
                "test_mae": eval_metrics.get("MAE"),
                "test_r2": eval_metrics.get("R2"),
            }

        return predictions_out

    def predict_batch(
        self,
        input_data: Union[pd.DataFrame, str, Path],
        model_name: str = "random_forest",
        targets: Optional[List[str]] = None,
        source_type: Optional[str] = None,
        export_csv: bool = True,
        output_filename: Optional[str] = None,
    ) -> pd.DataFrame:
        """Generate predictions for a batch dataset of traffic intersections.

        Parameters
        ----------
        input_data : pd.DataFrame or str or Path
            Input batch dataset or path to CSV file.
        model_name : str
            'random_forest' or 'xgboost'.
        targets : list of str, optional
            Target variables to predict (default: both Delay and Queue_Length).
        source_type : str, optional
            Source tag for model selection.
        export_csv : bool
            Whether to export results to an isolated CSV file.
        output_filename : str, optional
            Custom filename for prediction export.

        Returns
        -------
        pd.DataFrame
            Enriched DataFrame with original input features and prediction results.
        """
        # 1. Load data
        if isinstance(input_data, (str, Path)):
            input_path = Path(input_data)
            if not input_path.exists():
                raise FileNotFoundError(f"Input batch file not found: {input_path.resolve()}")
            df_raw = pd.read_csv(input_path)
            input_name = input_path.stem
        elif isinstance(input_data, pd.DataFrame):
            df_raw = input_data.copy()
            input_name = "batch_input"
        else:
            raise TypeError(f"Unsupported batch input type: {type(input_data)}")

        if len(df_raw) == 0:
            raise ValueError("Input batch dataset is empty (0 records).")

        if targets is None:
            target_list = ["Delay", "Queue_Length"]
        elif isinstance(targets, str):
            target_list = [targets]
        else:
            target_list = list(targets)

        model_display = "Random Forest" if "forest" in model_name.lower() or "rf" in model_name.lower() else "XGBoost"
        model_slug = "random_forest" if model_display == "Random Forest" else "xgboost"
        timestamp_now = time.strftime("%Y-%m-%d %H:%M:%S")

        # 2. Preserve original input data without mutating it
        result_df = df_raw.copy()

        # 3. Predict for each target
        for target in target_list:
            model_inst = self.load_model(model_slug, target, source_type)
            X_clean = model_inst.transformer.validate_and_transform(df_raw)
            y_pred = model_inst.predict(X_clean)

            col_pred = f"Predicted_{target}"
            col_unit = f"{target}_Unit"
            result_df[col_pred] = np.round(y_pred, 2)
            result_df[col_unit] = self.TARGET_UNITS.get(target, "unknown")

        # 4. Attach metadata columns
        result_df["Model_Used"] = model_display
        result_df["Software_Version"] = "v1.3.0"
        result_df["Prediction_Date"] = timestamp_now
        result_df["Model_Source"] = source_type or "synthetic"

        # 5. Export to CSV if requested
        if export_csv:
            time_slug = time.strftime("%Y%m%d_%H%M%S")
            fname = output_filename or f"prediction_{model_slug}_{input_name}_{time_slug}.csv"
            out_file = self.output_dir / fname
            result_df.to_csv(out_file, index=False)
            logger.info(f"Predictions successfully exported to: {out_file.resolve()}")

        return result_df
