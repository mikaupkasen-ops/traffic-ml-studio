"""Random Forest Model Module for Traffic Intersection Prediction.

Implements RandomForestRegressor for Delay and Queue Length prediction.
Provides model instantiation, training, prediction, serialization, and feature importance.
"""

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


class TrafficRandomForest:
    """Wrapper class for Random Forest Regressor in Traffic Prediction."""

    def __init__(
        self,
        target_name: str,
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        """Initialize TrafficRandomForest with specified hyperparameters.

        Parameters
        ----------
        target_name : str
            Name of target being predicted (e.g., 'Delay' or 'Queue_Length').
        n_estimators : int
            Number of trees in the forest (default: 200).
        max_depth : int, optional
            Maximum tree depth (default: None).
        min_samples_split : int
            Minimum samples required to split an internal node (default: 2).
        min_samples_leaf : int
            Minimum samples required to be at a leaf node (default: 1).
        random_state : int
            Seed for random number generator (default: 42).
        n_jobs : int
            Number of CPU cores for parallel execution (default: -1).
        """
        self.target_name = target_name
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
        self.model = RandomForestRegressor(**self.params)
        self.feature_names: Optional[list] = None
        self.is_fitted = False
        self.transformer: Any = None
        self.metadata: Dict[str, Any] = {}

    def train(self, X_train: Union[pd.DataFrame, np.ndarray], y_train: Union[pd.Series, np.ndarray]) -> None:
        """Train Random Forest model on training data.

        Parameters
        ----------
        X_train : pd.DataFrame or np.ndarray
            Features matrix for training.
        y_train : pd.Series or np.ndarray
            Target vector for training.
        """
        logger.info(f"Training Random Forest model for target: {self.target_name} ...")
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = X_train.columns.tolist()

        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info(f"Random Forest model for '{self.target_name}' successfully trained.")

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Generate predictions using trained model.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Features matrix.

        Returns
        -------
        np.ndarray
            Predicted values.
        """
        if not self.is_fitted:
            raise RuntimeError(f"Cannot predict with unfitted Random Forest model for '{self.target_name}'.")
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.DataFrame:
        """Extract and format feature importances.

        Returns
        -------
        pd.DataFrame
            Sorted DataFrame with features and their relative importance.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet.")

        importances = self.model.feature_importances_
        if self.feature_names is not None:
            features = self.feature_names
        else:
            features = [f"Feature_{i}" for i in range(len(importances))]

        df_importance = pd.DataFrame(
            {"Feature": features, "Importance": importances}
        ).sort_values(by="Importance", ascending=False).reset_index(drop=True)
        return df_importance

    def save(
        self,
        filepath: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
        transformer: Any = None,
    ) -> Path:
        """Save trained model, preprocessing transformer, and metadata to disk.

        Parameters
        ----------
        filepath : str or Path
            Destination path (.joblib).
        metadata : dict, optional
            Comprehensive model metadata.
        transformer : Any, optional
            Preprocessing transformer paired with this model.

        Returns
        -------
        Path
            Path where model was saved.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        if transformer is not None:
            self.transformer = transformer

        merged_meta: Dict[str, Any] = {
            "model_name": "Random Forest",
            "target_name": self.target_name,
            "software_version": "v1.3.0",
            "training_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "feature_names": self.feature_names,
            "model_parameters": self.params,
            "is_fitted": self.is_fitted,
        }
        if self.transformer and hasattr(self.transformer, "get_config"):
            merged_meta["preprocessing_configuration"] = self.transformer.get_config()
        if metadata:
            merged_meta.update(metadata)

        self.metadata = merged_meta

        payload = {
            "model": self.model,
            "model_name": "Random Forest",
            "target_name": self.target_name,
            "params": self.params,
            "feature_names": self.feature_names,
            "is_fitted": self.is_fitted,
            "transformer": self.transformer,
            "metadata": self.metadata,
        }
        joblib.dump(payload, path)

        # Save companion JSON metadata for non-pickle inspection
        try:
            json_meta_path = path.with_suffix(".json")
            # Convert non-serializable objects in metadata if any
            clean_json_meta = {}
            for k, v in self.metadata.items():
                if isinstance(v, (str, int, float, bool, list, dict, type(None))):
                    clean_json_meta[k] = v
                else:
                    clean_json_meta[k] = str(v)
            with open(json_meta_path, "w", encoding="utf-8") as f:
                json.dump(clean_json_meta, f, indent=2)
        except Exception as exc:
            logger.warning(f"Could not write companion metadata JSON for {path.name}: {exc}")

        logger.info(f"Saved Random Forest model bundle for '{self.target_name}' to: {path.resolve()}")
        return path

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "TrafficRandomForest":
        """Load saved model from disk with backward compatibility.

        Parameters
        ----------
        filepath : str or Path
            Path to saved model file.

        Returns
        -------
        TrafficRandomForest
            Loaded model instance.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at: {path.resolve()}")

        payload = joblib.load(path)
        instance = cls(
            target_name=payload["target_name"],
            **payload["params"],
        )
        instance.model = payload["model"]
        instance.feature_names = payload.get("feature_names")
        instance.is_fitted = payload.get("is_fitted", True)
        instance.transformer = payload.get("transformer")
        instance.metadata = payload.get("metadata", {})
        logger.info(f"Loaded Random Forest model for '{instance.target_name}' from: {path.resolve()}")
        return instance
